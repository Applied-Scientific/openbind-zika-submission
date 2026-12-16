#!/usr/bin/env python3
"""Anti-Drift Single-Prep OpenMM/AMBER14 + GBn2 Pocket Preparation and Solvation Scoring.

Prepares strictly matched pocket+ligand topologies for competing pose pairs (`base` vs `alt`)
with zero receptor double-preparation drift:
  - Sequence-aligns competing protein structures (handling 2-chain vs single-chain layouts and
    arbitrary residue numbering) to build an identical ACE/NME-capped 10 A CA pocket cutout.
  - Protonates both ligands deterministically at pH 7.4 (preserving heavy-atom coordinates).
  - Applies the anti-drift single-prep rule:
      * If `base` and `alt` receptors have identical heavy coordinates (< 1e-6 A), runs
        AMBER14 + GBn2 hydrogen addition & frozen-heavy relaxation ONCE and shares coordinates.
      * If `base` and `alt` receptors are distinct co-folded structures, runs GBn2 H-relaxation
        on `base`, forces identical protonation variants onto `alt`, transfers every residue's
        relaxed H local frame via residue heavy-atom Kabsch rotation (`base -> alt`), and runs
        frozen-heavy AMBER14 + GBn2 H-relaxation so rotatable-H rotamer noise is eliminated.
  - Audits NS3 Trp50 chi2 dihedral rotamer consistency (`canonical_pos90` vs `flipped_180_neg90`)
    across competing receptors to flag receptor-manifold mismatches.
  - Evaluates exact OpenMM CustomGBForce (polar GBn2 + ACE SASA) solvation free energy and
    classical AMBER14/OpenFF-2.2.1 MM/GBSA interaction energy on CPU.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENMM_CPU_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import difflib
import json
import math
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.common.config import load_config, resolve_path

warnings.filterwarnings("ignore")

SO3LR_SUPPORTED_ELEMS = frozenset({"H", "C", "N", "O", "F", "P", "S", "Cl"})
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O"})
AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "MSE": "M",
}
TRP50_MOTIF = "MWHVTK"
TRP50_RING_ATOMS = ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    """Atomically write a JSON dictionary to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def kabsch_rot(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Return proper rotation matrix R (det=+1) mapping centered P -> centered Q."""
    if len(P) < 3:
        return np.eye(3, dtype=np.float64)
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return Vt.T @ D @ U.T


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed dihedral angle (degrees) for four 3D points."""
    b0, b1, b2 = -(p1 - p0), p2 - p1, p3 - p2
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-8)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def _find_trp50_residue(res_list: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Locate canonical NS3 Trp50 via the conserved `MWHVTK` sequence motif."""
    by_chain: Dict[int, List[Dict[str, Any]]] = {}
    for r in res_list:
        by_chain.setdefault(r["chain_idx"], []).append(r)
    for chain_res in by_chain.values():
        seq = "".join(r["aa1"] for r in chain_res)
        pos = seq.find(TRP50_MOTIF)
        if pos >= 0:
            return chain_res[pos + 1]  # 'W' in MWHVTK
    return None


def classify_trp50_rotamer(
    res_b: List[Dict[str, Any]],
    res_a: List[Dict[str, Any]],
    pos_b_A: np.ndarray,
    pos_a_A: np.ndarray,
) -> Dict[str, Any]:
    """Compare NS3 Trp50 chi2 dihedral and aligned indole-ring RMSD between `base` and `alt`."""
    wb = _find_trp50_residue(res_b)
    wa = _find_trp50_residue(res_a)
    if wb is None or wa is None:
        return {
            "trp50_found": False,
            "trp50_base_chi2_deg": None,
            "trp50_alt_chi2_deg": None,
            "trp50_base_rotamer": "missing",
            "trp50_alt_rotamer": "missing",
            "trp50_ring_rmsd_A": None,
            "trp50_rotamer_matched": True,
        }

    def _rot_info(res_d: Dict[str, Any], pos_A: np.ndarray) -> Tuple[str, float]:
        bn = res_d["by_name"]
        if not all(k in bn for k in ("CA", "CB", "CG", "CD1")):
            return "incomplete", float("nan")
        chi2 = dihedral_deg(
            pos_A[bn["CA"].index],
            pos_A[bn["CB"].index],
            pos_A[bn["CG"].index],
            pos_A[bn["CD1"].index],
        )
        if chi2 < -20.0:
            return "flipped_180_neg90", round(chi2, 1)
        if chi2 > 20.0:
            return "canonical_pos90", round(chi2, 1)
        return "intermediate", round(chi2, 1)

    rot_b, chi2_b = _rot_info(wb, pos_b_A)
    rot_a, chi2_a = _rot_info(wa, pos_a_A)

    # Align Trp50 backbone (N, CA, C, CB) and measure heavy indole ring RMSD
    bb_keys = [k for k in ("N", "CA", "C", "CB") if k in wb["by_name"] and k in wa["by_name"]]
    ring_keys = [k for k in TRP50_RING_ATOMS if k in wb["by_name"] and k in wa["by_name"]]
    ring_rmsd: Optional[float] = None
    if len(bb_keys) >= 3 and len(ring_keys) >= 6:
        P_bb = np.stack([pos_a_A[wa["by_name"][k].index] for k in bb_keys], axis=0)
        Q_bb = np.stack([pos_b_A[wb["by_name"][k].index] for k in bb_keys], axis=0)
        R_w = kabsch_rot(P_bb, Q_bb)
        t_w = Q_bb.mean(axis=0) - P_bb.mean(axis=0) @ R_w.T
        P_rg = np.stack([pos_a_A[wa["by_name"][k].index] for k in ring_keys], axis=0) @ R_w.T + t_w
        Q_rg = np.stack([pos_b_A[wb["by_name"][k].index] for k in ring_keys], axis=0)
        ring_rmsd = round(float(np.sqrt(np.mean(np.sum((P_rg - Q_rg) ** 2, axis=-1)))), 4)

    matched = (rot_b == rot_a) and (ring_rmsd is None or ring_rmsd < 1.5)
    return {
        "trp50_found": True,
        "trp50_base_chi2_deg": chi2_b if np.isfinite(chi2_b) else None,
        "trp50_alt_chi2_deg": chi2_a if np.isfinite(chi2_a) else None,
        "trp50_base_rotamer": rot_b,
        "trp50_alt_rotamer": rot_a,
        "trp50_ring_rmsd_A": ring_rmsd,
        "trp50_rotamer_matched": bool(matched),
    }


def protonate_ligand_ph74_keep_order(mol_hfree: Any) -> Any:
    """Deterministic atom-order-preserving SMARTS pH 7.4 protonation (idempotent)."""
    from rdkit import Chem

    pat_nitro = Chem.MolFromSmarts("[N+;X3](=O)[O-;X1]")
    pat_aliph_amine = Chem.MolFromSmarts(
        "[NX3;H2,H1,H0;+0;!$(NC=O);!$(NS=O);!$(NC=S);!$(N[a]);!$(N=*);!$(NC#N);!$(N[N,O,S,F,Cl,Br,I])][#6;^3]"
    )
    pat_amidine_guan = Chem.MolFromSmarts("[NX2;+0]=[CX3]([NX3;+0])")
    pat_cooh = Chem.MolFromSmarts("C(=O)[OX2H1;+0]")
    pat_sulf_phos = Chem.MolFromSmarts("[S,P](=O)[OX2H1;+0]")

    def _resanitize(m: Any) -> Any:
        try:
            Chem.SanitizeMol(m)
        except Exception:
            Chem.SanitizeMol(
                m,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                catchErrors=True,
            )
            m.UpdatePropertyCache(strict=False)
        return m

    rw = Chem.RWMol(mol_hfree)
    nitro_atoms: set[int] = set()
    for match in rw.GetSubstructMatches(pat_nitro):
        nitro_atoms.update(match)
    for atom in rw.GetAtoms():
        if atom.GetIdx() in nitro_atoms:
            continue
        q = atom.GetFormalCharge()
        z = atom.GetAtomicNum()
        if q > 0 and z == 7:
            nh = atom.GetTotalNumHs(includeNeighbors=True)
            if nh > 0:
                atom.SetFormalCharge(0)
                atom.SetNumExplicitHs(max(0, nh - 1))
                atom.SetNoImplicit(False)
        elif q < 0 and z in (8, 16) and atom.GetDegree() == 1:
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
    m0 = _resanitize(rw.GetMol())
    for a in m0.GetAtoms():
        if not a.GetIsAromatic():
            a.SetNumExplicitHs(0)
    m0 = _resanitize(m0)

    rw2 = Chem.RWMol(m0)
    prot_n: set[int] = set()
    for match in rw2.GetSubstructMatches(pat_amidine_guan):
        n_idx = int(match[0])
        if n_idx not in prot_n:
            a = rw2.GetAtomWithIdx(n_idx)
            if a.GetFormalCharge() == 0:
                a.SetFormalCharge(1)
                a.SetNumExplicitHs(a.GetTotalNumHs(includeNeighbors=True) + 1)
                prot_n.add(n_idx)

    for match in rw2.GetSubstructMatches(pat_aliph_amine):
        n_idx = int(match[0])
        if n_idx not in prot_n:
            a = rw2.GetAtomWithIdx(n_idx)
            if a.GetFormalCharge() == 0 and not any(
                nb.GetAtomicNum() == 6 and any(nb2.GetIdx() in prot_n for nb2 in nb.GetNeighbors())
                for nb in a.GetNeighbors()
            ):
                a.SetFormalCharge(1)
                a.SetNumExplicitHs(a.GetTotalNumHs(includeNeighbors=True) + 1)
                prot_n.add(n_idx)

    for pat in (pat_cooh, pat_sulf_phos):
        for match in rw2.GetSubstructMatches(pat):
            o_idx = int(match[-1])
            a = rw2.GetAtomWithIdx(o_idx)
            if a.GetFormalCharge() == 0:
                a.SetFormalCharge(-1)
                a.SetNumExplicitHs(0)

    out = _resanitize(rw2.GetMol())
    assert out.GetNumAtoms() == mol_hfree.GetNumAtoms()
    return out


def prep_ligand_ph74(sdf_path: str | Path, ref_mol_hfree: Optional[Any] = None) -> Dict[str, Any]:
    """Load ligand SDF, match atom order to `ref_mol_hfree`, protonate at pH 7.4, and H-relax."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    m_raw = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if m_raw is None:
        raise RuntimeError(f"RDKit failed to load {sdf_path}")
    mol_hfree = Chem.RemoveAllHs(m_raw, sanitize=False)
    try:
        Chem.SanitizeMol(mol_hfree)
    except Exception:
        Chem.SanitizeMol(
            mol_hfree,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            catchErrors=True,
        )
        mol_hfree.UpdatePropertyCache(strict=False)

    mol_ph74 = protonate_ligand_ph74_keep_order(mol_hfree)

    if ref_mol_hfree is not None:
        ref_elems = [a.GetAtomicNum() for a in ref_mol_hfree.GetAtoms()]
        cur_elems = [a.GetAtomicNum() for a in mol_ph74.GetAtoms()]
        if cur_elems != ref_elems:
            match = mol_ph74.GetSubstructMatch(ref_mol_hfree)
            if not match or len(match) != len(ref_elems):
                m_a = Chem.Mol(mol_ph74)
                m_b = Chem.Mol(ref_mol_hfree)
                for mm in (m_a, m_b):
                    for a in mm.GetAtoms():
                        a.SetFormalCharge(0)
                        a.SetIsAromatic(False)
                    for b in mm.GetBonds():
                        b.SetBondType(Chem.BondType.SINGLE)
                        b.SetIsAromatic(False)
                match = m_a.GetSubstructMatch(m_b)
            if match and len(match) == len(ref_elems):
                xyz_src = np.asarray(mol_ph74.GetConformer().GetPositions(), dtype=np.float64)[list(match)]
                mol_re = Chem.Mol(ref_mol_hfree)
                conf = Chem.Conformer(len(ref_elems))
                for i in range(len(ref_elems)):
                    conf.SetAtomPosition(i, Point3D(float(xyz_src[i, 0]), float(xyz_src[i, 1]), float(xyz_src[i, 2])))
                mol_re.RemoveAllConformers()
                mol_re.AddConformer(conf, assignId=True)
                mol_ph74 = mol_re

    heavy_xyz_orig = np.asarray(mol_ph74.GetConformer().GetPositions(), dtype=np.float64).copy()
    q_lig = int(Chem.GetFormalCharge(mol_ph74))
    mol_h = Chem.AddHs(mol_ph74, addCoords=True)
    heavy_idx = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]

    props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    ff_mol = AllChem.MMFFGetMoleculeForceField(mol_h, props) if props is not None else AllChem.UFFGetMoleculeForceField(mol_h)
    if ff_mol is not None:
        for hi in heavy_idx:
            ff_mol.AddFixedPoint(hi)
        ff_mol.Initialize()
        ff_mol.Minimize(maxIts=500)

    xyz_h = np.asarray(mol_h.GetConformer().GetPositions(), dtype=np.float64).copy()
    shift = float(np.linalg.norm(xyz_h[heavy_idx] - heavy_xyz_orig, axis=1).max())
    assert shift < 1e-5, f"Ligand heavy atom drifted during H-relax: {shift}"
    xyz_h[heavy_idx] = heavy_xyz_orig
    conf = mol_h.GetConformer()
    for i in range(mol_h.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(xyz_h[i, 0]), float(xyz_h[i, 1]), float(xyz_h[i, 2])))

    syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
    xh_bonds = []
    for a in mol_h.GetAtoms():
        if a.GetAtomicNum() == 1:
            nbs = [b.GetOtherAtomIdx(a.GetIdx()) for b in a.GetBonds()]
            if len(nbs) == 1:
                xh_bonds.append([nbs[0], a.GetIdx()])

    return {
        "mol_ph74": mol_ph74,
        "mol_h": mol_h,
        "syms": syms,
        "xyz": xyz_h,
        "heavy_xyz": heavy_xyz_orig,
        "q_lig": q_lig,
        "xh_bonds": np.asarray(xh_bonds, dtype=np.int32),
        "n_heavy": len(heavy_idx),
    }


def load_fixed_protein(cif_path: str | Path) -> Any:
    """Load protein structure with PDBFixer, removing heterogens and restoring missing heavy atoms."""
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(cif_path))
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    return fixer


def extract_standard_residues(fixer: Any) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Return ordered list of standard AA residues with complete `{N, CA, C, O}` backbone."""
    import openmm.unit as unit

    pos_A = np.asarray(fixer.positions.value_in_unit(unit.angstrom), dtype=np.float64)
    out: List[Dict[str, Any]] = []
    for ch_i, ch in enumerate(fixer.topology.chains()):
        res_list = list(ch.residues())
        for r_i, res in enumerate(res_list):
            rn = res.name.strip().upper()
            if rn not in AA3_TO_1:
                continue
            by_name = {a.name: a for a in res.atoms() if a.element is not None and a.element.symbol != "H"}
            if not BACKBONE_ATOMS.issubset(by_name.keys()):
                continue
            heavy_idxs = [a.index for a in res.atoms() if a.element is not None and a.element.symbol != "H"]
            out.append(
                {
                    "chain_idx": ch_i,
                    "chain_id": ch.id,
                    "res_in_chain": r_i,
                    "chain_len": len(res_list),
                    "res_id": str(res.id),
                    "res_name": rn,
                    "aa1": AA3_TO_1[rn],
                    "res_obj": res,
                    "by_name": by_name,
                    "ca_xyz": pos_A[by_name["CA"].index],
                    "heavy_xyz": pos_A[heavy_idxs],
                }
            )
    return out, pos_A


def match_residues_cross_family(
    res_b: List[Dict[str, Any]],
    res_a: List[Dict[str, Any]],
) -> List[Tuple[int, int]]:
    """Sequence-align residues between two receptor structures across chain layouts."""
    def group_chains(res_list: List[Dict[str, Any]]) -> List[Tuple[str, List[int]]]:
        by_ch: Dict[int, List[int]] = {}
        for idx, r in enumerate(res_list):
            by_ch.setdefault(r["chain_idx"], []).append(idx)
        return [("".join(res_list[i]["aa1"] for i in idxs), idxs) for _, idxs in sorted(by_ch.items())]

    chains_b = group_chains(res_b)
    chains_a = group_chains(res_a)
    used_b: set[int] = set()
    used_a: set[int] = set()
    pairs: List[Tuple[int, int]] = []

    for _pass in range(2):
        for sb, idxs_b in sorted(chains_b, key=lambda x: -len(x[1])):
            for sa, idxs_a in sorted(chains_a, key=lambda x: -len(x[1])):
                sm = difflib.SequenceMatcher(None, sb, sa, autojunk=False)
                for block in sorted(sm.get_matching_blocks(), key=lambda bl: -bl.size):
                    if block.size < 8:
                        continue
                    for k in range(block.size):
                        ib = idxs_b[block.a + k]
                        ia = idxs_a[block.b + k]
                        if ib in used_b or ia in used_a:
                            continue
                        if res_b[ib]["res_name"] != res_a[ia]["res_name"]:
                            continue
                        used_b.add(ib)
                        used_a.add(ia)
                        pairs.append((ib, ia))

    pairs.sort(key=lambda p: (res_b[p[0]]["chain_idx"], res_b[p[0]]["res_in_chain"]))
    assert len(pairs) >= 120, f"Cross-family sequence match too small: {len(pairs)} residues"
    return pairs


def build_unified_capped_pockets(
    fixer_b: Any,
    fixer_a: Any,
    lig_heavy_b: np.ndarray,
    lig_heavy_a: np.ndarray,
    cutoff_A: float = 10.0,
    cutoff_mode: str = "ca",
) -> Tuple[Any, Any, Any, Any, List[Dict[str, Any]], Dict[str, Any]]:
    """Build strictly matched ACE/NME-capped pocket topologies plus Trp50 rotamer audit."""
    import openmm.app as app
    import openmm.unit as unit
    from openmm import Vec3
    from scipy.spatial.distance import cdist

    res_b, pos_b_A = extract_standard_residues(fixer_b)
    res_a, pos_a_A = extract_standard_residues(fixer_a)
    trp50_info = classify_trp50_rotamer(res_b, res_a, pos_b_A, pos_a_A)
    pairs = match_residues_cross_family(res_b, res_a)

    map_b = {(r["chain_idx"], r["res_in_chain"]): r for r in res_b}
    map_a = {(r["chain_idx"], r["res_in_chain"]): r for r in res_a}

    selected_pair_idxs: set[int] = set()
    for p_i, (ib, ia) in enumerate(pairs):
        rb, ra = res_b[ib], res_a[ia]
        if cutoff_mode == "ca":
            db = float(np.linalg.norm(lig_heavy_b - rb["ca_xyz"][None, :], axis=1).min())
            da = float(np.linalg.norm(lig_heavy_a - ra["ca_xyz"][None, :], axis=1).min())
        else:
            db = float(cdist(rb["heavy_xyz"], lig_heavy_b).min())
            da = float(cdist(ra["heavy_xyz"], lig_heavy_a).min())
        if min(db, da) <= cutoff_A:
            selected_pair_idxs.add(p_i)

    assert len(selected_pair_idxs) >= 8, f"Pocket too small ({len(selected_pair_idxs)} res) at cutoff={cutoff_A} A"

    def are_contiguous(p1: int, p2: int) -> bool:
        ib1, ia1 = pairs[p1]
        ib2, ia2 = pairs[p2]
        rb1, rb2 = res_b[ib1], res_b[ib2]
        ra1, ra2 = res_a[ia1], res_a[ia2]
        return (
            rb1["chain_idx"] == rb2["chain_idx"]
            and rb2["res_in_chain"] == rb1["res_in_chain"] + 1
            and ra1["chain_idx"] == ra2["chain_idx"]
            and ra2["res_in_chain"] == ra1["res_in_chain"] + 1
        )

    sel_sorted = sorted(selected_pair_idxs)
    closed = set(sel_sorted)
    for x, y in zip(sel_sorted, sel_sorted[1:]):
        if y - x <= 3 and all(are_contiguous(k, k + 1) for k in range(x, y)):
            for k in range(x, y + 1):
                closed.add(k)
    sel_sorted = sorted(closed)

    segments: List[List[int]] = []
    cur_seg = [sel_sorted[0]]
    for p_i in sel_sorted[1:]:
        if p_i == cur_seg[-1] + 1 and are_contiguous(cur_seg[-1], p_i):
            cur_seg.append(p_i)
        else:
            segments.append(cur_seg)
            cur_seg = [p_i]
    segments.append(cur_seg)

    seg_caps: List[Tuple[bool, bool]] = []
    for seg in segments:
        ib_s, ia_s = pairs[seg[0]]
        ib_e, ia_e = pairs[seg[-1]]
        rb_s, ra_s = res_b[ib_s], res_a[ia_s]
        rb_e, ra_e = res_b[ib_e], res_a[ia_e]
        has_ace = (
            (rb_s["chain_idx"], rb_s["res_in_chain"] - 1) in map_b
            and (ra_s["chain_idx"], ra_s["res_in_chain"] - 1) in map_a
        )
        has_nme = (
            (rb_e["chain_idx"], rb_e["res_in_chain"] + 1) in map_b
            and (ra_e["chain_idx"], ra_e["res_in_chain"] + 1) in map_a
        )
        seg_caps.append((has_ace, has_nme))

    def build_one(
        fixer: Any,
        res_list: List[Dict[str, Any]],
        res_map: Dict[Tuple[int, int], Dict[str, Any]],
        side: int,
    ) -> Tuple[Any, Any, List[Dict[str, Any]]]:
        pos_nm = np.asarray(fixer.positions.value_in_unit(unit.nanometer), dtype=np.float64)
        new_top = app.Topology()
        new_pos: List[np.ndarray] = []
        res_meta: List[Dict[str, Any]] = []
        for seg_idx, (seg, (has_ace, has_nme)) in enumerate(zip(segments, seg_caps)):
            nc = new_top.addChain(f"S{seg_idx}")
            atom_map: Dict[int, Any] = {}
            prev_c = None

            if has_ace:
                r0 = res_list[pairs[seg[0]][side]]
                prev_r = res_map[(r0["chain_idx"], r0["res_in_chain"] - 1)]
                ace_res = new_top.addResidue("ACE", nc, id=prev_r["res_id"])
                a_ch3 = new_top.addAtom("CH3", app.Element.getBySymbol("C"), ace_res)
                a_c = new_top.addAtom("C", app.Element.getBySymbol("C"), ace_res)
                a_o = new_top.addAtom("O", app.Element.getBySymbol("O"), ace_res)
                new_pos.extend(
                    [
                        pos_nm[prev_r["by_name"]["CA"].index],
                        pos_nm[prev_r["by_name"]["C"].index],
                        pos_nm[prev_r["by_name"]["O"].index],
                    ]
                )
                new_top.addBond(a_ch3, a_c)
                new_top.addBond(a_c, a_o)
                prev_c = a_c
                res_meta.append({"seg": seg_idx, "res_id": prev_r["res_id"], "name": "ACE", "is_cap": True})

            for pos_in_seg, p_i in enumerate(seg):
                r_info = res_list[pairs[p_i][side]]
                orig_r = r_info["res_obj"]
                nr = new_top.addResidue(orig_r.name, nc, id=r_info["res_id"])
                local_map: Dict[int, Any] = {}
                is_true_cterm = (pos_in_seg == len(seg) - 1) and (not has_nme)
                for a in orig_r.atoms():
                    if a.element is None or a.element.symbol == "H":
                        continue
                    if a.name == "OXT" and not is_true_cterm:
                        continue
                    na = new_top.addAtom(a.name, a.element, nr)
                    new_pos.append(pos_nm[a.index])
                    local_map[a.index] = na
                    atom_map[a.index] = na
                if prev_c is not None:
                    new_top.addBond(prev_c, local_map[r_info["by_name"]["N"].index])
                prev_c = local_map[r_info["by_name"]["C"].index]
                res_meta.append({"seg": seg_idx, "res_id": r_info["res_id"], "name": orig_r.name, "is_cap": False})

            for a1, a2 in fixer.topology.bonds():
                if a1.index in atom_map and a2.index in atom_map and a1.residue.index == a2.residue.index:
                    new_top.addBond(atom_map[a1.index], atom_map[a2.index])

            if has_nme:
                r_last = res_list[pairs[seg[-1]][side]]
                next_r = res_map[(r_last["chain_idx"], r_last["res_in_chain"] + 1)]
                nme_res = new_top.addResidue("NME", nc, id=next_r["res_id"])
                a_n = new_top.addAtom("N", app.Element.getBySymbol("N"), nme_res)
                a_c = new_top.addAtom("C", app.Element.getBySymbol("C"), nme_res)
                new_pos.extend([pos_nm[next_r["by_name"]["N"].index], pos_nm[next_r["by_name"]["CA"].index]])
                new_top.addBond(prev_c, a_n)
                new_top.addBond(a_n, a_c)
                res_meta.append({"seg": seg_idx, "res_id": next_r["res_id"], "name": "NME", "is_cap": True})

        pos_q = unit.Quantity([Vec3(*p) for p in new_pos], unit.nanometer)
        return new_top, pos_q, res_meta

    top_b, pos_b, meta_b = build_one(fixer_b, res_b, map_b, 0)
    top_a, pos_a, _ = build_one(fixer_a, res_a, map_a, 1)
    assert top_b.getNumAtoms() == top_a.getNumAtoms(), (
        f"Heavy pocket atom mismatch: base={top_b.getNumAtoms()} vs alt={top_a.getNumAtoms()}"
    )
    return top_b, pos_b, top_a, pos_a, meta_b, trp50_info


def protonate_and_hrelax_pocket_gbn2(
    top: Any,
    pos_q: Any,
    ff: Any,
    pH: float = 7.4,
    forced_variants: Optional[List[Optional[str]]] = None,
) -> Tuple[Any, List[Optional[str]], int]:
    """Protonate pocket at `pH` and minimize only hydrogens under AMBER14 + GBn2."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    heavy_orig_A = np.asarray(pos_q.value_in_unit(unit.angstrom), dtype=np.float64)
    modeller = app.Modeller(top, pos_q)
    variants = modeller.addHydrogens(ff, pH=pH, variants=forced_variants)
    sys_omm = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    nb = next(f for f in sys_omm.getForces() if isinstance(f, openmm.NonbondedForce))
    q_float = sum(
        nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(nb.getNumParticles())
    )
    q_int = int(round(q_float))
    if abs(q_float - q_int) > 1e-3:
        raise RuntimeError(f"Non-integer pocket net charge: {q_float:.4f}")

    for a in modeller.topology.atoms():
        if a.element.symbol != "H":
            sys_omm.setParticleMass(a.index, 0.0)
    integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    plat = openmm.Platform.getPlatformByName("CPU")
    ctx = openmm.Context(sys_omm, integ, plat, {"Threads": "1"})
    ctx.setPositions(modeller.positions)
    openmm.LocalEnergyMinimizer.minimize(ctx, 1.0 * unit.kilojoule_per_mole / unit.nanometer, 250)
    modeller.positions = ctx.getState(getPositions=True).getPositions()
    del ctx, integ

    pos_A = np.asarray(modeller.positions.value_in_unit(unit.angstrom), dtype=np.float64)
    heavy_idx = [a.index for a in modeller.topology.atoms() if a.element.symbol != "H"]
    drift = float(np.linalg.norm(pos_A[heavy_idx] - heavy_orig_A, axis=1).max())
    assert drift < 1e-5, f"Protein heavy atom drifted during H-relax: {drift:.6f} A"
    return modeller, variants, q_int


def transfer_h_frames_and_hrelax(
    top_a: Any,
    pos_a: Any,
    mod_b: Any,
    ff: Any,
    forced_variants: List[Optional[str]],
    pH: float = 7.4,
) -> Tuple[Any, List[Optional[str]], int]:
    """Transfer relaxed H local frames residue-by-residue from `mod_b` -> `mod_a`, then H-relax."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from openmm import Vec3

    heavy_orig_A = np.asarray(pos_a.value_in_unit(unit.angstrom), dtype=np.float64)
    mod_a = app.Modeller(top_a, pos_a)
    vars_a = mod_a.addHydrogens(ff, pH=pH, variants=forced_variants)

    if mod_a.topology.getNumAtoms() != mod_b.topology.getNumAtoms():
        return mod_a, vars_a, -9999

    pos_b_A = np.asarray(mod_b.positions.value_in_unit(unit.angstrom), dtype=np.float64)
    pos_a_A = np.asarray(mod_a.positions.value_in_unit(unit.angstrom), dtype=np.float64)

    h_parent: Dict[int, int] = {}
    for a1, a2 in mod_a.topology.bonds():
        if a1.element.symbol == "H" and a2.element.symbol != "H":
            h_parent[a1.index] = a2.index
        elif a2.element.symbol == "H" and a1.element.symbol != "H":
            h_parent[a2.index] = a1.index

    res_b_list = list(mod_b.topology.residues())
    res_a_list = list(mod_a.topology.residues())
    assert len(res_b_list) == len(res_a_list), "Residue count mismatch after addHydrogens"

    new_pos_A = pos_a_A.copy()
    for rb, ra in zip(res_b_list, res_a_list):
        atoms_b = list(rb.atoms())
        atoms_a = list(ra.atoms())
        assert len(atoms_b) == len(atoms_a), f"Atom count mismatch in residue {ra.name}:{ra.id}"
        hb_idx = [ab.index for ab in atoms_b if ab.element.symbol != "H"]
        ha_idx = [aa.index for aa in atoms_a if aa.element.symbol != "H"]
        R_res = kabsch_rot(pos_b_A[hb_idx], pos_a_A[ha_idx])
        for ab, aa in zip(atoms_b, atoms_a):
            if aa.element.symbol == "H":
                px_a = h_parent.get(aa.index)
                if px_a is not None:
                    vec_b = pos_b_A[ab.index] - pos_b_A[px_a]
                    new_pos_A[aa.index] = pos_a_A[px_a] + (R_res @ vec_b)

    mod_a.positions = unit.Quantity([Vec3(*(p * 0.1)) for p in new_pos_A], unit.nanometer)

    sys_omm = ff.createSystem(
        mod_a.topology,
        nonbondedMethod=app.NoCutoff,
        soluteDielectric=1.0,
        solventDielectric=78.5,
    )
    nb = next(f for f in sys_omm.getForces() if isinstance(f, openmm.NonbondedForce))
    q_float = sum(
        nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(nb.getNumParticles())
    )
    q_int = int(round(q_float))
    if abs(q_float - q_int) > 1e-3:
        raise RuntimeError(f"Non-integer pocket net charge: {q_float:.4f}")

    for a in mod_a.topology.atoms():
        if a.element.symbol != "H":
            sys_omm.setParticleMass(a.index, 0.0)
    integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    plat = openmm.Platform.getPlatformByName("CPU")
    ctx = openmm.Context(sys_omm, integ, plat, {"Threads": "1"})
    ctx.setPositions(mod_a.positions)
    openmm.LocalEnergyMinimizer.minimize(ctx, 1.0 * unit.kilojoule_per_mole / unit.nanometer, 250)
    mod_a.positions = ctx.getState(getPositions=True).getPositions()
    del ctx, integ

    pos_final_A = np.asarray(mod_a.positions.value_in_unit(unit.angstrom), dtype=np.float64)
    heavy_idx = [a.index for a in mod_a.topology.atoms() if a.element.symbol != "H"]
    drift = float(np.linalg.norm(pos_final_A[heavy_idx] - heavy_orig_A, axis=1).max())
    assert drift < 1e-5, f"Protein heavy atom drifted during H-relax: {drift:.6f} A"
    return mod_a, vars_a, q_int


def eval_openmm_gbn2_triple(
    prot_top: Any,
    prot_pos: Any,
    lig_mol_h: Any,
    lig_xyz_A: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate OpenMM CustomGBForce pure GBn2 solvation energy and classical MM/GBSA."""
    import openmm
    import openmm.app as app
    import openmm.unit as unit
    from openff.toolkit import Molecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

    off_mol = Molecule.from_rdkit(lig_mol_h, allow_undefined_stereo=True)
    charge_method = "mmff94"
    try:
        off_mol.assign_partial_charges("mmff94")
    except Exception:
        off_mol.assign_partial_charges("gasteiger")
        charge_method = "gasteiger"

    smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_mol], forcefield="openff-2.2.1")
    ff = app.ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
    ff.registerTemplateGenerator(smirnoff.generator)

    lig_top = off_mol.to_topology().to_openmm()
    lig_pos = [
        openmm.Vec3(float(p[0]) * 0.1, float(p[1]) * 0.1, float(p[2]) * 0.1)
        for p in lig_xyz_A
    ] * unit.nanometer

    mod_cpx = app.Modeller(prot_top, prot_pos)
    mod_cpx.add(lig_top, lig_pos)

    def _sp(topology: Any, positions: Any) -> Tuple[float, float, float]:
        sys_gb = ff.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff,
            soluteDielectric=1.0,
            solventDielectric=78.5,
        )
        for frc in sys_gb.getForces():
            if isinstance(frc, openmm.CustomGBForce):
                frc.setForceGroup(1)
            elif isinstance(frc, openmm.NonbondedForce):
                frc.setForceGroup(2)
            else:
                frc.setForceGroup(3)
        integ = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        plat = openmm.Platform.getPlatformByName("CPU")
        ctx = openmm.Context(sys_gb, integ, plat, {"Threads": "1"})
        ctx.setPositions(positions)
        e_gb = ctx.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        e_nb = ctx.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        e_tot = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        del ctx, integ
        return float(e_gb), float(e_nb), float(e_tot)

    gb_cpx, nb_cpx, tot_cpx = _sp(mod_cpx.topology, mod_cpx.positions)
    gb_pkt, nb_pkt, _ = _sp(prot_top, prot_pos)
    gb_lig, nb_lig, _ = _sp(lig_top, lig_pos)

    dg_gbn2 = gb_cpx - gb_pkt - gb_lig
    de_mm_vac = nb_cpx - nb_pkt - nb_lig
    dg_mm_gbsa = de_mm_vac + dg_gbn2

    return {
        "charge_method": charge_method,
        "G_gbn2_cpx_kcal": round(gb_cpx, 4),
        "G_gbn2_pkt_kcal": round(gb_pkt, 4),
        "G_gbn2_lig_kcal": round(gb_lig, 4),
        "dG_gbn2_kcal": round(dg_gbn2, 4),
        "E_mm_nb_cpx_kcal": round(nb_cpx, 4),
        "E_mm_nb_pkt_kcal": round(nb_pkt, 4),
        "E_mm_nb_lig_kcal": round(nb_lig, 4),
        "dE_mm_vac_kcal": round(de_mm_vac, 4),
        "dG_mm_gbsa_kcal": round(dg_mm_gbsa, 4),
        "E_mm_tot_cpx_kcal": round(tot_cpx, 4),
    }


def _extract_prot_arrays(mod: Any) -> Dict[str, Any]:
    import openmm.unit as unit

    syms = [a.element.symbol for a in mod.topology.atoms()]
    xyz = np.asarray(mod.positions.value_in_unit(unit.angstrom), dtype=np.float64)
    is_cap = np.array([a.residue.name in ("ACE", "NME") for a in mod.topology.atoms()], dtype=bool)
    is_bb = np.array(
        [(a.name in BACKBONE_ATOMS) or (a.residue.name in ("ACE", "NME")) for a in mod.topology.atoms()],
        dtype=bool,
    )
    xh = []
    for a1, a2 in mod.topology.bonds():
        if a1.element.symbol == "H" and a2.element.symbol != "H":
            xh.append([a2.index, a1.index])
        elif a2.element.symbol == "H" and a1.element.symbol != "H":
            xh.append([a1.index, a2.index])
    return {"syms": syms, "xyz": xyz, "is_cap": is_cap, "is_bb": is_bb, "xh_bonds": np.asarray(xh, dtype=np.int32)}


def _worker(task: Tuple[Dict[str, Any], str, float, str, float, bool, bool]) -> Dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENMM_CPU_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import openmm.app as app
    import openmm.unit as unit
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    item, out_dir_s, cutoff_A, cutoff_mode, pH, run_gbn2, overwrite = task
    tid = str(item.get("pair_id") or item["target_id"])
    out_dir = Path(out_dir_s)
    npz_path = out_dir / "prep" / f"{tid}.npz"
    omm_json = out_dir / "openmm_gbn2" / f"{tid}.json"
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    if run_gbn2:
        omm_json.parent.mkdir(parents=True, exist_ok=True)

    need_prep = overwrite or not npz_path.is_file()
    need_omm = run_gbn2 and (overwrite or not omm_json.is_file())
    if not need_prep and not need_omm:
        return {"target_id": tid, "skipped": True}

    t1 = time.perf_counter()
    ff_prot = app.ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")

    lig_b = prep_ligand_ph74(item["pose_base"]["sdf"], ref_mol_hfree=None)
    lig_a = prep_ligand_ph74(item["pose_alt"]["sdf"], ref_mol_hfree=lig_b["mol_ph74"])
    assert lig_b["q_lig"] == lig_a["q_lig"], f"{tid}: ligand charge mismatch {lig_b['q_lig']} vs {lig_a['q_lig']}"
    assert lig_b["syms"] == lig_a["syms"], f"{tid}: ligand symbols mismatch"

    fixer_b = load_fixed_protein(item["pose_base"]["cif"])
    fixer_a = load_fixed_protein(item["pose_alt"]["cif"])
    top_b, pos_b, top_a, pos_a, res_meta, trp50_info = build_unified_capped_pockets(
        fixer_b,
        fixer_a,
        lig_b["heavy_xyz"],
        lig_a["heavy_xyz"],
        cutoff_A=cutoff_A,
        cutoff_mode=cutoff_mode,
    )

    pb_arr = np.asarray(pos_b.value_in_unit(unit.angstrom), dtype=np.float64)
    pa_arr = np.asarray(pos_a.value_in_unit(unit.angstrom), dtype=np.float64)
    R_pkt = kabsch_rot(pa_arr, pb_arr)
    pa_al = (pa_arr - pa_arr.mean(axis=0)) @ R_pkt.T + pb_arr.mean(axis=0)
    pkt_heavy_rmsd = float(np.sqrt(np.mean(np.sum((pa_al - pb_arr) ** 2, axis=-1))))
    exact_shared = float(np.max(np.abs(pb_arr - pa_arr))) < 1e-6

    mod_b, vars_b, q_prot_b = protonate_and_hrelax_pocket_gbn2(top_b, pos_b, ff_prot, pH=pH, forced_variants=None)
    if exact_shared:
        mod_a, vars_a, q_prot_a = mod_b, vars_b, q_prot_b
    else:
        mod_a, vars_a, q_prot_a = transfer_h_frames_and_hrelax(top_a, pos_a, mod_b, ff_prot, vars_b, pH=pH)
        if mod_a.topology.getNumAtoms() != mod_b.topology.getNumAtoms() or q_prot_a != q_prot_b:
            norm_vars = ["HIE" if v == "HIP" else v for v in vars_b]
            mod_b, vars_b, q_prot_b = protonate_and_hrelax_pocket_gbn2(
                top_b, pos_b, ff_prot, pH=pH, forced_variants=norm_vars
            )
            mod_a, vars_a, q_prot_a = transfer_h_frames_and_hrelax(
                top_a, pos_a, mod_b, ff_prot, norm_vars, pH=pH
            )

    assert mod_b.topology.getNumAtoms() == mod_a.topology.getNumAtoms(), f"{tid}: pocket atom mismatch"
    assert q_prot_b == q_prot_a, f"{tid}: pocket charge mismatch"

    pa_b = _extract_prot_arrays(mod_b)
    pa_a = _extract_prot_arrays(mod_a)
    assert pa_b["syms"] == pa_a["syms"], f"{tid}: protonated pocket symbols mismatch"

    n_prot = len(pa_b["syms"])
    n_lig = len(lig_b["syms"])
    n_tot = n_prot + n_lig
    q_lig = int(lig_b["q_lig"])
    q_cpx = int(q_prot_b + q_lig)
    all_elems = sorted(set(pa_b["syms"]) | set(lig_b["syms"]))
    so3lr_ok = set(all_elems).issubset(SO3LR_SUPPORTED_ELEMS)

    tmp_npz = npz_path.with_name(f".{npz_path.name}.{os.getpid()}.tmp.npz")
    np.savez(
        tmp_npz,
        prot_syms=np.array(pa_b["syms"]),
        prot_xyz_base=pa_b["xyz"].astype(np.float64),
        prot_xyz_alt=pa_a["xyz"].astype(np.float64),
        prot_is_cap=pa_b["is_cap"],
        prot_is_bb=pa_b["is_bb"],
        prot_xh_bonds=pa_b["xh_bonds"],
        lig_syms=np.array(lig_b["syms"]),
        lig_xyz_base=lig_b["xyz"].astype(np.float64),
        lig_xyz_alt=lig_a["xyz"].astype(np.float64),
        lig_xh_bonds=lig_b["xh_bonds"],
        q_prot=int(q_prot_b),
        q_lig=int(q_lig),
        q_complex=int(q_cpx),
        so3lr_supported=bool(so3lr_ok),
        cutoff_A=float(cutoff_A),
        cutoff_mode=str(cutoff_mode),
        trp50_rotamer_matched=bool(trp50_info["trp50_rotamer_matched"]),
    )
    os.replace(tmp_npz, npz_path)
    t_prep = time.perf_counter() - t1

    if not need_omm:
        return {
            "target_id": tid,
            "skipped": False,
            "n_tot": n_tot,
            "q_prot": q_prot_b,
            "q_lig": q_lig,
            "pkt_rmsd": pkt_heavy_rmsd,
            "trp50_matched": trp50_info["trp50_rotamer_matched"],
            "d_pkt_gb": 0.0,
            "ddG_gb": 0.0,
            "mmgbsa": 0.0,
            "t_tot": t_prep,
        }

    t_gb0 = time.perf_counter()
    gb_base = eval_openmm_gbn2_triple(mod_b.topology, mod_b.positions, lig_b["mol_h"], lig_b["xyz"])
    gb_alt = eval_openmm_gbn2_triple(mod_a.topology, mod_a.positions, lig_a["mol_h"], lig_a["xyz"])
    t_gb = time.perf_counter() - t_gb0

    his_vars = [f"{rm['res_id']}:{v}" for rm, v in zip(res_meta, vars_b) if rm["name"] == "HIS"]
    d_pkt_gb = round(gb_alt["G_gbn2_pkt_kcal"] - gb_base["G_gbn2_pkt_kcal"], 4)
    out_rec: Dict[str, Any] = {
        "target_id": tid,
        "engine": "openmm_gbn2",
        "status": "ok",
        "anti_drift_h_transfer": True,
        "shared_receptor_exact": bool(exact_shared),
        "pocket_heavy_rmsd_A": round(pkt_heavy_rmsd, 4),
        "dG_gbn2_pkt_alt_minus_base_kcal": d_pkt_gb,
        **trp50_info,
        "dataset": item.get("dataset", ""),
        "label": int(item.get("label", -1)),
        "is_frag": bool(item.get("is_frag", False)),
        "butina040_series": int(item.get("butina040_series", -1)),
        "n_prot_atoms": int(n_prot),
        "n_lig_atoms": int(n_lig),
        "n_total_atoms": int(n_tot),
        "n_pocket_res_excl_caps": sum(1 for rm in res_meta if not rm["is_cap"]),
        "q_prot": int(q_prot_b),
        "q_lig": int(q_lig),
        "q_complex": int(q_cpx),
        "so3lr_supported": bool(so3lr_ok),
        "elements": all_elems,
        "his_variants": his_vars,
        "cutoff_A": float(cutoff_A),
        "cutoff_mode": str(cutoff_mode),
        "base": gb_base,
        "alt": gb_alt,
        "ddG_gbn2_alt_minus_base_kcal": round(gb_alt["dG_gbn2_kcal"] - gb_base["dG_gbn2_kcal"], 4),
        "ddG_mm_gbsa_alt_minus_base_kcal": round(gb_alt["dG_mm_gbsa_kcal"] - gb_base["dG_mm_gbsa_kcal"], 4),
        "timing_prep_s": round(t_prep, 3),
        "timing_gbn2_s": round(t_gb, 3),
        "npz": str(npz_path),
    }
    atomic_write_json(omm_json, out_rec)
    return {
        "target_id": tid,
        "skipped": False,
        "n_tot": n_tot,
        "q_prot": q_prot_b,
        "q_lig": q_lig,
        "pkt_rmsd": pkt_heavy_rmsd,
        "trp50_matched": trp50_info["trp50_rotamer_matched"],
        "d_pkt_gb": d_pkt_gb,
        "ddG_gb": out_rec["ddG_gbn2_alt_minus_base_kcal"],
        "mmgbsa": out_rec["ddG_mm_gbsa_alt_minus_base_kcal"],
        "t_tot": t_prep + t_gb,
    }


def run_prep_gbn2(
    manifest_path: Path,
    out_dir: Path,
    workers: int = 8,
    cutoff_A: float = 10.0,
    cutoff_mode: str = "ca",
    pH: float = 7.4,
    run_gbn2: bool = True,
    target_id: str = "",
    limit: int = 0,
    overwrite: bool = False,
) -> None:
    """Run anti-drift OpenMM pocket prep and optional GBn2 solvation scoring across a manifest."""
    pairs = json.loads(manifest_path.read_text())["pairs"]
    if target_id:
        pairs = [p for p in pairs if str(p.get("pair_id") or p["target_id"]) == target_id or p["target_id"] == target_id]
    if limit > 0:
        pairs = pairs[:limit]

    t0 = time.perf_counter()
    max_w = max(1, min(int(workers), 8, max(len(pairs), 1)))
    print(
        f"[prep_gbn2] Processing {len(pairs)} pairs (workers={max_w}, cutoff={cutoff_A} A {cutoff_mode}, gbn2={run_gbn2})",
        flush=True,
    )
    tasks = [(p, str(out_dir), cutoff_A, cutoff_mode, pH, run_gbn2, overwrite) for p in pairs]
    done = 0
    if max_w == 1:
        for tk in tasks:
            r = _worker(tk)
            done += 1
            _log_worker_result(done, len(pairs), r)
    else:
        with ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            for f in as_completed(futs):
                r = f.result()
                done += 1
                _log_worker_result(done, len(pairs), r)
    print(f"[prep_gbn2] DONE {done}/{len(pairs)} in {time.perf_counter() - t0:.1f}s", flush=True)


def _log_worker_result(done: int, total: int, r: Dict[str, Any]) -> None:
    if r.get("skipped"):
        print(f"[{done:2d}/{total}] SKIP {r['target_id']}", flush=True)
    else:
        trp_tag = "OK" if r.get("trp50_matched", True) else "MISMATCH"
        print(
            f"[{done:2d}/{total}] {r['target_id']:19s} N={r['n_tot']:3d} q={r['q_prot']:+d}/{r['q_lig']:+d} "
            f"pkt_rmsd={r['pkt_rmsd']:.2f}A trp50={trp_tag} dPktGB={r['d_pkt_gb']:+6.2f} | "
            f"ddG_GBn2={r['ddG_gb']:+6.2f} MMGBSA={r['mmgbsa']:+7.2f} ({r['t_tot']:.1f}s)",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Anti-drift OpenMM/AMBER14 + GBn2 pocket preparation and solvation scoring."
    )
    ap.add_argument("--config", type=Path, default=None, help="Optional repository config file.")
    ap.add_argument("--manifest", type=Path, required=True, help="Pairwise basin manifest JSON.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for prep/ and openmm_gbn2/.")
    ap.add_argument("--workers", type=int, default=8, help="CPU worker count (capped at 8).")
    ap.add_argument("--cutoff", type=float, default=10.0, help="Pocket cutout radius in Angstroms.")
    ap.add_argument("--cutoff-mode", type=str, default="ca", choices=("ca", "heavy"))
    ap.add_argument("--ph", type=float, default=7.4, help="Target pH for protein protonation.")
    ap.add_argument("--prep-only", action="store_true", help="Write prepped .npz files without GBn2 energy eval.")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N pairs (0 = all).")
    ap.add_argument("--target-id", type=str, default="", help="Process only one target_id / pair_id.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    try:
        tmp_dir = resolve_path(cfg, "paths", "tmp_dir")
    except KeyError:
        tmp_dir = Path(tempfile.gettempdir())
    os.environ.setdefault("TMPDIR", str(tmp_dir))
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"]

    run_prep_gbn2(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        workers=args.workers,
        cutoff_A=args.cutoff,
        cutoff_mode=args.cutoff_mode,
        pH=args.ph,
        run_gbn2=not args.prep_only,
        target_id=args.target_id,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
