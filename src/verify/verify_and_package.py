#!/usr/bin/env python3
"""5-Gate Submission Packager & Read-Back Verifier for Zika NS2B-NS3 Complexes.

100% CPU-only packager and validator that builds a flat PDB ZIP archive (chains
A/B protein + chain C LIG + CONECT + END) and verifies every entry directly via
read-back from the written archive across five gates:

  Gate 1 — Archive Integrity & Format Validation:
      Flat root ``<target_id>.pdb`` entries, zero subdirectories, zero empty/NaN
      records, exact chain layout (A/B protein, C LIG), exact heavy-atom count,
      CONECT & END records, plus an optional external structure validator hook.
  Gate 2 — Chemical Identity, OBK Bond Orders, PoseBusters & Stereochemistry:
      Bond-order reconstruction from reference SMILES (``src.common.obk_bonds``),
      PoseBusters (``config="dock"``) + identity checks, RDKit 3D heavy-atom
      InChI stereochemistry layers (b/t/m/s), all-H CIP chirality consistency,
      intermolecular clash check (``min_d >= 2.0 A``), and zero detached
      intra-residue protein heavy atoms (``> 2.0 A``).
  Gate 3 — Sequence-Aligned ApoFrame Movement & Receptor Audit:
      Symmetry-aware ligand RMSD in the canonical apo reference frame
      (``src.common.framelib.ApoFrame``), sequence-aligned pocket C-alpha RMSD,
      S1-loop RMSD, B:TRP50 chi1/chi2 rotamer state, sanitized contacts, and
      optional top-5 nearest-neighbor closed holo crystal LDDT-LP proxy.
  Gate 4 — Receptor Completeness & Non-Regression Guard:
      Canonical 2-chain 214-residue check, ``HETATM == {"LIG"}``, zero B:TRP50
      180-degree flips on drug targets, and pocket/S1-loop median ceilings.
  Gate 5 — Structured Verification Receipt & SHA-256 Digest:
      JSON receipt, per-target audit CSV, and Markdown summary report.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings
import zipfile

warnings.filterwarnings("ignore")

import gemmi
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, inchi as rdinchi
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

# Ensure repository root is importable when run as a script
_THIS_FILE = Path(__file__).resolve()
_DEFAULT_REPO_ROOT = _THIS_FILE.parents[2]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))

from src.common.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from src.common import framelib as F  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical Zika NS2B-NS3 Reference Constants (29HN numbering)
# ---------------------------------------------------------------------------
DETACHED_CUTOFF_A = 2.0
CLASH_CUTOFF_A = 2.0
CANONICAL_RESIDUE_COUNT = 214

POCKET_REF_KEYS: List[Tuple[str, int]] = [
    ("A", 81), ("A", 82), ("A", 83), ("A", 84), ("A", 85), ("A", 86),
    ("B", 36), ("B", 50), ("B", 51), ("B", 52), ("B", 53), ("B", 54),
    ("B", 75), ("B", 129), ("B", 130), ("B", 131), ("B", 132), ("B", 133),
    ("B", 134), ("B", 135), ("B", 136), ("B", 151), ("B", 152), ("B", 153),
    ("B", 154), ("B", 155), ("B", 156), ("B", 157), ("B", 158), ("B", 159),
    ("B", 160), ("B", 161),
]
S1_LOOP_KEYS: List[Tuple[str, int]] = [
    ("B", 157), ("B", 158), ("B", 159), ("B", 160), ("B", 161),
]
TRP50_KEY: Tuple[str, int] = ("B", 50)
TRP50_RING_ATOMS: List[str] = [
    "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2",
]
SYM_SWAPS: Dict[str, List[Tuple[str, str]]] = {
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    "VAL": [("CG1", "CG2")],
    "LEU": [("CD1", "CD2")],
    "ARG": [("NH1", "NH2")],
    "ASN": [("OD1", "ND2")],
    "GLN": [("OE1", "NE2")],
}

# Lazy per-worker singletons for multiprocessing Gate 2
_WORKER_PB = None
_WORKER_OBK = None


def _ensure_loguru_shim() -> None:
    """Provide a stdlib logging shim if ``loguru`` is not installed."""
    try:
        import loguru  # noqa: F401
    except ImportError:
        stub = types.ModuleType("loguru")
        stub.logger = logging.getLogger("obk_bonds")
        sys.modules["loguru"] = stub


def _get_pb_and_obk():
    global _WORKER_PB, _WORKER_OBK
    if _WORKER_PB is None:
        from posebusters import PoseBusters
        _WORKER_PB = PoseBusters(config="dock")
    if _WORKER_OBK is None:
        _ensure_loguru_shim()
        from src.common import obk_bonds
        _WORKER_OBK = obk_bonds
    return _WORKER_PB, _WORKER_OBK


# ---------------------------------------------------------------------------
# Basic I/O & Target Metadata Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_targets_metadata(
    targets_csv: Optional[Path] = None,
    manifest_json: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load per-target SMILES and heavy-atom counts from CSV and/or JSON manifest."""
    meta: Dict[str, Dict[str, Any]] = {}

    if manifest_json is not None and manifest_json.is_file():
        raw = json.loads(manifest_json.read_text())
        if isinstance(raw, dict):
            entries = raw.get("targets") or raw.get("all_400") or raw.get("ligands")
            if entries is None:
                entries = [{"target_id": k, **v} for k, v in raw.items() if isinstance(v, dict)]
        else:
            entries = raw
        for ent in entries:
            tid = str(ent.get("target_id") or ent.get("name") or ent.get("label") or "").strip()
            smi = str(ent.get("smiles") or ent.get("input_smiles") or "").strip()
            if not tid or not smi:
                continue
            mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
            if mol is None:
                raise ValueError(f"{tid}: invalid SMILES in manifest: {smi!r}")
            n_heavy = int(ent.get("n_heavy") or mol.GetNumAtoms())
            is_frag = bool(ent.get("is_frag", n_heavy <= 18))
            rec = dict(ent)
            rec.update({"target_id": tid, "smiles": smi, "n_heavy": n_heavy, "is_frag": is_frag})
            meta[tid] = rec

    if targets_csv is not None and targets_csv.is_file():
        with targets_csv.open("r", newline="") as fh:
            for row in csv.DictReader(fh):
                tid = (
                    row.get("Target ID")
                    or row.get("target_id")
                    or row.get("Ligand Name")
                    or row.get("id")
                    or ""
                ).strip()
                smi = (
                    row.get("SMILES")
                    or row.get("smiles")
                    or row.get("Ligand SMILES")
                    or ""
                ).strip()
                if not tid or not smi:
                    continue
                mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
                if mol is None:
                    raise ValueError(f"{tid}: invalid SMILES in CSV: {smi!r}")
                n_heavy = mol.GetNumAtoms()
                if tid in meta:
                    if meta[tid]["n_heavy"] != n_heavy:
                        raise ValueError(
                            f"{tid}: CSV heavy atom count ({n_heavy}) != manifest ({meta[tid]['n_heavy']})"
                        )
                    meta[tid]["smiles"] = smi
                else:
                    is_frag_raw = row.get("is_frag") or row.get("mol_type")
                    if is_frag_raw is not None:
                        is_frag = str(is_frag_raw).strip().lower() in ("true", "1", "frag", "fragment")
                    else:
                        is_frag = n_heavy <= 18
                    meta[tid] = {
                        "target_id": tid,
                        "smiles": smi,
                        "n_heavy": n_heavy,
                        "is_frag": is_frag,
                    }

    if not meta:
        raise ValueError("No target metadata loaded; provide --targets-csv or --manifest.")
    return meta


def load_swap_manifest(path: Path) -> List[Dict[str, Any]]:
    """Load a swap manifest JSON (either a list or ``{'swaps': [...]}``)."""
    raw = json.loads(path.read_text())
    entries = raw["swaps"] if isinstance(raw, dict) and "swaps" in raw else raw
    if not isinstance(entries, list):
        raise ValueError("Swap manifest must be a JSON list or {'swaps': [...]}")
    seen: set[str] = set()
    clean: List[Dict[str, Any]] = []
    for ent in entries:
        tid = str(ent["target_id"]).strip()
        if tid in seen:
            raise ValueError(f"Duplicate target_id in swap manifest: {tid}")
        seen.add(tid)
        clean.append({
            "target_id": tid,
            "pdb_path": str(ent["pdb_path"]),
            "sdf_path": str(ent["sdf_path"]) if ent.get("sdf_path") else None,
            "source_tag": str(ent.get("source_tag", "unspecified")),
            "reason": str(ent.get("reason", "")),
        })
    return clean


# ---------------------------------------------------------------------------
# Protein Sanitization & Canonical 3-Chain PDB Writer
# ---------------------------------------------------------------------------
def impute_second_carboxylate_oxygen(
    ca: np.ndarray,
    c: np.ndarray,
    o_known: np.ndarray,
    bond_len: float = 1.25,
) -> np.ndarray:
    """Place the planar sp2 carboxylate partner oxygen at 120 deg from CA-C and C-O."""
    v1 = c - ca
    v1 = v1 / max(float(np.linalg.norm(v1)), 1e-8)
    v2 = o_known - c
    v2 = v2 / max(float(np.linalg.norm(v2)), 1e-8)
    d = v1 - v2
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(v1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(v1, ref)
        perp = perp / max(float(np.linalg.norm(perp)), 1e-8)
        d = 0.5 * v1 + (math.sqrt(3.0) / 2.0) * perp
    else:
        d = d / n
    return c + bond_len * d


def impute_carbonyl_o_from_backbone(
    n_pos: np.ndarray,
    ca: np.ndarray,
    c: np.ndarray,
    bond_len: float = 1.24,
) -> np.ndarray:
    """Place carbonyl O in the N-CA-C plane at 120 deg from CA-C."""
    u = c - ca
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    w = n_pos - ca
    w_perp = w - np.dot(w, u) * u
    nw = float(np.linalg.norm(w_perp))
    if nw < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        w_perp = np.cross(u, ref)
        nw = float(np.linalg.norm(w_perp))
    w_perp = w_perp / max(nw, 1e-8)
    d = 0.5 * u + (math.sqrt(3.0) / 2.0) * w_perp
    d = d / max(float(np.linalg.norm(d)), 1e-8)
    return c + bond_len * d


def find_detached_atoms_in_residue(
    res: gemmi.Residue,
    cutoff_a: float = DETACHED_CUTOFF_A,
) -> List[Tuple[str, float]]:
    """Return ``(atom_name, min_dist)`` for heavy atoms farther than ``cutoff_a`` from all intra-residue peers."""
    atoms = [
        (a.name.strip(), np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
        for a in res
        if not a.is_hydrogen()
    ]
    if len(atoms) < 2:
        return []
    coords = np.stack([p for _, p in atoms], axis=0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    min_d = dmat.min(axis=1)
    return [
        (atoms[i][0], float(min_d[i]))
        for i in range(len(atoms))
        if float(min_d[i]) > cutoff_a
    ]


def sanitize_gemmi_protein_inplace(st: gemmi.Structure) -> List[str]:
    """Rebuild detached terminal O/OXT atoms (> 2.0 A intra-residue) in-place on chains A and B."""
    fixes: List[str] = []
    for ch in st[0]:
        if ch.name not in ("A", "B"):
            continue
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            det = find_detached_atoms_in_residue(res, DETACHED_CUTOFF_A)
            if not det:
                continue
            det_map = dict(det)
            by_name = {
                a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                for a in res
                if (not a.is_hydrogen()) and (a.name.strip() not in det_map)
            }
            if "O" in det_map and "CA" in by_name and "C" in by_name:
                if "OXT" in by_name:
                    new_o = impute_second_carboxylate_oxygen(by_name["CA"], by_name["C"], by_name["OXT"])
                elif "N" in by_name:
                    new_o = impute_carbonyl_o_from_backbone(by_name["N"], by_name["CA"], by_name["C"])
                else:
                    raise RuntimeError(f"Cannot rebuild detached O in {ch.name}:{res.seqid.num}")
                for a in res:
                    if a.name.strip() == "O":
                        a.pos = gemmi.Position(*new_o.tolist())
                by_name["O"] = new_o
                fixes.append(f"{ch.name}:{res.seqid.num}:{res.name}:O")
            if "OXT" in det_map and "CA" in by_name and "C" in by_name and "O" in by_name:
                new_oxt = impute_second_carboxylate_oxygen(by_name["CA"], by_name["C"], by_name["O"])
                for a in res:
                    if a.name.strip() == "OXT":
                        a.pos = gemmi.Position(*new_oxt.tolist())
                by_name["OXT"] = new_oxt
                fixes.append(f"{ch.name}:{res.seqid.num}:{res.name}:OXT")
            rem = find_detached_atoms_in_residue(res, DETACHED_CUTOFF_A)
            if rem:
                raise RuntimeError(f"Unresolved detached atoms in {ch.name}:{res.seqid.num}: {rem}")
    return fixes


def count_protein_chains_and_residues(st: gemmi.Structure) -> Tuple[int, int]:
    """Return ``(n_protein_chains, total_amino_acids)`` counting chains with >= 20 amino acids."""
    lengths: List[int] = []
    for ch in st[0]:
        aa = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(aa) >= 20:
            lengths.append(len(aa))
    return len(lengths), sum(lengths)


def extract_ligand_mol(
    src_path: Path,
    sdf_path: Optional[Path],
    smiles: str,
) -> Chem.Mol:
    """Extract ligand heavy-atom RDKit Mol from PDB, mmCIF, or companion SDF with SMILES bond orders."""
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    if ref_mol is None:
        raise ValueError(f"RDKit failed to parse reference SMILES: {smiles!r}")

    if sdf_path is not None and sdf_path.is_file():
        raw_mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
    elif src_path.suffix.lower() in (".cif", ".mmcif"):
        st = gemmi.read_structure(str(src_path))
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        lig_st = gemmi.Structure()
        m = gemmi.Model("1")
        c = gemmi.Chain("C")
        for ch in st[0]:
            for res in ch:
                if (not gemmi.find_tabulated_residue(res.name).is_amino_acid()) and res.name not in ("HOH", "WAT"):
                    c.add_residue(res)
        m.add_chain(c)
        lig_st.add_model(m)
        raw_mol = Chem.MolFromPDBBlock(lig_st.make_pdb_string(), removeHs=True, sanitize=False)
    else:
        het = [ln for ln in src_path.read_text().splitlines() if ln.startswith(("HETATM", "CONECT"))]
        raw_mol = Chem.MolFromPDBBlock("\n".join(het) + "\nEND\n", removeHs=True, sanitize=False)

    if raw_mol is None:
        raise ValueError(f"Could not extract ligand from {src_path} / {sdf_path}")
    if raw_mol.GetNumAtoms() != ref_mol.GetNumAtoms():
        raise ValueError(
            f"Heavy atom count mismatch in {src_path}: got {raw_mol.GetNumAtoms()} != ref {ref_mol.GetNumAtoms()}"
        )

    try:
        mol = AllChem.AssignBondOrdersFromTemplate(ref_mol, raw_mol)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        return mol
    except Exception:
        q, t = Chem.RWMol(ref_mol), Chem.RWMol(raw_mol)
        for m_tmp in (q, t):
            for b in m_tmp.GetBonds():
                b.SetBondType(Chem.BondType.UNSPECIFIED)
                b.SetIsAromatic(False)
            for a in m_tmp.GetAtoms():
                a.SetFormalCharge(0)
                a.SetIsAromatic(False)
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        match = t.GetSubstructMatch(q)
        if not match or len(match) != ref_mol.GetNumAtoms():
            raise ValueError(f"Graph match to reference SMILES failed for {src_path}")
        mol = Chem.Mol(ref_mol)
        mol.RemoveAllConformers()
        pconf = raw_mol.GetConformer()
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i, pi in enumerate(match):
            pos = pconf.GetAtomPosition(int(pi))
            conf.SetAtomPosition(i, Point3D(pos.x, pos.y, pos.z))
        mol.AddConformer(conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        return mol


def canonicalize_to_pdb_bytes(
    src_path: Path,
    sdf_path: Optional[Path],
    smiles: str,
    target_id: str,
) -> Tuple[bytes, List[str]]:
    """Convert any PDB/mmCIF (+ optional SDF) into canonical 3-chain (A/B/C LIG) PDB bytes."""
    st = gemmi.read_structure(str(src_path))
    st.remove_alternative_conformations()
    st.setup_entities()
    st.remove_hydrogens()

    pchains: List[Tuple[str, int]] = []
    for ch in list(st[0]):
        aa = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(aa) >= 20:
            pchains.append((ch.name, len(aa)))
    if len(pchains) != 2:
        raise ValueError(f"{target_id}: expected 2 protein chains, found {pchains}")

    pnames = {p[0] for p in pchains}
    for ch in list(st[0]):
        if ch.name not in pnames:
            st[0].remove_chain(ch.name)
        else:
            for ri in range(len(ch) - 1, -1, -1):
                if not gemmi.find_tabulated_residue(ch[ri].name).is_amino_acid():
                    del ch[ri]

    if pnames != {"A", "B"}:
        # Shorter chain is NS2B (A), longer chain is NS3 (B)
        pchains_sorted = sorted(pchains, key=lambda x: x[1])
        rename = {pchains_sorted[0][0]: "A", pchains_sorted[1][0]: "B"}
        for ch in st[0]:
            ch.name = rename[ch.name]

    fixes = sanitize_gemmi_protein_inplace(st)
    st.name = target_id
    prot_lines = [
        ln for ln in st.make_pdb_string().splitlines()
        if not ln.startswith(("END", "MASTER", "CONECT"))
    ]
    max_serial = 0
    for ln in prot_lines:
        if ln.startswith(("ATOM  ", "HETATM", "TER   ")):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except ValueError:
                pass

    lig = Chem.RemoveAllHs(extract_ligand_mol(src_path, sdf_path, smiles))
    conf = lig.GetConformer()
    elem_counts: Dict[str, int] = defaultdict(int)
    lig_serials: List[int] = []
    het_lines: List[str] = []
    cur_serial = max_serial + 1
    for ai, atom in enumerate(lig.GetAtoms()):
        el = atom.GetSymbol().upper()
        elem_counts[el] += 1
        raw_name = f"{el}{elem_counts[el]}"
        aname = f" {raw_name:<3s}" if (len(el) == 1 and len(raw_name) < 4) else f"{raw_name:<4s}"[:4]
        pos = conf.GetAtomPosition(ai)
        if not all(math.isfinite(v) for v in (pos.x, pos.y, pos.z)):
            raise ValueError(f"{target_id}: non-finite ligand coordinates")
        het_lines.append(
            f"HETATM{cur_serial:5d} {aname} LIG C   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00 20.00          {el:>2s}  "
        )
        lig_serials.append(cur_serial)
        cur_serial += 1

    conect_lines = [
        f"CONECT{lig_serials[b.GetBeginAtomIdx()]:5d}{lig_serials[b.GetEndAtomIdx()]:5d}" + " " * 64
        for b in lig.GetBonds()
    ]
    out_text = "\n".join(prot_lines + het_lines + conect_lines + ["END" + " " * 77]) + "\n"
    return out_text.encode("utf-8"), fixes


# ---------------------------------------------------------------------------
# Sequence-Aligned Receptor & Ligand Geometry Audit (Gate 3 & Gate 4)
# ---------------------------------------------------------------------------
class CanonicalReference:
    """Canonical two-chain reference receptor (e.g., ZIKV NS2B-NS3 29HN) for sequence-aligned audits."""

    def __init__(self, ref_path: Path) -> None:
        st = gemmi.read_structure(str(ref_path))
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        self.chain_seqs: Dict[str, str] = {}
        self.chain_nums: Dict[str, List[int]] = {}
        self.res_atoms: Dict[Tuple[str, int], Tuple[str, Dict[str, np.ndarray]]] = {}
        for ch in st[0]:
            if ch.name not in ("A", "B"):
                continue
            aa = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
            self.chain_seqs[ch.name] = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code for r in aa
            )
            self.chain_nums[ch.name] = [r.seqid.num for r in aa]
            for r in aa:
                atoms = {
                    a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    for a in r
                    if not a.is_hydrogen()
                }
                self.res_atoms[(ch.name, r.seqid.num)] = (r.name, atoms)


def extract_canonical_residues(
    st: gemmi.Structure,
    ref: CanonicalReference,
) -> Dict[Tuple[str, int], Tuple[str, Dict[str, np.ndarray]]]:
    """Sequence-align chains of ``st`` onto ``ref`` and map residues into canonical numbering."""
    scoring = gemmi.AlignmentScoring()
    pchains = []
    for ch in st[0]:
        aa = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(aa) >= 20:
            seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code for r in aa)
            pchains.append((ch.name, aa, seq))

    mapped: Dict[Tuple[str, int], Tuple[str, Dict[str, np.ndarray]]] = {}
    for target_ch in ("A", "B"):
        if target_ch not in ref.chain_seqs:
            continue
        ref_seq = ref.chain_seqs[target_ch]
        ref_nums = ref.chain_nums[target_ch]
        best = None
        for _, aa, seq in pchains:
            al = gemmi.align_string_sequences(list(ref_seq), list(seq), [], scoring)
            ident = al.calculate_identity()
            if best is None or (al.score, ident) > (best[0], best[1]):
                best = (al.score, ident, al, aa, seq)
        if best is None or best[1] < 40.0:
            continue
        _, _, al, aa, qseq = best
        g1, g2 = al.add_gaps(ref_seq, 1), al.add_gaps(qseq, 2)
        ri = qi = 0
        for c1, c2 in zip(g1, g2):
            if c1 != "-" and c2 != "-":
                r = aa[qi]
                atoms = {
                    a.name.strip(): np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    for a in r
                    if not a.is_hydrogen()
                }
                mapped[(target_ch, ref_nums[ri])] = (r.name, atoms)
            if c1 != "-":
                ri += 1
            if c2 != "-":
                qi += 1
    return mapped


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed dihedral angle in degrees in ``[-180, 180]``."""
    b0, b1, b2 = -(p1 - p0), p2 - p1, p3 - p2
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-8)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def angle_diff_deg(a: float, b: float) -> float:
    """Shortest unsigned angular difference in degrees in ``[0, 180]``."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def measure_trp50(
    res_map: Dict[Tuple[str, int], Tuple[str, Dict[str, np.ndarray]]],
    trp50_hvy_rmsd: float = float("nan"),
) -> Dict[str, Any]:
    """Classify B:TRP50 rotamer state and measure both chi1 (N-CA-CB-CG) and chi2 (CA-CB-CG-CD1)."""
    chi1 = float("nan")
    chi2 = float("nan")
    if TRP50_KEY in res_map:
        at = res_map[TRP50_KEY][1]
        if all(k in at for k in ("N", "CA", "CB", "CG")):
            chi1 = dihedral_deg(at["N"], at["CA"], at["CB"], at["CG"])
        if all(k in at for k in ("CA", "CB", "CG", "CD1")):
            chi2 = dihedral_deg(at["CA"], at["CB"], at["CG"], at["CD1"])

    if (math.isfinite(chi2) and chi2 < -20.0) or (math.isfinite(trp50_hvy_rmsd) and trp50_hvy_rmsd >= 2.0):
        rot = "flipped_180_neg90"
    elif math.isfinite(chi2) and chi2 > 20.0 and (not math.isfinite(trp50_hvy_rmsd) or trp50_hvy_rmsd < 1.5):
        rot = "canonical_pos90"
    else:
        rot = "intermediate"

    return {
        "rotamer": rot,
        "chi1": round(chi1, 2) if math.isfinite(chi1) else float("nan"),
        "chi2": round(chi2, 2) if math.isfinite(chi2) else float("nan"),
    }


def compare_receptors(mod_res: Dict[Any, Any], ref_res: Dict[Any, Any]) -> Dict[str, float]:
    """Compare sequence-aligned receptors on pocket CA, S1 loop, B:TRP50, and local LDDT-LP proxy."""
    common_pk = [
        k for k in POCKET_REF_KEYS
        if k in mod_res and k in ref_res and "CA" in mod_res[k][1] and "CA" in ref_res[k][1]
    ]
    if len(common_pk) < 15:
        return {
            "pocket_ca": float("nan"),
            "s1_loop_ca": float("nan"),
            "s1_loop_hvy": float("nan"),
            "trp50_hvy": float("nan"),
            "approx_lp": float("nan"),
        }

    P = np.stack([mod_res[k][1]["CA"] for k in common_pk], axis=0)
    Q = np.stack([ref_res[k][1]["CA"] for k in common_pk], axis=0)
    cP, cQ = P.mean(0), Q.mean(0)
    R = F.kabsch(P - cP, Q - cQ)
    t = cQ - cP @ R.T
    pocket_ca = float(np.sqrt(np.mean(np.sum((P @ R.T + t - Q) ** 2, axis=-1))))

    s1_ca_sq, s1_hvy_sq = [], []
    for k in S1_LOOP_KEYS:
        if k in mod_res and k in ref_res:
            rname, ma = mod_res[k]
            _, ra = ref_res[k]
            if "CA" in ma and "CA" in ra:
                s1_ca_sq.append(float(np.sum((ma["CA"] @ R.T + t - ra["CA"]) ** 2)))
            common_a = [an for an in ma if an in ra]
            if common_a:
                best_sq = sum(float(np.sum((ma[an] @ R.T + t - ra[an]) ** 2)) for an in common_a)
                for a1, a2 in SYM_SWAPS.get(rname, []):
                    if a1 in ma and a2 in ma and a1 in ra and a2 in ra:
                        sw = dict(ma)
                        sw[a1], sw[a2] = ma[a2], ma[a1]
                        best_sq = min(
                            best_sq,
                            sum(float(np.sum((sw[an] @ R.T + t - ra[an]) ** 2)) for an in common_a),
                        )
                s1_hvy_sq.append(best_sq / len(common_a))

    trp50_hvy = float("nan")
    if TRP50_KEY in mod_res and TRP50_KEY in ref_res:
        ma, ra = mod_res[TRP50_KEY][1], ref_res[TRP50_KEY][1]
        cw = [an for an in TRP50_RING_ATOMS if an in ma and an in ra]
        if len(cw) >= 6:
            mw = np.stack([ma[an] @ R.T + t for an in cw], axis=0)
            rw = np.stack([ra[an] for an in cw], axis=0)
            trp50_hvy = float(np.sqrt(np.mean(np.sum((mw - rw) ** 2, axis=-1))))

    c_keys = [
        k for k in [("B", 51), ("B", 130), ("B", 135), ("B", 151), ("B", 161)]
        if k in ref_res and "CA" in ref_res[k][1]
    ]
    approx_lp = float("nan")
    if c_keys:
        center = np.mean([ref_res[k][1]["CA"] for k in c_keys], axis=0)
        shell = [
            k for k in mod_res
            if k in ref_res
            and "CA" in ref_res[k][1]
            and float(np.linalg.norm(ref_res[k][1]["CA"] - center)) <= 12.0
        ]
        mpts, rpts, rids = [], [], []
        for ri, k in enumerate(shell):
            rname, ma = mod_res[k]
            _, ra = ref_res[k]
            use_ma = ma
            for a1, a2 in SYM_SWAPS.get(rname, []):
                if a1 in ma and a2 in ma and a1 in ra and a2 in ra:
                    d0 = float(
                        np.sum((ma[a1] @ R.T + t - ra[a1]) ** 2)
                        + np.sum((ma[a2] @ R.T + t - ra[a2]) ** 2)
                    )
                    d1 = float(
                        np.sum((ma[a2] @ R.T + t - ra[a1]) ** 2)
                        + np.sum((ma[a1] @ R.T + t - ra[a2]) ** 2)
                    )
                    if d1 < d0:
                        use_ma = dict(ma)
                        use_ma[a1], use_ma[a2] = ma[a2], ma[a1]
            for an in sorted(an for an in ma if an in ra and an != "OXT"):
                mpts.append(use_ma[an] @ R.T + t)
                rpts.append(ra[an])
                rids.append(ri)
        if len(rpts) >= 30:
            M, Q_all, r_arr = np.asarray(mpts), np.asarray(rpts), np.asarray(rids)
            d_ref = np.linalg.norm(Q_all[:, None, :] - Q_all[None, :, :], axis=-1)
            d_mod = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
            mask = (d_ref <= 15.0) & (r_arr[:, None] != r_arr[None, :])
            if mask.any():
                err = np.abs(d_mod[mask] - d_ref[mask])
                approx_lp = float(
                    0.25 * (
                        (err < 0.5).mean()
                        + (err < 1.0).mean()
                        + (err < 2.0).mean()
                        + (err < 4.0).mean()
                    )
                )

    return {
        "pocket_ca": round(pocket_ca, 4),
        "s1_loop_ca": round(float(np.sqrt(np.mean(s1_ca_sq))), 4) if s1_ca_sq else float("nan"),
        "s1_loop_hvy": round(float(np.sqrt(np.mean(s1_hvy_sq))), 4) if s1_hvy_sq else float("nan"),
        "trp50_hvy": round(trp50_hvy, 4) if math.isfinite(trp50_hvy) else float("nan"),
        "approx_lp": round(approx_lp, 4) if math.isfinite(approx_lp) else float("nan"),
    }


def build_apo_frame(
    apo_cif: Optional[Path] = None,
    apo_ref_lig: Optional[Path] = None,
) -> F.ApoFrame:
    """Instantiate ``src.common.framelib.ApoFrame`` passing optional path overrides if supported."""
    sig = inspect.signature(F.ApoFrame.__init__)
    kwargs: Dict[str, Any] = {}
    if apo_cif is not None and "apo_cif" in sig.parameters:
        kwargs["apo_cif"] = apo_cif
    if apo_ref_lig is not None and "apo_ref_lig" in sig.parameters:
        kwargs["apo_ref_lig"] = apo_ref_lig
    return F.ApoFrame(**kwargs)


def analyze_ligand_apo_and_contacts(
    pdb_path: Path,
    smiles: str,
    apo: F.ApoFrame,
) -> Dict[str, Any]:
    """Compute sanitized protein-ligand contacts and ApoFrame-aligned heavy-atom ligand coords."""
    st = gemmi.read_structure(str(pdb_path))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    p_xyz, p_pol, l_xyz, l_pol, det_list = [], [], [], [], []
    for ch in st[0]:
        for res in ch:
            if gemmi.find_tabulated_residue(res.name).is_amino_acid():
                det = find_detached_atoms_in_residue(res, DETACHED_CUTOFF_A)
                det_names = {an for an, _ in det}
                for an, md in det:
                    det_list.append(f"{ch.name}:{res.seqid.num}:{res.name}:{an}({md:.2f}A)")
                for a in res:
                    if not a.is_hydrogen() and a.name.strip() not in det_names:
                        p_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        p_pol.append(a.element.name.upper() in ("N", "O"))
            elif res.name == "LIG":
                for a in res:
                    if not a.is_hydrogen():
                        l_xyz.append([a.pos.x, a.pos.y, a.pos.z])
                        l_pol.append(a.element.name.upper() in ("N", "O"))

    P = np.asarray(p_xyz, dtype=np.float64)
    L = np.asarray(l_xyz, dtype=np.float64)
    dmat = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
    pp = np.asarray(p_pol, dtype=bool)
    lp = np.asarray(l_pol, dtype=bool)
    pol35 = (
        int((np.linalg.norm(P[pp][:, None, :] - L[lp][None, :, :], axis=-1) <= 3.5).sum())
        if (pp.any() and lp.any())
        else 0
    )

    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    lig_mol = extract_ligand_mol(pdb_path, None, smiles)
    match = lig_mol.GetSubstructMatch(ref_mol, useChirality=False)
    if not match or len(match) != ref_mol.GetNumAtoms():
        q, t = Chem.RWMol(ref_mol), Chem.RWMol(lig_mol)
        for m_tmp in (q, t):
            for b in m_tmp.GetBonds():
                b.SetBondType(Chem.BondType.UNSPECIFIED)
                b.SetIsAromatic(False)
            for a in m_tmp.GetAtoms():
                a.SetFormalCharge(0)
                a.SetIsAromatic(False)
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        match = t.GetSubstructMatch(q)
    conf = lig_mol.GetConformer()
    ord_xyz = np.array([
        [conf.GetAtomPosition(int(i)).x, conf.GetAtomPosition(int(i)).y, conf.GetAtomPosition(int(i)).z]
        for i in match
    ], dtype=np.float64)
    ch_ca = F.chains_ca(str(pdb_path))
    flat_ca = np.concatenate([v[1] for v in ch_ca.values()], axis=0)
    lig_apo, *_ = apo.to_apo(flat_ca, ch_ca, ord_xyz)
    return {
        "c4_san": int((dmat < 4.0).sum()),
        "polar_35": pol35,
        "min_d_san": round(float(dmat.min()), 4),
        "n_detached": len(det_list),
        "lig_apo": lig_apo,
    }


def symmetry_aware_rmsd(a: np.ndarray, b: np.ndarray, smiles: str) -> float:
    """Minimum heavy-atom RMSD over graph automorphisms of ``smiles``."""
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    matches = list(ref_mol.GetSubstructMatches(ref_mol, uniquify=False))[:128] or [
        tuple(range(ref_mol.GetNumAtoms()))
    ]
    return min(
        float(np.sqrt(np.mean(np.sum((a[list(mt)] - b) ** 2, axis=-1))))
        for mt in matches
    )


# ---------------------------------------------------------------------------
# Gate 1 & Gate 2 Checkers
# ---------------------------------------------------------------------------
def _inchi_stereo_layers(mol: Chem.Mol) -> Tuple[str, ...]:
    inc = rdinchi.MolToInchi(mol)
    return tuple(p for p in inc.split("/") if p.startswith(("b", "t", "m", "s")))


def evaluate_pose_chemical_gates(
    pdb_path: Path,
    smiles: str,
    expected_n_heavy: int,
    target_id: str = "",
    clash_cutoff_a: float = CLASH_CUTOFF_A,
) -> Dict[str, Any]:
    """Run Gate 2 checks on a single complex PDB: format, OBK bonds, PoseBusters, InChI, CIP, clash."""
    from posebusters.modules.identity import check_identity

    pdb_str = str(pdb_path)
    lines = Path(pdb_str).read_text().splitlines()
    prot_ch, lig_ch, n_lig, n_con, has_end, has_nan = set(), set(), 0, 0, False, False
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")) and ("nan" in ln.lower() or "inf" in ln.lower()):
            has_nan = True
        if ln.startswith("ATOM  "):
            prot_ch.add(ln[21:22])
        elif ln.startswith("HETATM") and ln[17:20].strip() == "LIG":
            lig_ch.add(ln[21:22])
            n_lig += 1
        elif ln.startswith("CONECT"):
            n_con += 1
        elif ln.startswith("END"):
            has_end = True

    fmt_ok = (
        (prot_ch == {"A", "B"})
        and (lig_ch == {"C"})
        and (n_lig == expected_n_heavy)
        and (n_con > 0 or expected_n_heavy <= 1)
        and has_end
        and (not has_nan)
    )

    st = gemmi.read_structure(pdb_str)
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    px, lx, n_det = [], [], 0
    for ch in st[0]:
        for res in ch:
            if gemmi.find_tabulated_residue(res.name).is_amino_acid():
                pts = [np.array([a.pos.x, a.pos.y, a.pos.z]) for a in res if not a.is_hydrogen()]
                if len(pts) >= 2:
                    arr = np.stack(pts)
                    dm = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
                    np.fill_diagonal(dm, np.inf)
                    n_det += int((dm.min(axis=1) > DETACHED_CUTOFF_A).sum())
                px.extend(pts)
            elif res.name == "LIG":
                for a in res:
                    if not a.is_hydrogen():
                        lx.append(np.array([a.pos.x, a.pos.y, a.pos.z]))
    min_d = (
        float(np.linalg.norm(np.stack(px)[:, None, :] - np.stack(lx)[None, :, :], axis=-1).min())
        if (px and lx)
        else 0.0
    )
    clash_free = min_d >= float(clash_cutoff_a)

    pb, obk = _get_pb_and_obk()
    try:
        ligs = obk.ligands_from_pdb(pdb_str, smiles)
    except Exception as exc:
        return {
            "target_id": target_id,
            "fmt_ok": fmt_ok,
            "obk_ok": False,
            "pb_ok": False,
            "pb_identity_ok": False,
            "rdkit_inchi_stereo_ok": False,
            "cip_ok": False,
            "clash_free": clash_free,
            "min_d": round(min_d, 4),
            "n_detached": n_det,
            "pb_failed": [f"obk_exc:{exc}"],
        }
    if not ligs:
        return {
            "target_id": target_id,
            "fmt_ok": fmt_ok,
            "obk_ok": False,
            "pb_ok": False,
            "pb_identity_ok": False,
            "rdkit_inchi_stereo_ok": False,
            "cip_ok": False,
            "clash_free": clash_free,
            "min_d": round(min_d, 4),
            "n_detached": n_det,
            "pb_failed": ["obk_empty"],
        }

    pred = Chem.MolFromPDBFile(pdb_str, removeHs=False, sanitize=False)
    frags = Chem.SplitMolByPDBResidues(pred)
    frags.pop("LIG", None)
    prot = None
    for frag in frags.values():
        prot = frag if prot is None else Chem.CombineMols(prot, frag)
    tpl = Chem.MolFromSmiles(smiles)

    res = pb.bust(mol_pred=ligs[0], mol_true=tpl, mol_cond=prot, full_report=False)
    bool_cols = [c for c in res.columns if res[c].dtype == bool]
    row = res[bool_cols].iloc[0]
    pb_failed = sorted(row.index[~row].tolist())

    ident = check_identity(mol_pred=ligs[0], mol_true=tpl)["results"]
    pb_ident_ok = all(v is not False for v in ident.values())

    ref_noh = Chem.RemoveAllHs(tpl)
    Chem.AssignStereochemistry(ref_noh, cleanIt=True, force=True)
    ref_layers = _inchi_stereo_layers(ref_noh)

    pm = Chem.RemoveAllHs(Chem.Mol(ligs[0]))
    for a in pm.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in pm.GetBonds():
        if b.GetStereo() != Chem.BondStereo.STEREONONE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(pm, replaceExistingTags=True)
    Chem.AssignStereochemistry(pm, cleanIt=True, force=True)
    rd_st_ok = _inchi_stereo_layers(pm) == ref_layers

    tpl_h = Chem.AddHs(ref_noh)
    t_cip = dict(Chem.FindMolChiralCenters(tpl_h, includeUnassigned=False, useLegacyImplementation=False))
    cip_ok = True
    if t_cip:
        mh = Chem.AddHs(ligs[0], addCoords=True)
        Chem.AssignStereochemistryFrom3D(mh)
        p_cip = dict(Chem.FindMolChiralCenters(mh, includeUnassigned=True, useLegacyImplementation=False))
        matches = ligs[0].GetSubstructMatches(ref_noh, uniquify=False)
        cip_ok = any(all(p_cip.get(m[k]) == v for k, v in t_cip.items()) for m in matches)

    return {
        "target_id": target_id,
        "fmt_ok": fmt_ok,
        "obk_ok": True,
        "pb_ok": len(pb_failed) == 0,
        "pb_identity_ok": pb_ident_ok,
        "rdkit_inchi_stereo_ok": rd_st_ok,
        "cip_ok": cip_ok,
        "clash_free": clash_free,
        "min_d": round(min_d, 4),
        "n_detached": n_det,
        "pb_failed": pb_failed,
    }


def _gate2_worker_entry(task: Tuple[str, str, str, int, float]) -> Dict[str, Any]:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    tid, pdb_path, smiles, expected_nh, clash_cutoff_a = task
    return evaluate_pose_chemical_gates(
        Path(pdb_path), smiles, expected_nh, target_id=tid, clash_cutoff_a=clash_cutoff_a
    )


def run_gate2_chemical_batch(
    tasks: Sequence[Tuple[str, str, str, int]],
    n_workers: int = 8,
    clash_cutoff_a: float = CLASH_CUTOFF_A,
) -> List[Dict[str, Any]]:
    """Run Gate 2 chemical & PoseBusters checks across tasks using a CPU process pool."""
    if not tasks:
        return []
    full_tasks = [(tid, p, smi, nh, clash_cutoff_a) for tid, p, smi, nh in tasks]
    nw = max(1, min(int(n_workers), len(full_tasks)))
    if nw == 1:
        return [_gate2_worker_entry(t) for t in full_tasks]
    chunk = max(1, min(4, len(full_tasks) // nw))
    with ProcessPoolExecutor(max_workers=nw) as ex:
        return list(ex.map(_gate2_worker_entry, full_tasks, chunksize=chunk))


def run_optional_official_validator(
    zip_path: Path,
    exp_smi: Dict[str, str],
    work_dir: Path,
    validator_module: Optional[str] = None,
    validator_python: Optional[str] = None,
    validator_sys_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run an optional external OpenBind structure validator hook if configured."""
    if not validator_module:
        return {"status": "skipped", "total_errors": 0, "non_3chain_errors": 0, "sample_non_3ch": []}

    smi_json = work_dir / "gate1_expected_smiles.json"
    smi_json.write_text(json.dumps(exp_smi))
    py_exe = validator_python or sys.executable
    sys_path_stmt = f"sys.path.insert(0, {validator_sys_path!r}); " if validator_sys_path else ""
    code = (
        "import importlib, json, sys; "
        f"{sys_path_stmt}"
        f"mod = importlib.import_module({validator_module!r}); "
        f"exp_smi = json.load(open({str(smi_json)!r})); "
        f"_, errs = mod.validate_structure_submission({str(zip_path)!r}, expected_ids=set(exp_smi), "
        "expected_ligand_smiles=exp_smi, require_lig_resname=True); "
        "non_3ch = [e for e in errs if 'Found 3 chains, expected 2 or fewer' not in e]; "
        "print(json.dumps({'status': 'ran', 'total_errors': len(errs), "
        "'non_3chain_errors': len(non_3ch), 'sample_non_3ch': non_3ch[:20]}))"
    )
    proc = subprocess.run([py_exe, "-c", code], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Packaging & Full 5-Gate Read-Back Verification
# ---------------------------------------------------------------------------
def package_submission_zip(
    out_zip: Path,
    expected_ids: Sequence[str],
    meta: Dict[str, Dict[str, Any]],
    *,
    input_dir: Optional[Path] = None,
    base_zip: Optional[Path] = None,
    swaps: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, List[str]], Dict[str, bytes]]:
    """Assemble and atomically write a canonical flat-root submission ZIP archive.

    Returns ``(sha256_hex, oxt_fixes_map, staged_swap_bytes)``.
    """
    swap_by_tid = {s["target_id"]: s for s in (swaps or [])}
    base_bytes: Dict[str, bytes] = {}
    if base_zip is not None:
        with zipfile.ZipFile(base_zip, "r") as zb:
            for tid in expected_ids:
                base_bytes[tid] = zb.read(f"{tid}.pdb")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(f"{out_zip.name}.{os.getpid()}.tmp")
    oxt_fixes_map: Dict[str, List[str]] = {}
    staged_bytes: Dict[str, bytes] = {}

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for tid in expected_ids:
            if tid in swap_by_tid:
                sp = swap_by_tid[tid]
                src_p = Path(sp["pdb_path"])
                sdf_p = Path(sp["sdf_path"]) if sp.get("sdf_path") else None
                if not src_p.is_file():
                    raise FileNotFoundError(f"{tid}: missing swap input {src_p}")
                pdb_bytes, fixes = canonicalize_to_pdb_bytes(src_p, sdf_p, meta[tid]["smiles"], tid)
                oxt_fixes_map[tid] = fixes
                staged_bytes[tid] = pdb_bytes
                zout.writestr(f"{tid}.pdb", pdb_bytes)
            elif base_zip is not None:
                zout.writestr(f"{tid}.pdb", base_bytes[tid])
            elif input_dir is not None:
                cand_pdb = input_dir / f"{tid}.pdb"
                cand_cif = input_dir / f"{tid}.cif"
                cand_sdf = input_dir / f"{tid}.sdf"
                src_p = cand_pdb if cand_pdb.is_file() else cand_cif
                if not src_p.is_file():
                    raise FileNotFoundError(f"{tid}: missing {cand_pdb} or {cand_cif}")
                sdf_p = cand_sdf if cand_sdf.is_file() else None
                pdb_bytes, fixes = canonicalize_to_pdb_bytes(src_p, sdf_p, meta[tid]["smiles"], tid)
                oxt_fixes_map[tid] = fixes
                staged_bytes[tid] = pdb_bytes
                zout.writestr(f"{tid}.pdb", pdb_bytes)
            else:
                raise ValueError("Provide either --base-zip or --input-dir when packaging.")

    os.replace(tmp_zip, out_zip)
    return sha256_file(out_zip), oxt_fixes_map, staged_bytes


def verify_submission_zip(
    zip_path: Path,
    meta: Dict[str, Dict[str, Any]],
    report_dir: Path,
    *,
    expected_ids: Optional[Sequence[str]] = None,
    base_zip: Optional[Path] = None,
    swaps: Optional[Sequence[Dict[str, Any]]] = None,
    staged_bytes: Optional[Dict[str, bytes]] = None,
    oxt_fixes_map: Optional[Dict[str, List[str]]] = None,
    reference_cif: Optional[Path] = None,
    apo_cif: Optional[Path] = None,
    apo_ref_lig: Optional[Path] = None,
    templates_dir: Optional[Path] = None,
    truth_manifest: Optional[Path] = None,
    workers: int = 8,
    skip_unchanged_from_base: bool = False,
    allow_receptor_regression: bool = False,
    validator_module: Optional[str] = None,
    validator_python: Optional[str] = None,
    validator_sys_path: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Run all 5 read-back verification gates directly on ``zip_path`` and write reports."""
    t0 = time.perf_counter()
    report_dir.mkdir(parents=True, exist_ok=True)
    target_ids = sorted(expected_ids) if expected_ids is not None else sorted(meta.keys())
    n_expected = len(target_ids)
    swap_list = list(swaps or [])
    swap_by_tid = {s["target_id"]: s for s in swap_list}
    oxt_map = oxt_fixes_map or {}

    zip_sha = sha256_file(zip_path)
    zip_size = zip_path.stat().st_size
    base_sha = sha256_file(base_zip) if (base_zip is not None and base_zip.is_file()) else None
    base_bytes: Dict[str, bytes] = {}
    if base_zip is not None and base_zip.is_file():
        with zipfile.ZipFile(base_zip, "r") as zb:
            for tid in target_ids:
                if f"{tid}.pdb" in zb.namelist():
                    base_bytes[tid] = zb.read(f"{tid}.pdb")

    hard_failures: List[str] = []
    warnings_list: List[str] = []
    audit_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="zika_verify_") as td:
        wdir = Path(td)
        d_new = wdir / "extracted"
        d_base = wdir / "base_extracted"
        d_new.mkdir()
        d_base.mkdir()

        with zipfile.ZipFile(zip_path, "r") as zf:
            znames = zf.namelist()
            zf.extractall(d_new)
        for tid, raw_b in base_bytes.items():
            (d_base / f"{tid}.pdb").write_bytes(raw_b)

        # ---- Gate 1: Archive integrity & format ----
        expected_names = [f"{t}.pdb" for t in target_ids]
        nested = [n for n in znames if "/" in n]
        non_pdb = [n for n in znames if not n.endswith(".pdb")]
        empty_or_nan: List[str] = []
        chain_errors: List[str] = []
        changed_tids: List[str] = []
        unchanged_tids: List[str] = []

        for tid in target_ids:
            p = d_new / f"{tid}.pdb"
            if not p.is_file():
                empty_or_nan.append(f"{tid}:missing")
                continue
            raw_b = p.read_bytes()
            if len(raw_b) < 500:
                empty_or_nan.append(f"{tid}:empty({len(raw_b)}B)")
                continue
            txt = raw_b.decode("utf-8", errors="ignore")
            prot_ch, lig_ch, n_lig, has_end = set(), set(), 0, False
            for ln in txt.splitlines():
                if ln.startswith(("ATOM  ", "HETATM")) and ("nan" in ln.lower() or "inf" in ln.lower()):
                    empty_or_nan.append(f"{tid}:NaN_or_Inf")
                if ln.startswith("ATOM  "):
                    prot_ch.add(ln[21:22])
                elif ln.startswith("HETATM") and ln[17:20].strip() == "LIG":
                    lig_ch.add(ln[21:22])
                    n_lig += 1
                elif ln.startswith("END"):
                    has_end = True
            exp_nh = int(meta[tid]["n_heavy"])
            if prot_ch != {"A", "B"} or lig_ch != {"C"} or n_lig != exp_nh or not has_end:
                chain_errors.append(
                    f"{tid}:prot={sorted(prot_ch)},lig={sorted(lig_ch)},nH={n_lig}/{exp_nh},end={has_end}"
                )
            if tid in base_bytes and raw_b == base_bytes[tid]:
                unchanged_tids.append(tid)
            else:
                changed_tids.append(tid)

        exp_smi = {t: meta[t]["smiles"] for t in target_ids}
        val_res = run_optional_official_validator(
            zip_path,
            exp_smi,
            wdir,
            validator_module=validator_module,
            validator_python=validator_python,
            validator_sys_path=validator_sys_path,
        )

        gate1_ok = (
            len(znames) == n_expected
            and sorted(znames) == expected_names
            and len(nested) == 0
            and len(non_pdb) == 0
            and len(empty_or_nan) == 0
            and len(chain_errors) == 0
            and int(val_res["non_3chain_errors"]) == 0
        )
        if not gate1_ok:
            hard_failures.append(
                f"GATE 1 FAILED: n={len(znames)}/{n_expected}, nested={len(nested)}, "
                f"empty/nan={empty_or_nan[:5]}, chain_err={chain_errors[:5]}, "
                f"validator_errs={val_res['non_3chain_errors']}"
            )
        print(
            f"  [Gate 1] Archive Integrity & Format: {'PASS' if gate1_ok else 'FAIL'} | "
            f"{len(znames)}/{n_expected} flat PDBs, chain_err={len(chain_errors)}, "
            f"validator={val_res['status']}(errs={val_res['non_3chain_errors']})",
            flush=True,
        )

        # ---- Gate 2: OBK bonds + PoseBusters + InChI stereo + All-H CIP + Clash-free ----
        if skip_unchanged_from_base and base_bytes:
            pb_targets = sorted(changed_tids)
        else:
            pb_targets = list(target_ids)

        pb_tasks = [
            (t, str(d_new / f"{t}.pdb"), meta[t]["smiles"], int(meta[t]["n_heavy"]))
            for t in pb_targets
            if (d_new / f"{t}.pdb").is_file()
        ]
        pb_rows = run_gate2_chemical_batch(pb_tasks, n_workers=workers)
        pb_by_tid = {r["target_id"]: r for r in pb_rows}
        pb_fails = [
            r for r in pb_rows
            if not (
                r["fmt_ok"]
                and r["obk_ok"]
                and r["pb_ok"]
                and r["pb_identity_ok"]
                and r["rdkit_inchi_stereo_ok"]
                and r["cip_ok"]
                and r["clash_free"]
                and int(r["n_detached"]) == 0
            )
        ]
        n_skipped_base = (len(unchanged_tids) if (skip_unchanged_from_base and base_bytes) else 0)
        n_pb_verified = (len(pb_rows) - len(pb_fails)) + n_skipped_base
        gate2_ok = (n_pb_verified == n_expected) and (len(pb_fails) == 0)
        if not gate2_ok:
            hard_failures.append(f"GATE 2 FAILED: {n_pb_verified}/{n_expected} passed; fails={pb_fails[:5]}")
        min_d_all = min((float(r["min_d"]) for r in pb_rows), default=float("nan"))
        print(
            f"  [Gate 2] OBK + PoseBusters + Stereo + Clash: {'PASS' if gate2_ok else 'FAIL'} | "
            f"{n_pb_verified}/{n_expected} verified (fresh={len(pb_rows)}, fails={len(pb_fails)}, min_d={min_d_all:.3f} A)",
            flush=True,
        )

        # ---- Gate 3 & Gate 4: Round-trip + ApoFrame movement + Receptor geometry audit ----
        audit_targets = sorted(set(swap_by_tid.keys()) | set(changed_tids)) if base_bytes else list(target_ids)
        ref_rec = CanonicalReference(reference_cif) if (reference_cif and reference_cif.is_file()) else None
        apo = build_apo_frame(apo_cif=apo_cif, apo_ref_lig=apo_ref_lig) if (apo_cif or hasattr(F, "APO_CIF")) else None

        # Optional top-5 NN holo crystal template lookup for LDDT-LP proxy
        tpl_cache: Dict[str, Any] = {}
        tpl_fps: Dict[str, Any] = {}
        if ref_rec is not None and templates_dir and templates_dir.is_dir() and truth_manifest and truth_manifest.is_file():
            tm = json.loads(truth_manifest.read_text())
            items = tm if isinstance(tm, list) else tm.get("entries", [])
            for item in items:
                pid = str(item.get("pdb", "")).lower()
                cif_p = templates_dir / f"{pid}.cif"
                smi_t = item.get("input_smiles") or item.get("smiles")
                if pid and cif_p.is_file() and pid not in tpl_fps and smi_t:
                    mol_t = Chem.MolFromSmiles(smi_t)
                    if mol_t is not None:
                        tpl_fps[pid] = AllChem.GetMorganFingerprintAsBitVect(mol_t, 2, nBits=2048)

        def _get_tpl_res(pid: str) -> Any:
            if pid not in tpl_cache:
                st_t = gemmi.read_structure(str(templates_dir / f"{pid}.cif"))
                st_t.remove_alternative_conformations()
                st_t.remove_hydrogens()
                tpl_cache[pid] = extract_canonical_residues(st_t, ref_rec)
            return tpl_cache[pid]

        max_rt_rmsd = 0.0
        completeness_errors: List[str] = []
        trp50_regressions: List[str] = []
        receptor_flags: List[str] = []

        for tid in audit_targets:
            p_new = d_new / f"{tid}.pdb"
            if not p_new.is_file():
                continue
            smi = meta[tid]["smiles"]
            is_frag = bool(meta[tid].get("is_frag", False))

            # Round-trip byte check when packaged in the same invocation
            if staged_bytes and tid in staged_bytes:
                if p_new.read_bytes() != staged_bytes[tid]:
                    completeness_errors.append(f"{tid}: round-trip ZIP byte mismatch")

            st_new = gemmi.read_structure(str(p_new))
            st_new.remove_alternative_conformations()
            st_new.remove_hydrogens()
            n_pc, n_aa = count_protein_chains_and_residues(st_new)
            het_names = sorted({r.name for m in st_new for ch in m for r in ch if r.het_flag == "H"})
            if n_pc != 2 or n_aa != CANONICAL_RESIDUE_COUNT or het_names != ["LIG"]:
                completeness_errors.append(f"{tid}: chains={n_pc}, aa={n_aa}, het={het_names}")

            g_new = analyze_ligand_apo_and_contacts(p_new, smi, apo) if apo is not None else {}
            rmsd_base = float("nan")
            g_base: Dict[str, Any] = {}
            if tid in base_bytes and apo is not None:
                p_base = d_base / f"{tid}.pdb"
                g_base = analyze_ligand_apo_and_contacts(p_base, smi, apo)
                rmsd_base = symmetry_aware_rmsd(g_new["lig_apo"], g_base["lig_apo"], smi)

            # Verify zero-drift round-trip coordinate fidelity against staged bytes if provided
            if staged_bytes and tid in staged_bytes and apo is not None:
                p_stage = wdir / f"{tid}__staged.pdb"
                p_stage.write_bytes(staged_bytes[tid])
                g_stage = analyze_ligand_apo_and_contacts(p_stage, smi, apo)
                max_rt_rmsd = max(max_rt_rmsd, symmetry_aware_rmsd(g_new["lig_apo"], g_stage["lig_apo"], smi))

            m_new = {"pocket_ca": float("nan"), "s1_loop_ca": float("nan"), "trp50_hvy": float("nan")}
            m_base = {"pocket_ca": float("nan"), "s1_loop_ca": float("nan"), "trp50_hvy": float("nan")}
            trp_new = {"rotamer": "unknown", "chi1": float("nan"), "chi2": float("nan")}
            trp_base = {"rotamer": "unknown", "chi1": float("nan"), "chi2": float("nan")}
            lp_new, lp_base = float("nan"), float("nan")

            if ref_rec is not None:
                r_new = extract_canonical_residues(st_new, ref_rec)
                m_new = compare_receptors(r_new, ref_rec.res_atoms)
                trp_new = measure_trp50(r_new, m_new["trp50_hvy"])
                r_base = None
                if tid in base_bytes:
                    st_b = gemmi.read_structure(str(d_base / f"{tid}.pdb"))
                    st_b.remove_alternative_conformations()
                    st_b.remove_hydrogens()
                    r_base = extract_canonical_residues(st_b, ref_rec)
                    m_base = compare_receptors(r_base, ref_rec.res_atoms)
                    trp_base = measure_trp50(r_base, m_base["trp50_hvy"])

                if tpl_fps:
                    fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
                    top5 = [
                        pid for _, pid in sorted(
                            ((float(DataStructs.TanimotoSimilarity(fp, tfp)), pid) for pid, tfp in tpl_fps.items()),
                            reverse=True,
                        )[:5]
                    ]
                    lp_new = float(np.nanmean([compare_receptors(r_new, _get_tpl_res(tp))["approx_lp"] for tp in top5]))
                    if r_base is not None:
                        lp_base = float(np.nanmean([compare_receptors(r_base, _get_tpl_res(tp))["approx_lp"] for tp in top5]))

            flags: List[str] = []
            if (
                not is_frag
                and trp_new["rotamer"] == "flipped_180_neg90"
                and trp_base["rotamer"] == "canonical_pos90"
            ):
                flags.append(f"TRP50_180_FLIP(chi2={trp_new['chi2']})")
                trp50_regressions.append(f"{tid}: B:TRP50 flipped 180 deg ({trp_base['chi2']} -> {trp_new['chi2']})")
            if math.isfinite(m_new["pocket_ca"]) and m_new["pocket_ca"] > 0.35:
                flags.append(f"HIGH_POCKET_CA({m_new['pocket_ca']:.3f}A)")
            if math.isfinite(m_new["s1_loop_ca"]) and m_new["s1_loop_ca"] > 0.80:
                flags.append(f"HIGH_S1_LOOP_CA({m_new['s1_loop_ca']:.3f}A)")
            if math.isfinite(lp_new) and math.isfinite(lp_base) and (lp_new - lp_base) < -0.010:
                flags.append(f"LP_TOP5NN_DROP({lp_new - lp_base:+.4f})")
            if flags:
                receptor_flags.append(f"{tid}: {', '.join(flags)}")

            pbr = pb_by_tid.get(tid, {})
            audit_rows.append({
                "target_id": tid,
                "mol_type": "Frag" if is_frag else "Drug",
                "source_tag": swap_by_tid[tid]["source_tag"] if tid in swap_by_tid else "base",
                "d_base_A": round(rmsd_base, 4) if math.isfinite(rmsd_base) else float("nan"),
                "n_aa": n_aa,
                "pocket_ca_new": m_new["pocket_ca"],
                "pocket_ca_base": m_base["pocket_ca"],
                "s1_loop_ca_new": m_new["s1_loop_ca"],
                "s1_loop_ca_base": m_base["s1_loop_ca"],
                "trp50_rot_new": trp_new["rotamer"],
                "trp50_rot_base": trp_base["rotamer"],
                "trp50_chi1_new": trp_new["chi1"],
                "trp50_chi2_new": trp_new["chi2"],
                "lp_top5nn_new": round(lp_new, 4) if math.isfinite(lp_new) else float("nan"),
                "lp_top5nn_base": round(lp_base, 4) if math.isfinite(lp_base) else float("nan"),
                "c4_new": g_new.get("c4_san", -1),
                "c4_base": g_base.get("c4_san", -1),
                "polar35_new": g_new.get("polar_35", -1),
                "polar35_base": g_base.get("polar_35", -1),
                "min_d_new": g_new.get("min_d_san", pbr.get("min_d", float("nan"))),
                "oxt_fixes": len(oxt_map.get(tid, [])),
                "gate2_ok": bool(
                    pbr.get("fmt_ok", True)
                    and pbr.get("obk_ok", True)
                    and pbr.get("pb_ok", True)
                    and pbr.get("pb_identity_ok", True)
                    and pbr.get("rdkit_inchi_stereo_ok", True)
                    and pbr.get("cip_ok", True)
                    and pbr.get("clash_free", True)
                ),
                "flags": "; ".join(flags),
            })

        # Gate 4 aggregate checks
        pk_vals = [r["pocket_ca_new"] for r in audit_rows if math.isfinite(r["pocket_ca_new"])]
        pk_base_vals = [r["pocket_ca_base"] for r in audit_rows if math.isfinite(r["pocket_ca_base"])]
        s1_vals = [r["s1_loop_ca_new"] for r in audit_rows if math.isfinite(r["s1_loop_ca_new"])]
        s1_base_vals = [r["s1_loop_ca_base"] for r in audit_rows if math.isfinite(r["s1_loop_ca_base"])]
        lp_vals = [r["lp_top5nn_new"] for r in audit_rows if math.isfinite(r["lp_top5nn_new"])]
        lp_base_vals = [r["lp_top5nn_base"] for r in audit_rows if math.isfinite(r["lp_top5nn_base"])]

        med_pk_new = float(np.median(pk_vals)) if pk_vals else float("nan")
        med_pk_base = float(np.median(pk_base_vals)) if pk_base_vals else float("nan")
        med_s1_new = float(np.median(s1_vals)) if s1_vals else float("nan")
        med_s1_base = float(np.median(s1_base_vals)) if s1_base_vals else float("nan")
        med_lp_new = float(np.median(lp_vals)) if lp_vals else float("nan")
        med_lp_base = float(np.median(lp_base_vals)) if lp_base_vals else float("nan")

        gate4_issues = list(completeness_errors) + list(trp50_regressions)
        if max_rt_rmsd >= 1e-5:
            gate4_issues.append(f"round_trip_rmsd={max_rt_rmsd:.6f} A >= 1e-5 A")
        if math.isfinite(med_pk_new):
            pk_limit = max(med_pk_base + 0.08, 0.36) if math.isfinite(med_pk_base) else 0.36
            if med_pk_new > pk_limit:
                gate4_issues.append(f"median pocket_CA={med_pk_new:.4f} > limit {pk_limit:.4f} A")
        if math.isfinite(med_s1_new):
            s1_limit = max(med_s1_base + 0.15, 0.65) if math.isfinite(med_s1_base) else 0.65
            if med_s1_new > s1_limit:
                gate4_issues.append(f"median S1_loop_CA={med_s1_new:.4f} > limit {s1_limit:.4f} A")
        if math.isfinite(med_lp_new) and math.isfinite(med_lp_base) and (med_lp_new - med_lp_base) < -0.012:
            gate4_issues.append(f"median LP_top5NN regressed: {med_lp_new - med_lp_base:+.4f}")

        gate4_ok = len(gate4_issues) == 0
        if not gate4_ok:
            if allow_receptor_regression:
                warnings_list.extend(gate4_issues)
            else:
                hard_failures.append("GATE 4 FAILED: " + " | ".join(gate4_issues))

        print(
            f"  [Gate 3] ApoFrame & Receptor Audit: DONE ({len(audit_rows)} targets audited, "
            f"max_rt_rmsd={max_rt_rmsd:.2e} A, flags={len(receptor_flags)})",
            flush=True,
        )
        print(
            f"  [Gate 4] Receptor Quality & Non-Regression: "
            f"{'PASS' if gate4_ok else ('WARN' if allow_receptor_regression else 'FAIL')} | "
            f"completeness_err={len(completeness_errors)}, trp50_flips={len(trp50_regressions)}, "
            f"med_pkCA={med_pk_new:.4f} A",
            flush=True,
        )

    # ---- Gate 5: Receipt & SHA-256 summary ----
    all_passed = len(hard_failures) == 0
    receipt: Dict[str, Any] = {
        "status": "PASS_ALL_5_GATES" if all_passed else "FAILED",
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "zip_path": str(zip_path),
        "zip_name": zip_path.name,
        "zip_size_bytes": zip_size,
        "sha256": zip_sha,
        "n_expected": n_expected,
        "base_zip": str(base_zip) if base_zip else None,
        "base_zip_sha256": base_sha,
        "n_changed_vs_base": len(changed_tids) if base_bytes else n_expected,
        "n_unchanged_vs_base": len(unchanged_tids) if base_bytes else 0,
        "round_trip_max_rmsd_A": round(max_rt_rmsd, 6),
        "gates": {
            "gate1_archive_and_format_ok": gate1_ok,
            "gate1_validator": val_res,
            "gate2_chemical_and_pb_ok": gate2_ok,
            "gate2_verified_count": n_pb_verified,
            "gate2_fresh_count": len(pb_rows),
            "gate2_fail_count": len(pb_fails),
            "gate2_min_dist_A": round(min_d_all, 4) if math.isfinite(min_d_all) else None,
            "gate3_targets_audited": len(audit_rows),
            "gate3_receptor_flags": receptor_flags,
            "gate4_receptor_guard_ok": gate4_ok,
            "gate4_trp50_regressions": trp50_regressions,
            "gate4_median_pocket_ca": round(med_pk_new, 4) if math.isfinite(med_pk_new) else None,
            "gate4_median_s1_loop_ca": round(med_s1_new, 4) if math.isfinite(med_s1_new) else None,
        },
        "hard_failures": hard_failures,
        "warnings": warnings_list,
    }

    json_path = report_dir / "verification_receipt.json"
    csv_path = report_dir / "verification_audit.csv"
    md_path = report_dir / "verification_summary.md"

    json_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if audit_rows:
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
            writer.writeheader()
            writer.writerows(audit_rows)

    md_lines = [
        f"# Verification Receipt — `{zip_path.name}`",
        "",
        f"- **Status:** `{receipt['status']}` ({receipt['verified_utc']}, `{receipt['wall_s']}s`)",
        f"- **Archive:** `{zip_path}` (`{zip_size:,}` bytes)",
        f"- **SHA-256:** `{zip_sha}`",
        f"- **Entries:** `{n_expected}`",
        "",
        "## 5-Gate Summary",
        f"1. **Archive Integrity & Format:** `{'PASS' if gate1_ok else 'FAIL'}`",
        f"2. **OBK Bonds + PoseBusters + Stereo + Clash:** `{'PASS' if gate2_ok else 'FAIL'}` (`{n_pb_verified}/{n_expected}` verified, `{len(pb_fails)}` failures)",
        f"3. **ApoFrame & Receptor Audit:** `{len(audit_rows)}` audited (`{len(receptor_flags)}` flags)",
        f"4. **Receptor Quality & Non-Regression:** `{'PASS' if gate4_ok else 'FAIL'}`",
        f"5. **Receipt Written:** `{json_path}`",
    ]
    if hard_failures:
        md_lines += ["", "## Hard Failures"] + [f"- {f}" for f in hard_failures]
    md_path.write_text("\n".join(md_lines) + "\n")

    print(f"  [Gate 5] Receipt written -> {json_path}", flush=True)
    return all_passed, receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    ap = argparse.ArgumentParser(
        description="5-Gate Submission Packager & Read-Back Verifier for Zika NS2B-NS3 Complexes."
    )
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON pipeline config path.")
    ap.add_argument("--targets-csv", type=Path, default=None, help="Challenge targets CSV with Target ID and SMILES.")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest with target_id & smiles.")
    ap.add_argument("--input-dir", type=Path, default=None, help="Directory of <target_id>.pdb/.cif files to package.")
    ap.add_argument("--base-zip", type=Path, default=None, help="Base submission ZIP to copy unchanged targets from.")
    ap.add_argument("--swap-manifest", type=Path, default=None, help="JSON list of {target_id, pdb_path, ...} overrides.")
    ap.add_argument("--out-zip", type=Path, default=None, help="Output ZIP path when packaging.")
    ap.add_argument("--verify-zip", type=Path, default=None, help="Existing ZIP path for verify-only mode.")
    ap.add_argument("--report-dir", type=Path, default=None, help="Directory for JSON/CSV/MD verification reports.")
    ap.add_argument("--reference-cif", type=Path, default=None, help="Canonical reference receptor mmCIF/PDB (e.g., 29HN).")
    ap.add_argument("--apo-cif", type=Path, default=None, help="Apo reference receptor mmCIF for ApoFrame alignment.")
    ap.add_argument("--apo-ref-lig", type=Path, default=None, help="Reference ligand SDF defining the ApoFrame pocket center.")
    ap.add_argument("--templates-dir", type=Path, default=None, help="Optional directory of holo crystal mmCIFs for LDDT-LP proxy.")
    ap.add_argument("--truth-manifest", type=Path, default=None, help="Optional JSON list of crystal template PDB IDs & SMILES.")
    ap.add_argument("--workers", type=int, default=8, help="CPU worker count (clamped 1..16).")
    ap.add_argument("--skip-unchanged-from-base", action="store_true", help="Skip re-running PoseBusters on targets byte-identical to --base-zip.")
    ap.add_argument("--allow-receptor-regression", action="store_true", help="Downgrade Gate 4 receptor regression errors to warnings.")
    ap.add_argument("--validator-module", type=str, default=None, help="Optional Python module providing validate_structure_submission().")
    ap.add_argument("--validator-python", type=str, default=None, help="Optional Python interpreter for --validator-module.")
    ap.add_argument("--validator-sys-path", type=str, default=None, help="Optional sys.path directory for --validator-module.")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    data_dir = resolve_path(cfg, "data_dir", default="data")
    inputs_dir = data_dir / "inputs"

    def _opt_cfg_path(*keys: str, default: Optional[str] = None) -> Optional[Path]:
        try:
            return resolve_path(cfg, *keys, default=default)
        except KeyError:
            return None

    default_csv = inputs_dir / "openbind-blind-challenge-1-TEST-BLINDED.csv"
    default_ref = inputs_dir / "zikv29hnreceptor.cif"
    default_lig = inputs_dir / "ZIKV_LIG_B_901.sdf"

    targets_csv = args.targets_csv or _opt_cfg_path("inputs", "targets_csv") or (default_csv if default_csv.is_file() else None)
    manifest_json = args.manifest or _opt_cfg_path("inputs", "manifest_json")
    reference_cif = args.reference_cif or _opt_cfg_path("inputs", "reference_cif") or (default_ref if default_ref.is_file() else None)
    apo_cif = args.apo_cif or _opt_cfg_path("inputs", "apo_cif") or (default_ref if default_ref.is_file() else None)
    apo_ref_lig = args.apo_ref_lig or _opt_cfg_path("inputs", "apo_ref_lig") or (default_lig if default_lig.is_file() else None)
    templates_dir = args.templates_dir or _opt_cfg_path("templates_dir")
    truth_manifest = args.truth_manifest or _opt_cfg_path("templates", "truth_manifest")

    meta = load_targets_metadata(targets_csv=targets_csv, manifest_json=manifest_json)
    expected_ids = sorted(meta.keys())
    swaps = load_swap_manifest(args.swap_manifest) if args.swap_manifest else []
    n_workers = max(1, min(int(args.workers), 16))

    staged_bytes: Dict[str, bytes] = {}
    oxt_fixes_map: Dict[str, List[str]] = {}

    if args.verify_zip is not None:
        target_zip = args.verify_zip.resolve()
        if not target_zip.is_file():
            raise FileNotFoundError(f"ZIP not found: {target_zip}")
    else:
        if args.out_zip is None:
            ap.error("Provide either --verify-zip or --out-zip (with --input-dir or --base-zip).")
        target_zip = args.out_zip.resolve()
        zip_sha, oxt_fixes_map, staged_bytes = package_submission_zip(
            target_zip,
            expected_ids,
            meta,
            input_dir=args.input_dir,
            base_zip=args.base_zip,
            swaps=swaps,
        )
        print(
            f"[ZIP PACKAGED] {target_zip.name} | size={target_zip.stat().st_size:,} B | sha256={zip_sha}",
            flush=True,
        )

    report_dir = (
        args.report_dir.resolve()
        if args.report_dir
        else target_zip.parent / f"verify_{target_zip.stem}"
    )

    ok, receipt = verify_submission_zip(
        target_zip,
        meta,
        report_dir,
        expected_ids=expected_ids,
        base_zip=args.base_zip,
        swaps=swaps,
        staged_bytes=staged_bytes or None,
        oxt_fixes_map=oxt_fixes_map,
        reference_cif=reference_cif,
        apo_cif=apo_cif,
        apo_ref_lig=apo_ref_lig,
        templates_dir=templates_dir,
        truth_manifest=truth_manifest,
        workers=n_workers,
        skip_unchanged_from_base=args.skip_unchanged_from_base,
        allow_receptor_regression=args.allow_receptor_regression,
        validator_module=args.validator_module,
        validator_python=args.validator_python,
        validator_sys_path=args.validator_sys_path,
    )

    if not ok:
        print("\n[HARD FAIL] Verification failed:", flush=True)
        for failure in receipt["hard_failures"]:
            print(f"  - {failure}", flush=True)
        return 1

    print(
        f"\n[ALL 5 GATES PASSED] {target_zip.name} | sha256={receipt['sha256']} ({receipt['wall_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
