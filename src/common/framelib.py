#!/usr/bin/env python3
"""Coordinate-frame reconciliation between co-folded poses and the apo 29HN reference frame.

Every co-folded structure carries its own receptor coordinate frame. To compute
meaningful cross-model ligand RMSDs and ensemble medoids, each co-folded complex
is aligned to the canonical apo Zika NS2B-NS3 reference (`zikv29hnreceptor.cif`):

1. Per-chain sequence alignment (`gemmi.align_string_sequences`) resolves chain
   pairing strictly by sequence identity (never assuming fixed chain IDs).
2. Kabsch superposition over matched pocket C-alpha atoms (within `POCKET_R` of
   the apo reference ligand centroid) maps ligand coordinates into the shared
   apo frame without modifying any receptor or pose file on disk.
"""
from __future__ import annotations

import os
from pathlib import Path

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import gemmi  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

from .config import REPO_ROOT  # noqa: E402

RDLogger.DisableLog("rdApp.*")

INPUTS_DIR = REPO_ROOT / "data" / "inputs"
APO_CIF = INPUTS_DIR / "zikv29hnreceptor.cif"
APO_REF_LIG = INPUTS_DIR / "ZIKV_LIG_B_901.sdf"
POCKET_R = 12.0
CONTACT_R = 4.5
LIG_COMP = "l01"


# ---------------------------------------------------------------- structures


def chains_ca(path: str | Path) -> dict[str, tuple[str, np.ndarray]]:
    """Return ``{chain_name: (one_letter_sequence, ca_xyz)}`` in residue order."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    out: dict[str, tuple[str, np.ndarray]] = {}
    for ch in st[0]:
        seq, xyz = [], []
        for r in ch:
            a = r.find_atom("CA", "*")
            if a is None:
                continue
            seq.append(gemmi.find_tabulated_residue(r.name).one_letter_code.upper())
            xyz.append([a.pos.x, a.pos.y, a.pos.z])
        if seq:
            out[ch.name] = ("".join(seq), np.asarray(xyz, float))
    return out


def cif_ca_and_ligand(
    cif: str | Path,
    lig_comp: str = LIG_COMP,
) -> tuple[dict[str, tuple[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Return ``(per_chain_ca_dict, flat_ca_array_in_file_order, ligand_heavy_xyz)``."""
    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_hydrogens()
    per_chain: dict[str, tuple[str, np.ndarray]] = {}
    flat, lig = [], []
    for ch in st[0]:
        seq, xyz = [], []
        for res in ch:
            if res.name == lig_comp:
                for atom in res:
                    lig.append([atom.pos.x, atom.pos.y, atom.pos.z])
                continue
            a = res.find_atom("CA", "*")
            if a is not None:
                flat.append([a.pos.x, a.pos.y, a.pos.z])
                seq.append(gemmi.find_tabulated_residue(res.name).one_letter_code.upper())
                xyz.append([a.pos.x, a.pos.y, a.pos.z])
        if seq:
            per_chain[ch.name] = ("".join(seq), np.asarray(xyz, float))
    return per_chain, np.asarray(flat, float), np.asarray(lig, float)


def receptor_heavy_with_labels(
    path: str | Path,
    lig_comp: str = LIG_COMP,
) -> tuple[np.ndarray, list[str]]:
    """Return heavy-atom coordinates and ``chain/resnum`` residue labels for a receptor."""
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    xyz, lab = [], []
    for ch in st[0]:
        for r in ch:
            if r.name in ("HOH", lig_comp, "LIG"):
                continue
            for a in r:
                if a.element == gemmi.Element("H"):
                    continue
                xyz.append([a.pos.x, a.pos.y, a.pos.z])
                lab.append("%s/%d" % (ch.name, r.seqid.num))
    return np.asarray(xyz, float), lab


# ---------------------------------------------------------------- alignment


def _cigar(s: str) -> list[tuple[str, int]]:
    out, num = [], ""
    for c in s:
        if c.isdigit():
            num += c
        else:
            out.append((c, int(num)))
            num = ""
    return out


def _pair_one(ps: str, ts: str) -> tuple[list[int], list[int], int]:
    """Sequence-align two chains; return ``(pred_indices, apo_indices, n_identical)``."""
    aln = gemmi.align_string_sequences(list(ps), list(ts), [])
    pi, ti, ident = [], [], 0
    i = j = 0
    for op, ln in _cigar(aln.cigar_str()):
        if op == "M":
            for k in range(ln):
                pi.append(i + k)
                ti.append(j + k)
                if ps[i + k] == ts[j + k]:
                    ident += 1
            i += ln
            j += ln
        elif op == "I":
            i += ln
        elif op == "D":
            j += ln
        else:
            raise ValueError("cigar op %s" % op)
    return pi, ti, ident


def pair_chains(
    pred_chains: dict[str, tuple[str, np.ndarray]],
    apo_chains: dict[str, tuple[str, np.ndarray]],
) -> list[tuple[str, str, int]]:
    """Pair each predicted chain to its highest-identity apo chain without reuse."""
    cand = []
    for pn, (ps, _) in pred_chains.items():
        for an, (asq, _) in apo_chains.items():
            _, _, ident = _pair_one(ps, asq)
            cand.append((ident, pn, an))
    cand.sort(key=lambda c: -c[0])
    used_p, used_a, pairs = set(), set(), []
    for ident, pn, an in cand:
        if pn in used_p or an in used_a or ident <= 0:
            continue
        used_p.add(pn)
        used_a.add(an)
        pairs.append((pn, an, ident))
    if not pairs:
        raise ValueError("no chain pair with sequence identity")
    return pairs


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Proper rotation matrix taking centered ``P`` onto centered ``Q``."""
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


# ---------------------------------------------------------------- apo context


class ApoFrame:
    """Shared apo 29HN reference frame with sequence-aligned pocket C-alpha mapping."""

    def __init__(
        self,
        apo_cif: str | Path | None = None,
        apo_ref_lig: str | Path | None = None,
    ) -> None:
        cif_path = Path(apo_cif) if apo_cif is not None else APO_CIF
        ref_path = Path(apo_ref_lig) if apo_ref_lig is not None else APO_REF_LIG
        self.chains = chains_ca(cif_path)
        ref = Chem.MolFromMolFile(str(ref_path), removeHs=False)
        if ref is None:
            raise ValueError(f"apo reference ligand unreadable: {ref_path}")
        conf = ref.GetConformer()
        self.ref_lig = np.asarray(
            [list(conf.GetAtomPosition(i)) for i in range(ref.GetNumAtoms())], float
        )
        self.ref_centroid = self.ref_lig.mean(0)
        self.rec_xyz, self.rec_lab = receptor_heavy_with_labels(cif_path)
        self._cache: dict = {}

    def index_map(self, pred_chains: dict[str, tuple[str, np.ndarray]]) -> tuple:
        """Return ``(pred_pocket_idx, apo_pocket_xyz, pred_all_idx, apo_all_xyz)``.

        Indices reference the flat C-alpha array returned by ``cif_ca_and_ligand``,
        which concatenates chains in file order.
        """
        key = tuple(sorted((n, s) for n, (s, _) in pred_chains.items()))
        if key in self._cache:
            return self._cache[key]

        offset, offs = 0, {}
        for n, (s, _) in pred_chains.items():
            offs[n] = offset
            offset += len(s)

        pairs = pair_chains(pred_chains, self.chains)
        pred_idx, apo_xyz_all, apo_xyz_pocket, pred_idx_pocket = [], [], [], []
        for pn, an, _ident in pairs:
            ps = pred_chains[pn][0]
            asq, axyz = self.chains[an]
            pi, ti, _ = _pair_one(ps, asq)
            for a, b in zip(pi, ti):
                pred_idx.append(offs[pn] + a)
                apo_xyz_all.append(axyz[b])
                if np.linalg.norm(axyz[b] - self.ref_centroid) <= POCKET_R:
                    pred_idx_pocket.append(offs[pn] + a)
                    apo_xyz_pocket.append(axyz[b])
        res = (
            np.asarray(pred_idx_pocket, int),
            np.asarray(apo_xyz_pocket, float),
            np.asarray(pred_idx, int),
            np.asarray(apo_xyz_all, float),
        )
        self._cache[key] = res
        return res

    def to_apo(
        self,
        pred_flat_ca: np.ndarray,
        pred_chains: dict[str, tuple[str, np.ndarray]],
        lig_xyz: np.ndarray,
    ) -> tuple[np.ndarray, float, int, float, int]:
        """Map a co-folded pose's ligand coordinates into the apo 29HN frame.

        Returns ``(ligand_xyz_in_apo, pocket_ca_rmsd, n_pocket_ca, global_ca_rmsd, n_matched_ca)``.
        """
        pidx_p, apo_p, pidx_g, apo_g = self.index_map(pred_chains)
        if len(pidx_p) < 20:
            raise ValueError("only %d matched pocket CA" % len(pidx_p))
        P = pred_flat_ca[pidx_p]
        pc, ac = P.mean(0), apo_p.mean(0)
        R = kabsch(P - pc, apo_p - ac)
        fit_p = float(np.sqrt((((P - pc) @ R.T + ac - apo_p) ** 2).sum(1).mean()))

        G = pred_flat_ca[pidx_g]
        gc, agc = G.mean(0), apo_g.mean(0)
        Rg = kabsch(G - gc, apo_g - agc)
        fit_g = float(np.sqrt((((G - gc) @ Rg.T + agc - apo_g) ** 2).sum(1).mean()))

        return (
            (lig_xyz - pc) @ R.T + ac,
            fit_p,
            int(len(pidx_p)),
            fit_g,
            int(len(pidx_g)),
        )


def contacts(lig_xyz: np.ndarray, rec_xyz: np.ndarray, rec_lab: list[str]) -> set[str]:
    """Return receptor residue labels within ``CONTACT_R`` of any ligand heavy atom."""
    d = np.linalg.norm(lig_xyz[:, None, :] - rec_xyz[None, :, :], axis=2)
    hit = (d <= CONTACT_R).any(axis=0)
    return {rec_lab[i] for i in np.flatnonzero(hit)}


def jaccard(a: set, b: set) -> float:
    """Jaccard similarity between two contact sets."""
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def flat_heavy(mol: Chem.Mol) -> Chem.Mol:
    """Return a heavy-atom, bond-order-free, charge-free graph copy for RMSD matching."""
    rw = Chem.RWMol(mol)
    for i in sorted(
        (a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1),
        reverse=True,
    ):
        rw.RemoveAtom(i)
    for a in rw.GetAtoms():
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(0)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def mol_xyz(mol: Chem.Mol) -> np.ndarray:
    """Extract 3D conformer coordinates from an RDKit molecule."""
    conf = mol.GetConformer()
    return np.asarray(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], float
    )


def with_coords(mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    """Return a copy of ``mol`` with conformer coordinates replaced by ``xyz``."""
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    if conf.GetNumAtoms() != len(xyz):
        raise ValueError("atom count %d != coords %d" % (conf.GetNumAtoms(), len(xyz)))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    return out
