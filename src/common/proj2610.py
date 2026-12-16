#!/usr/bin/env python3
"""Vectorized GPU closed-form validity projection (Proj2610, arXiv:2610.07037)
with quaternary chiral-center and non-aromatic 6-ring non-flatness extensions.

Key extensions over baseline alternating distance-geometry projection:
  - Quaternary chiral-center inversion (deg=4, spiro & exocyclic):
      Decomposes the molecular graph G \\ {c} into connected components:
        1) If the smallest valid component is a 2-neighbor ring component (spiro
           quaternary centers and symmetric 1,4-ring centers), apply an exact
           proper SO(3) 180-degree rigid rotation of that component around the
           bisector axis of its two bonds to c (det=+1: preserves all internal
           bonds, angles, ring puckers, and any other chiral centers inside the
           component while swapping the two neighbors at c).
        2) Otherwise, if there is a 1-neighbor exocyclic component C_exo
           (preferring the smallest component with 0 other chiral centers),
           reflect both c and C_exo across the plane of the other 3 neighbors
           (k0, k1, k2). This preserves all 4 bond lengths, all 6 tetrahedral
           bond angles at c, internal geometry of C_exo, and freezes the 3
           remaining branches.
        3) Supports early-step isometry correction (with hysteresis margin)
           during the low-noise diffusion tail so the denoiser relaxes the
           pocket and ligand torsions smoothly around the corrected enantiomer.
  - Non-aromatic 6-membered ring non-flatness:
      Extracts the 5 PoseBusters non-flat 6-ring SMARTS from the blind input
      SMILES and derives each ring's reference out-of-plane pucker profile from
      a blind RDKit ETKDGv3 conformer, then projects flattened rings to a safe
      pucker margin (>= 0.16 A on both sides of the best-fit plane vs
      PoseBusters' 0.05 A threshold).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDistGeom

_PT = Chem.GetPeriodicTable()
_ORGANIC_Z = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}
_NON_TET_METAL_Z = {
    12, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    42, 44, 45, 46, 47, 74, 75, 76, 77, 78, 79, 80,
}

# Exact 5 SMARTS from PoseBusters posebusters.modules.flatness.nonflat (no PB import needed)
_PB_NONFLAT_SMARTS = (
    "[C,O,S,N;R1]~1[C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1]1",
    "[C;R1]~1[C;R1][C,O,S,N;R1]~[C,O,S,N;R1][C;R1][C;R1]1",
    "[C;R1]~1[C;R1][C;R1]~[C;R1][C,O,S,N;R1][C;R1]1",
    "[C;R1]~1[C;R1][C;R1][C,O,S,N;R1]~[C,O,S,N;R1][C;R1]1",
    "[C;R1]~1[C;R1][C,O,S,N;R1][C;R1]~[C;R1][C;R1]1",
)
_PB_NONFLAT_PATS = tuple(Chem.MolFromSmarts(s) for s in _PB_NONFLAT_SMARTS)


def _vdw_radius(z: int) -> float:
    if z <= 0:
        return 1.70
    try:
        r = float(_PT.GetRvdw(int(z)))
        return r if r > 0.5 else 1.70
    except Exception:
        return 1.70


def _components_without_atom(mol: Chem.Mol, c_idx: int) -> list[dict]:
    """Decompose molecular graph G \\ {c_idx} into connected components."""
    adj = {a.GetIdx(): [nb.GetIdx() for nb in a.GetNeighbors()] for a in mol.GetAtoms()}
    nbrs = adj[c_idx]
    visited = {c_idx}
    comps = []
    for nb in nbrs:
        if nb in visited:
            continue
        comp = []
        q = [nb]
        visited.add(nb)
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comp_set = set(comp)
        comp_nbrs = [x for x in nbrs if x in comp_set]
        n_other_chiral = sum(
            1
            for x in comp
            if mol.GetAtomWithIdx(x).GetChiralTag()
            in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        )
        comps.append({
            "atoms": sorted(comp),
            "size": len(comp),
            "nbrs": comp_nbrs,
            "n_other_chiral": n_other_chiral,
        })
    comps.sort(key=lambda d: (d["size"], d["n_other_chiral"]))
    return comps


@dataclass
class Proj2610Config:
    t_thresh: float = 0.40          # activate projection in low-noise tail (sigma <= 0.40)
    n_iters_step: int = 8           # alternating projection iterations per diffusion step
    n_iters_final: int = 80         # alternating projection iterations on final output
    vdw_scale: float = 0.80         # inter-chain lig-prot clash margin (PB checks 0.75)
    chiral_min_vol: float = 0.35    # minimum signed tetrahedral volume (A^3)
    ez_cos_thresh: float = 0.85     # minimum |cos(dihedral)| for E/Z double bonds
    nonflat_min_pucker: float = 0.16  # minimum out-of-plane distance on both sides (PB checks >= 0.05 A)


class ProtenixProjector2610:
    """Closed-form vectorized GPU projector for coordinate tensors ``(K, N_atom, 3)``."""

    def __init__(
        self,
        lig_mol_hfree: Chem.Mol,
        lig_gidx: np.ndarray,
        prot_gidx: np.ndarray,
        all_atomic_nums: np.ndarray,
        device: torch.device,
        cfg: Optional[Proj2610Config] = None,
    ) -> None:
        self.cfg = cfg or Proj2610Config()
        self.device = device
        self.lig_gidx_np = np.asarray(lig_gidx, dtype=np.int64)
        self.prot_gidx_np = np.asarray(prot_gidx, dtype=np.int64)
        self.lig_gidx = torch.tensor(self.lig_gidx_np, dtype=torch.long, device=device)
        self.prot_gidx = torch.tensor(self.prot_gidx_np, dtype=torch.long, device=device)

        n_lig = lig_mol_hfree.GetNumAtoms()
        assert len(self.lig_gidx_np) == n_lig, f"lig_gidx len {len(self.lig_gidx_np)} != {n_lig}"

        # Element vdW radii for all atoms
        vdw_all = np.array([_vdw_radius(int(z)) for z in all_atomic_nums], dtype=np.float32)
        self.atom_vdw = torch.tensor(vdw_all, dtype=torch.float32, device=device)

        lig_z = [a.GetAtomicNum() for a in lig_mol_hfree.GetAtoms()]
        pos_ref = lig_mol_hfree.GetConformer(0).GetPositions()

        # --- Detect PoseBusters non-flat 6-membered rings first so bounds tighten 1,3 angles ---
        nonflat_matched: dict[tuple[int, ...], tuple[int, ...]] = {}
        for pat in _PB_NONFLAT_PATS:
            if pat is None:
                continue
            for m in lig_mol_hfree.GetSubstructMatches(pat):
                key = tuple(sorted(m))
                if key not in nonflat_matched:
                    nonflat_matched[key] = tuple(m)

        nonflat_ring_sets = [set(k) for k in nonflat_matched]
        self.nonflat_rings: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        for key, ordered in nonflat_matched.items():
            pts_r = pos_ref[list(ordered)]
            X_r = pts_r - pts_r.mean(axis=0, keepdims=True)
            _, _, vh_r = np.linalg.svd(X_r, full_matrices=False)
            d_ref = X_r @ vh_r[-1]
            d_ref = d_ref - d_ref.mean()
            ref_min_side = min(float(d_ref.max()), float((-d_ref).max()))
            if ref_min_side < 0.06:
                d_ref = np.array([0.22, -0.22, 0.22, -0.22, 0.22, -0.22], dtype=np.float32)
                ref_min_side = 0.22
            tgt = min(max(self.cfg.nonflat_min_pucker, 0.14), max(0.14, ref_min_side * 0.90))
            prof_min_want = max(tgt + 0.04, 0.20)
            if ref_min_side < prof_min_want:
                d_ref = d_ref * (prof_min_want / max(ref_min_side, 1e-4))
            g = torch.tensor([int(self.lig_gidx_np[idx]) for idx in ordered], dtype=torch.long, device=device)
            t_puck = torch.tensor(d_ref.astype(np.float32), dtype=torch.float32, device=device)
            self.nonflat_rings.append((g, t_puck, float(tgt)))

        # --- (a) Distance-geometry bounds (bond, angle, non-bonded) ---
        try:
            bm = rdDistGeom.GetMoleculeBoundsMatrix(
                lig_mol_hfree, set15bounds=True, scaleVDW=True
            )
        except Exception:
            bm = None

        dist_mat = Chem.GetDistanceMatrix(lig_mol_hfree)

        b_i, b_j, b_lb, b_ub = [], [], [], []
        a_i, a_j, a_lb, a_ub = [], [], [], []
        nc_i, nc_j, nc_lb = [], [], []

        for i in range(n_lig):
            gi = int(self.lig_gidx_np[i])
            zi = lig_z[i]
            for j in range(i + 1, n_lig):
                gj = int(self.lig_gidx_np[j])
                zj = lig_z[j]
                td = int(dist_mat[i, j])
                is_metal_pair = (zi not in _ORGANIC_Z) or (zj not in _ORGANIC_Z)
                in_same_nonflat = any((i in rs and j in rs) for rs in nonflat_ring_sets)
                if bm is not None:
                    ub_raw = float(bm[i, j])
                    lb_raw = float(bm[j, i])
                else:
                    d_ref = float(np.linalg.norm(pos_ref[i] - pos_ref[j]))
                    lb_raw, ub_raw = d_ref * 0.90, d_ref * 1.10

                if td == 1:
                    if is_metal_pair:
                        lo = lb_raw * 0.78
                        hi = ub_raw * 1.20
                    else:
                        bond_cut = 0.35 + 0.5 * (vdw_all[gi] + vdw_all[gj])
                        lo = lb_raw * (0.97 if in_same_nonflat else 0.95)
                        hi = min(ub_raw * 1.05, bond_cut)
                        if lo > hi:
                            mid = 0.5 * (lo + hi)
                            lo = hi = mid
                    b_i.append(gi); b_j.append(gj); b_lb.append(lo); b_ub.append(hi)
                elif td == 2:
                    nbs_i = set(nb.GetIdx() for nb in lig_mol_hfree.GetAtomWithIdx(i).GetNeighbors())
                    nbs_j = set(nb.GetIdx() for nb in lig_mol_hfree.GetAtomWithIdx(j).GetNeighbors())
                    mid_metal = any(lig_z[k] not in _ORGANIC_Z for k in (nbs_i & nbs_j))
                    if is_metal_pair or mid_metal:
                        lo = lb_raw * 0.78
                        hi = ub_raw * 1.20
                    elif in_same_nonflat:
                        lo = lb_raw * 0.93
                        hi = ub_raw * 1.04
                    else:
                        lo = lb_raw * 0.90
                        hi = ub_raw * 1.10
                    if (not is_metal_pair) and (not mid_metal):
                        rcov_cut = 0.48 + float(_PT.GetRcovalent(int(zi))) + float(_PT.GetRcovalent(int(zj)))
                        lo = max(lo, rcov_cut)
                    if lo > hi:
                        mid = 0.5 * (lo + hi)
                        lo = hi = mid
                    a_i.append(gi); a_j.append(gj); a_lb.append(lo); a_ub.append(hi)
                elif td >= 3:
                    if is_metal_pair:
                        lo = max(lb_raw * 0.80, 1.50)
                    else:
                        bond_cut = 0.35 + 0.5 * (vdw_all[gi] + vdw_all[gj])
                        lo = max(lb_raw * 0.85, bond_cut)
                    nc_i.append(gi); nc_j.append(gj); nc_lb.append(lo)

        self.b_i = torch.tensor(b_i, dtype=torch.long, device=device)
        self.b_j = torch.tensor(b_j, dtype=torch.long, device=device)
        self.b_lb = torch.tensor(b_lb, dtype=torch.float32, device=device)
        self.b_ub = torch.tensor(b_ub, dtype=torch.float32, device=device)

        self.a_i = torch.tensor(a_i, dtype=torch.long, device=device)
        self.a_j = torch.tensor(a_j, dtype=torch.long, device=device)
        self.a_lb = torch.tensor(a_lb, dtype=torch.float32, device=device)
        self.a_ub = torch.tensor(a_ub, dtype=torch.float32, device=device)

        self.nc_i = torch.tensor(nc_i, dtype=torch.long, device=device)
        self.nc_j = torch.tensor(nc_j, dtype=torch.long, device=device)
        self.nc_lb = torch.tensor(nc_lb, dtype=torch.float32, device=device)

        # --- (b) Planar groups (aromatic 5/6 rings + sp2 double-bond planes) ---
        self.planar_groups: list[torch.Tensor] = []
        ri = lig_mol_hfree.GetRingInfo()
        for ring in ri.AtomRings():
            if len(ring) in (5, 6):
                if all(lig_mol_hfree.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
                    g = [int(self.lig_gidx_np[idx]) for idx in ring]
                    self.planar_groups.append(torch.tensor(g, dtype=torch.long, device=device))

        for bond in lig_mol_hfree.GetBonds():
            if bond.GetBondType() == Chem.BondType.DOUBLE and not bond.GetIsAromatic():
                a0, a1 = bond.GetBeginAtom(), bond.GetEndAtom()
                if a0.GetAtomicNum() in _ORGANIC_Z and a1.GetAtomicNum() in _ORGANIC_Z:
                    if a0.GetDegree() <= 3 and a1.GetDegree() <= 3:
                        pts = [a0.GetIdx(), a1.GetIdx()]
                        for nb in a0.GetNeighbors():
                            if nb.GetIdx() != a1.GetIdx():
                                pts.append(nb.GetIdx())
                        for nb in a1.GetNeighbors():
                            if nb.GetIdx() != a0.GetIdx():
                                pts.append(nb.GetIdx())
                        if len(pts) >= 4:
                            g = [int(self.lig_gidx_np[idx]) for idx in pts]
                            self.planar_groups.append(torch.tensor(g, dtype=torch.long, device=device))

        # --- (c) 4-Face Tetrahedral Chirality Quads & Exact Isometry Ops ---
        c_quads: list[tuple[int, int, int, int]] = []
        c_pos: list[bool] = []
        self.c_iso_ops: list[tuple] = []
        n_deg4_iso = 0

        for atom in lig_mol_hfree.GetAtoms():
            if atom.GetAtomicNum() in _NON_TET_METAL_Z:
                continue
            if atom.GetChiralTag() not in (
                Chem.ChiralType.CHI_TETRAHEDRAL_CW,
                Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
            ):
                continue
            c_idx = atom.GetIdx()
            nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
            if len(nbrs) < 3 or len(nbrs) > 4:
                continue

            if len(nbrs) == 3:
                faces = [(nbrs[0], nbrs[1], nbrs[2], c_idx)]
                p0, p1, p2, p3 = pos_ref[nbrs[0]], pos_ref[nbrs[1]], pos_ref[nbrs[2]], pos_ref[c_idx]
                v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                if abs(v_ref) >= 0.15:
                    self.c_iso_ops.append((
                        "reflect_c",
                        int(self.lig_gidx_np[nbrs[0]]),
                        int(self.lig_gidx_np[nbrs[1]]),
                        int(self.lig_gidx_np[nbrs[2]]),
                        int(self.lig_gidx_np[c_idx]),
                        1.0 if v_ref > 0.0 else -1.0,
                    ))
            else:
                faces = [
                    (nbrs[0], nbrs[1], nbrs[2], c_idx),
                    (nbrs[0], nbrs[1], nbrs[3], c_idx),
                    (nbrs[0], nbrs[2], nbrs[3], c_idx),
                    (nbrs[1], nbrs[2], nbrs[3], c_idx),
                ]
                leaves = [nb for nb in nbrs if lig_mol_hfree.GetAtomWithIdx(nb).GetDegree() == 1]
                non_leaves = [nb for nb in nbrs if nb not in leaves]

                if len(leaves) >= 2:
                    la, lb = leaves[0], leaves[1]
                    k0 = non_leaves[0] if non_leaves else leaves[2]
                    p0, p1, p2, p3 = pos_ref[la], pos_ref[lb], pos_ref[k0], pos_ref[c_idx]
                    v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                    if abs(v_ref) >= 0.15:
                        self.c_iso_ops.append((
                            "swap_leaves",
                            int(self.lig_gidx_np[la]),
                            int(self.lig_gidx_np[lb]),
                            int(self.lig_gidx_np[k0]),
                            int(self.lig_gidx_np[c_idx]),
                            1.0 if v_ref > 0.0 else -1.0,
                        ))
                        n_deg4_iso += 1
                else:
                    comps = _components_without_atom(lig_mol_hfree, c_idx)
                    best_choice = None
                    for comp in comps:
                        if len(comp["nbrs"]) == 2:
                            cost = comp["size"]
                            if best_choice is None or cost < best_choice[0]:
                                best_choice = (cost, "rot180_ring_comp", comp)
                        elif len(comp["nbrs"]) == 1 and comp["n_other_chiral"] == 0:
                            cost = comp["size"] + 1
                            if best_choice is None or cost < best_choice[0]:
                                best_choice = (cost, "reflect_c_and_branch", comp)

                    if best_choice is not None:
                        _, op_kind, comp = best_choice
                        if op_kind == "rot180_ring_comp":
                            u1, u2 = comp["nbrs"][0], comp["nbrs"][1]
                            others = [x for x in nbrs if x not in (u1, u2)]
                            v1 = others[0]
                            p0, p1, p2, p3 = pos_ref[u1], pos_ref[u2], pos_ref[v1], pos_ref[c_idx]
                            v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                            if abs(v_ref) >= 0.15:
                                comp_g = torch.tensor(
                                    [int(self.lig_gidx_np[a]) for a in comp["atoms"]],
                                    dtype=torch.long,
                                    device=device,
                                )
                                self.c_iso_ops.append((
                                    "rot180_ring_comp",
                                    int(self.lig_gidx_np[u1]),
                                    int(self.lig_gidx_np[u2]),
                                    int(self.lig_gidx_np[v1]),
                                    int(self.lig_gidx_np[c_idx]),
                                    comp_g,
                                    1.0 if v_ref > 0.0 else -1.0,
                                ))
                                n_deg4_iso += 1
                        elif op_kind == "reflect_c_and_branch":
                            la = comp["nbrs"][0]
                            ks = [x for x in nbrs if x != la]
                            k0, k1, k2 = ks[0], ks[1], ks[2]
                            p0, p1, p2, p3 = pos_ref[k0], pos_ref[k1], pos_ref[k2], pos_ref[c_idx]
                            v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                            if abs(v_ref) >= 0.15:
                                move_atoms = [c_idx] + comp["atoms"]
                                move_g = torch.tensor(
                                    [int(self.lig_gidx_np[a]) for a in move_atoms],
                                    dtype=torch.long,
                                    device=device,
                                )
                                self.c_iso_ops.append((
                                    "reflect_c_and_branch",
                                    int(self.lig_gidx_np[k0]),
                                    int(self.lig_gidx_np[k1]),
                                    int(self.lig_gidx_np[k2]),
                                    int(self.lig_gidx_np[c_idx]),
                                    move_g,
                                    1.0 if v_ref > 0.0 else -1.0,
                                ))
                                n_deg4_iso += 1
                    elif len(comps) >= 2:
                        one_nbr_comps = [c for c in comps if len(c["nbrs"]) == 1]
                        if len(one_nbr_comps) >= 2:
                            ca, cb = one_nbr_comps[0], one_nbr_comps[1]
                            u1, u2 = ca["nbrs"][0], cb["nbrs"][0]
                            others = [x for x in nbrs if x not in (u1, u2)]
                            v1 = others[0]
                            p0, p1, p2, p3 = pos_ref[u1], pos_ref[u2], pos_ref[v1], pos_ref[c_idx]
                            v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                            if abs(v_ref) >= 0.15:
                                comp_g = torch.tensor(
                                    [int(self.lig_gidx_np[a]) for a in sorted(ca["atoms"] + cb["atoms"])],
                                    dtype=torch.long,
                                    device=device,
                                )
                                self.c_iso_ops.append((
                                    "rot180_ring_comp",
                                    int(self.lig_gidx_np[u1]),
                                    int(self.lig_gidx_np[u2]),
                                    int(self.lig_gidx_np[v1]),
                                    int(self.lig_gidx_np[c_idx]),
                                    comp_g,
                                    1.0 if v_ref > 0.0 else -1.0,
                                ))
                                n_deg4_iso += 1

            for f0, f1, f2, fc in faces:
                p0, p1, p2, p3 = pos_ref[f0], pos_ref[f1], pos_ref[f2], pos_ref[fc]
                v_ref = float(np.dot(np.cross(p1 - p3, p0 - p3), p2 - p3))
                if abs(v_ref) < 0.15:
                    continue
                g0, g1, g2, gc = (
                    int(self.lig_gidx_np[f0]),
                    int(self.lig_gidx_np[f1]),
                    int(self.lig_gidx_np[f2]),
                    int(self.lig_gidx_np[fc]),
                )
                c_quads.append((g0, g1, g2, gc))
                c_pos.append(v_ref > 0.0)

        if c_quads:
            self.c_idx = torch.tensor(c_quads, dtype=torch.long, device=device)
            self.c_sign = torch.tensor([1.0 if b else -1.0 for b in c_pos], dtype=torch.float32, device=device)
        else:
            self.c_idx = torch.empty((0, 4), dtype=torch.long, device=device)
            self.c_sign = torch.empty((0,), dtype=torch.float32, device=device)

        # --- (d) Signed E/Z Double-Bond Quads ---
        ez_quads: list[tuple[int, int, int, int]] = []
        ez_cis: list[bool] = []
        for bond in lig_mol_hfree.GetBonds():
            if bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            st = bond.GetStereo()
            if st not in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                continue
            sa = list(bond.GetStereoAtoms())
            if len(sa) != 2:
                continue
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if lig_mol_hfree.GetBondBetweenAtoms(sa[0], a1) is not None and lig_mol_hfree.GetBondBetweenAtoms(sa[1], a2) is not None:
                i0, i1, i2, i3 = sa[0], a1, a2, sa[1]
            elif lig_mol_hfree.GetBondBetweenAtoms(sa[1], a1) is not None and lig_mol_hfree.GetBondBetweenAtoms(sa[0], a2) is not None:
                i0, i1, i2, i3 = sa[1], a1, a2, sa[0]
            else:
                continue
            p0, p1, p2, p3 = pos_ref[i0], pos_ref[i1], pos_ref[i2], pos_ref[i3]
            b_axis = p2 - p1
            b_hat = b_axis / (np.linalg.norm(b_axis) + 1e-8)
            u = (p0 - p1) - np.dot(p0 - p1, b_hat) * b_hat
            v = (p3 - p2) - np.dot(p3 - p2, b_hat) * b_hat
            cos_ref = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))
            is_cis = cos_ref > 0.0
            ez_quads.append((
                int(self.lig_gidx_np[i0]),
                int(self.lig_gidx_np[i1]),
                int(self.lig_gidx_np[i2]),
                int(self.lig_gidx_np[i3]),
            ))
            ez_cis.append(is_cis)

        if ez_quads:
            self.ez_idx = torch.tensor(ez_quads, dtype=torch.long, device=device)
            self.ez_sign = torch.tensor([1.0 if b else -1.0 for b in ez_cis], dtype=torch.float32, device=device)
        else:
            self.ez_idx = torch.empty((0, 4), dtype=torch.long, device=device)
            self.ez_sign = torch.empty((0,), dtype=torch.float32, device=device)

        self.summary = {
            "n_lig_atoms": n_lig,
            "n_bonds": len(b_i),
            "n_angles": len(a_i),
            "n_noncov": len(nc_i),
            "n_planar": len(self.planar_groups),
            "n_nonflat_rings": len(self.nonflat_rings),
            "n_chiral_faces": len(c_quads),
            "n_iso_ops": len(self.c_iso_ops),
            "n_deg4_iso_ops": n_deg4_iso,
            "iso_op_kinds": [op[0] for op in self.c_iso_ops],
            "n_ez_bonds": len(ez_quads),
        }

    def _project_pairs(
        self,
        x: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        lb: torch.Tensor,
        ub: Optional[torch.Tensor],
        alpha: float = 0.8,
    ) -> torch.Tensor:
        if idx_i.numel() == 0:
            return x
        xi = x[:, idx_i, :]
        xj = x[:, idx_j, :]
        diff = xi - xj
        dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-6)

        target = dist.clone()
        lo_mask = dist < lb.unsqueeze(0)
        target = torch.where(lo_mask, lb.unsqueeze(0).expand_as(dist), target)
        if ub is not None:
            hi_mask = dist > ub.unsqueeze(0)
            target = torch.where(hi_mask, ub.unsqueeze(0).expand_as(dist), target)
            viol = lo_mask | hi_mask
        else:
            viol = lo_mask

        if not viol.any():
            return x

        delta = (0.5 * alpha * (target - dist) / dist).unsqueeze(-1) * diff
        delta = torch.where(viol.unsqueeze(-1), delta, torch.zeros_like(delta))

        K, N, _ = x.shape
        disp = torch.zeros_like(x)
        cnt = torch.zeros((K, N, 1), dtype=x.dtype, device=x.device)
        v_f = viol.to(x.dtype).unsqueeze(-1)

        ii = idx_i.view(1, -1, 1).expand(K, -1, 3)
        jj = idx_j.view(1, -1, 1).expand(K, -1, 3)
        ii1 = idx_i.view(1, -1, 1).expand(K, -1, 1)
        jj1 = idx_j.view(1, -1, 1).expand(K, -1, 1)

        disp.scatter_add_(1, ii, delta)
        disp.scatter_add_(1, jj, -delta)
        cnt.scatter_add_(1, ii1, v_f)
        cnt.scatter_add_(1, jj1, v_f)

        return x + disp / cnt.clamp(min=1.0)

    def _project_planar(self, x: torch.Tensor) -> torch.Tensor:
        if not self.planar_groups:
            return x
        x = x.clone()
        for g in self.planar_groups:
            pts = x[:, g, :]
            ctr = pts.mean(dim=1, keepdim=True)
            rel = pts - ctr
            try:
                _, _, vh = torch.linalg.svd(rel, full_matrices=False)
                normal = vh[:, -1, :]
                proj_n = (rel * normal.unsqueeze(1)).sum(dim=-1, keepdim=True)
                x[:, g, :] = pts - 0.7 * proj_n * normal.unsqueeze(1)
            except Exception:
                continue
        return x

    def _project_nonflat_rings(self, x: torch.Tensor) -> torch.Tensor:
        """Enforce non-flatness on PoseBusters-checked non-aromatic 6-membered rings."""
        if not self.nonflat_rings:
            return x
        x = x.clone()
        for g, t_puck, tgt in self.nonflat_rings:
            pts = x[:, g, :]
            ctr = pts.mean(dim=1, keepdim=True)
            rel = pts - ctr
            try:
                _, _, vh = torch.linalg.svd(rel, full_matrices=False)
                normal = vh[:, -1, :]
            except Exception:
                continue
            d = (rel * normal.unsqueeze(1)).sum(dim=-1)
            cur_min_side = torch.minimum(d.max(dim=-1).values, (-d).max(dim=-1).values)
            viol = cur_min_side < tgt
            if not viol.any():
                continue
            dot_sign = (d * t_puck.unsqueeze(0)).sum(dim=-1, keepdim=True)
            sgn = torch.where(dot_sign >= 0.0, torch.ones_like(dot_sign), -torch.ones_like(dot_sign))
            d_tgt = sgn * t_puck.unsqueeze(0)
            delta_d = 0.7 * (d_tgt - d)
            delta_d = torch.where(viol.unsqueeze(-1), delta_d, torch.zeros_like(delta_d))
            x[:, g, :] = pts + delta_d.unsqueeze(-1) * normal.unsqueeze(1)
        return x

    def _project_chiral_faces(self, x: torch.Tensor, final_step: bool = False) -> torch.Tensor:
        if self.c_idx.numel() == 0:
            return x
        x = x.clone()
        p0 = x[:, self.c_idx[:, 0], :]
        p1 = x[:, self.c_idx[:, 1], :]
        p2 = x[:, self.c_idx[:, 2], :]
        p3 = x[:, self.c_idx[:, 3], :]

        u0 = p0 - p3
        u1 = p1 - p3
        u2 = p2 - p3
        n = torch.cross(u1, u0, dim=-1)
        vol = (n * u2).sum(dim=-1)
        signed = vol * self.c_sign.unsqueeze(0)

        v_min = self.cfg.chiral_min_vol
        viol = signed < v_min
        if not viol.any():
            return x

        e10 = p1 - p0
        e20 = p2 - p0
        tri_n = torch.cross(e10, e20, dim=-1)
        tri_area2 = (tri_n * tri_n).sum(dim=-1).clamp(min=1e-6)

        deficit = (v_min - signed).clamp(min=0.0)
        step = (deficit / tri_area2).clamp(max=2.5)
        move_c = (self.c_sign.unsqueeze(0) * step).unsqueeze(-1) * tri_n
        move_c = torch.where(viol.unsqueeze(-1), move_c, torch.zeros_like(move_c))

        K, N, _ = x.shape
        disp = torch.zeros_like(x)
        cnt = torch.zeros((K, N, 1), dtype=x.dtype, device=x.device)
        v_f = viol.to(x.dtype).unsqueeze(-1)

        gc = self.c_idx[:, 3].view(1, -1, 1).expand(K, -1, 3)
        gc1 = self.c_idx[:, 3].view(1, -1, 1).expand(K, -1, 1)
        disp.scatter_add_(1, gc, 0.75 * move_c)
        cnt.scatter_add_(1, gc1, v_f)
        for col in (0, 1, 2):
            gi = self.c_idx[:, col].view(1, -1, 1).expand(K, -1, 3)
            gi1 = self.c_idx[:, col].view(1, -1, 1).expand(K, -1, 1)
            disp.scatter_add_(1, gi, -0.25 * move_c)
            cnt.scatter_add_(1, gi1, v_f)

        return x + disp / cnt.clamp(min=1.0)

    def _project_ez(self, x: torch.Tensor) -> torch.Tensor:
        if self.ez_idx.numel() == 0:
            return x
        x = x.clone()
        p0 = x[:, self.ez_idx[:, 0], :]
        p1 = x[:, self.ez_idx[:, 1], :]
        p2 = x[:, self.ez_idx[:, 2], :]
        p3 = x[:, self.ez_idx[:, 3], :]

        b = p2 - p1
        b_hat = b / torch.linalg.norm(b, dim=-1, keepdim=True).clamp(min=1e-6)
        u = (p0 - p1) - ((p0 - p1) * b_hat).sum(dim=-1, keepdim=True) * b_hat
        v = (p3 - p2) - ((p3 - p2) * b_hat).sum(dim=-1, keepdim=True) * b_hat
        u_norm = torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-6)
        v_norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-6)
        u_hat = u / u_norm
        v_hat = v / v_norm

        cos_val = (u_hat * v_hat).sum(dim=-1)
        signed_cos = cos_val * self.ez_sign.unsqueeze(0)
        viol = signed_cos < self.cfg.ez_cos_thresh
        if not viol.any():
            return x

        tgt_u = self.ez_sign.unsqueeze(0).unsqueeze(-1) * v_hat
        mid_u = u_hat + tgt_u
        mid_norm = torch.linalg.norm(mid_u, dim=-1, keepdim=True)
        perp = torch.cross(b_hat, u_hat, dim=-1)
        mid_u = torch.where(mid_norm < 0.1, perp, mid_u)
        mid_u = mid_u / torch.linalg.norm(mid_u, dim=-1, keepdim=True).clamp(min=1e-6)
        mid_v = self.ez_sign.unsqueeze(0).unsqueeze(-1) * mid_u

        new_p0 = p1 + ((p0 - p1) * b_hat).sum(dim=-1, keepdim=True) * b_hat + u_norm * mid_u
        new_p3 = p2 + ((p3 - p2) * b_hat).sum(dim=-1, keepdim=True) * b_hat + v_norm * mid_v

        alpha = 0.65
        d0 = torch.where(viol.unsqueeze(-1), alpha * (new_p0 - p0), torch.zeros_like(p0))
        d3 = torch.where(viol.unsqueeze(-1), alpha * (new_p3 - p3), torch.zeros_like(p3))

        K, N, _ = x.shape
        disp = torch.zeros_like(x)
        cnt = torch.zeros((K, N, 1), dtype=x.dtype, device=x.device)
        v_f = viol.to(x.dtype).unsqueeze(-1)
        g0 = self.ez_idx[:, 0].view(1, -1, 1).expand(K, -1, 3)
        g3 = self.ez_idx[:, 3].view(1, -1, 1).expand(K, -1, 3)
        g0_1 = self.ez_idx[:, 0].view(1, -1, 1).expand(K, -1, 1)
        g3_1 = self.ez_idx[:, 3].view(1, -1, 1).expand(K, -1, 1)
        disp.scatter_add_(1, g0, d0)
        disp.scatter_add_(1, g3, d3)
        cnt.scatter_add_(1, g0_1, v_f)
        cnt.scatter_add_(1, g3_1, v_f)
        return x + disp / cnt.clamp(min=1.0)

    def _project_vdw_clash(self, x: torch.Tensor) -> torch.Tensor:
        if self.prot_gidx.numel() == 0 or self.lig_gidx.numel() == 0:
            return x
        xl = x[:, self.lig_gidx, :]
        xp = x[:, self.prot_gidx, :]
        lmin = xl.amin(dim=(0, 1)) - 6.0
        lmax = xl.amax(dim=(0, 1)) + 6.0
        in_box = ((xp >= lmin) & (xp <= lmax)).all(dim=-1).any(dim=0)
        if not in_box.any():
            return x
        sub_p_idx = self.prot_gidx[in_box]
        xp_sub = x[:, sub_p_idx, :]

        diff = xl.unsqueeze(2) - xp_sub.unsqueeze(1)
        dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-6)
        r_sum = self.cfg.vdw_scale * (
            self.atom_vdw[self.lig_gidx].unsqueeze(1) + self.atom_vdw[sub_p_idx].unsqueeze(0)
        )
        viol = dist < r_sum.unsqueeze(0)
        if not viol.any():
            return x

        deficit = (r_sum.unsqueeze(0) - dist).clamp(min=0.0)
        push = (0.65 * deficit / dist).unsqueeze(-1) * diff
        push = torch.where(viol.unsqueeze(-1), push, torch.zeros_like(push))
        cnt_l = viol.to(x.dtype).sum(dim=2, keepdim=True).clamp(min=1.0)
        x = x.clone()
        x[:, self.lig_gidx, :] = xl + push.sum(dim=2) / cnt_l
        return x

    def _project_chiral_isometry(self, x: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
        """Exact 1-shot reflection/rotation/swap isometries for inverted chiral centers."""
        if not self.c_iso_ops:
            return x
        x = x.clone()
        for op in self.c_iso_ops:
            kind = op[0]
            if kind == "reflect_c":
                _, g0, g1, g2, gc, sgn = op
                p0, p1, p2, pc = x[:, g0], x[:, g1], x[:, g2], x[:, gc]
                vol = (torch.cross(p1 - pc, p0 - pc, dim=-1) * (p2 - pc)).sum(dim=-1)
                inv = (vol * sgn) < -margin
                if inv.any():
                    tri_n = torch.cross(p1 - p0, p2 - p0, dim=-1)
                    tri_n = tri_n / torch.linalg.norm(tri_n, dim=-1, keepdim=True).clamp(min=1e-6)
                    dist_pl = ((pc - p0) * tri_n).sum(dim=-1, keepdim=True)
                    pc_ref = pc - 2.0 * dist_pl * tri_n
                    x[:, gc] = torch.where(inv.unsqueeze(-1), pc_ref, pc)
            elif kind == "swap_leaves":
                _, la, lb, k0, gc, sgn = op
                pa, pb, pk, pc = x[:, la], x[:, lb], x[:, k0], x[:, gc]
                vol = (torch.cross(pb - pc, pa - pc, dim=-1) * (pk - pc)).sum(dim=-1)
                inv = (vol * sgn) < -margin
                if inv.any():
                    va = pa - pc
                    vb = pb - pc
                    da = torch.linalg.norm(va, dim=-1, keepdim=True).clamp(min=1e-6)
                    db = torch.linalg.norm(vb, dim=-1, keepdim=True).clamp(min=1e-6)
                    new_pa = pc + (vb / db) * da
                    new_pb = pc + (va / da) * db
                    x[:, la] = torch.where(inv.unsqueeze(-1), new_pa, pa)
                    x[:, lb] = torch.where(inv.unsqueeze(-1), new_pb, pb)
            elif kind == "rot180_ring_comp":
                _, u1, u2, v1, gc, comp_g, sgn = op
                p1, p2, pv, pc = x[:, u1], x[:, u2], x[:, v1], x[:, gc]
                vol = (torch.cross(p2 - pc, p1 - pc, dim=-1) * (pv - pc)).sum(dim=-1)
                inv = (vol * sgn) < -margin
                if inv.any():
                    b1 = p1 - pc
                    b2 = p2 - pc
                    b1_hat = b1 / torch.linalg.norm(b1, dim=-1, keepdim=True).clamp(min=1e-6)
                    b2_hat = b2 / torch.linalg.norm(b2, dim=-1, keepdim=True).clamp(min=1e-6)
                    axis = b1_hat + b2_hat
                    axis_norm = torch.linalg.norm(axis, dim=-1, keepdim=True)
                    fb = torch.cross(b1_hat, pv - pc, dim=-1)
                    axis = torch.where(axis_norm < 1e-3, fb, axis)
                    axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp(min=1e-6)
                    pts = x[:, comp_g, :]
                    rel = pts - pc.unsqueeze(1)
                    proj = (rel * axis.unsqueeze(1)).sum(dim=-1, keepdim=True)
                    rot_pts = pc.unsqueeze(1) + 2.0 * proj * axis.unsqueeze(1) - rel
                    x[:, comp_g, :] = torch.where(inv.view(-1, 1, 1), rot_pts, pts)
            elif kind == "reflect_c_and_branch":
                _, k0, k1, k2, gc, move_g, sgn = op
                p0, p1, p2, pc = x[:, k0], x[:, k1], x[:, k2], x[:, gc]
                vol = (torch.cross(p1 - pc, p0 - pc, dim=-1) * (p2 - pc)).sum(dim=-1)
                inv = (vol * sgn) < -margin
                if inv.any():
                    tri_n = torch.cross(p1 - p0, p2 - p0, dim=-1)
                    tri_n = tri_n / torch.linalg.norm(tri_n, dim=-1, keepdim=True).clamp(min=1e-6)
                    pts = x[:, move_g, :]
                    dist_pl = ((pts - p0.unsqueeze(1)) * tri_n.unsqueeze(1)).sum(dim=-1, keepdim=True)
                    ref_pts = pts - 2.0 * dist_pl * tri_n.unsqueeze(1)
                    x[:, move_g, :] = torch.where(inv.view(-1, 1, 1), ref_pts, pts)
        return x

    @torch.no_grad()
    def project(self, x_in: torch.Tensor, final_step: bool = False) -> torch.Tensor:
        """Project coordinate tensor ``(..., K, N_atom, 3)`` in float32, returning original dtype."""
        orig_dtype = x_in.dtype
        orig_shape = x_in.shape
        x = x_in.reshape(-1, orig_shape[-2], 3).float()
        n_iters = self.cfg.n_iters_final if final_step else self.cfg.n_iters_step

        if final_step:
            x = self._project_chiral_isometry(x, margin=0.0)
        else:
            x = self._project_chiral_isometry(x, margin=0.08)

        for it in range(n_iters):
            if final_step and it == (n_iters // 2):
                x = self._project_chiral_isometry(x, margin=0.0)
            x = self._project_chiral_faces(x, final_step=final_step)
            x = self._project_ez(x)
            x = self._project_planar(x)
            x = self._project_nonflat_rings(x)
            x = self._project_pairs(x, self.nc_i, self.nc_j, self.nc_lb, None, alpha=0.8)
            x = self._project_pairs(x, self.a_i, self.a_j, self.a_lb, self.a_ub, alpha=0.8)
            x = self._project_pairs(x, self.b_i, self.b_j, self.b_lb, self.b_ub, alpha=0.9)
            if final_step and (it % 2 == 0 or it == n_iters - 1):
                x = self._project_vdw_clash(x)
                x = self._project_nonflat_rings(x)
                x = self._project_pairs(x, self.a_i, self.a_j, self.a_lb, self.a_ub, alpha=0.8)
                x = self._project_pairs(x, self.b_i, self.b_j, self.b_lb, self.b_ub, alpha=0.9)

        return x.reshape(orig_shape).to(orig_dtype)
