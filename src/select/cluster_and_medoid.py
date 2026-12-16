#!/usr/bin/env python3
"""Sequence-aligned pose clustering, medoid selection, and cross-family discordance detection.

Aligns every candidate protein-ligand complex onto the canonical apo pocket frame via
sequence alignment (`src.common.framelib.ApoFrame.to_apo`, never raw residue numbering),
clusters poses by symmetry-aware heavy-atom RMSD, extracts within-family and cross-family
medoids, verifies PoseBusters (`config="dock"`), and flags discordant targets for
unified-receptor structural-likelihood (Mode-U) or Dual-MLIP physics adjudication.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import inspect
import json
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign
from rdkit.Geometry import Point3D

from src.common import framelib as F
from src.common.config import load_config, resolve_path

RDLogger.DisableLog("rdApp.*")

_WORKER_APO: Optional[F.ApoFrame] = None
_WORKER_PB: Any = None
_WORKER_TMPDIR: Optional[str] = None


def _build_apo_frame(apo_cif: Optional[Path] = None, apo_ref_lig: Optional[Path] = None) -> F.ApoFrame:
    """Instantiate `ApoFrame` cleanly whether or not it accepts path overrides."""
    sig = inspect.signature(F.ApoFrame.__init__)
    kwargs: Dict[str, Any] = {}
    if apo_cif is not None and "apo_cif" in sig.parameters:
        kwargs["apo_cif"] = apo_cif
    if apo_ref_lig is not None and "apo_ref_lig" in sig.parameters:
        kwargs["apo_ref_lig"] = apo_ref_lig
    return F.ApoFrame(**kwargs)


def _init_worker(
    apo_cif: Optional[str],
    apo_ref_lig: Optional[str],
    tmp_dir: Optional[str],
    enable_pb: bool,
) -> None:
    global _WORKER_APO, _WORKER_PB, _WORKER_TMPDIR
    _WORKER_APO = _build_apo_frame(
        Path(apo_cif) if apo_cif else None,
        Path(apo_ref_lig) if apo_ref_lig else None,
    )
    _WORKER_TMPDIR = tmp_dir
    if enable_pb:
        from posebusters import PoseBusters

        _WORKER_PB = PoseBusters(config="dock")
    else:
        _WORKER_PB = None


def extract_ca_flat_and_chains(cif_path: str | Path) -> Tuple[Dict[str, Tuple[str, np.ndarray]], np.ndarray]:
    """Extract per-chain (one-letter sequence, CA coords) and flat CA array from a structure."""
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    st.remove_hydrogens()
    per_chain: Dict[str, Tuple[str, np.ndarray]] = {}
    flat: List[List[float]] = []
    for ch in st[0]:
        seq: List[str] = []
        xyz: List[List[float]] = []
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            atom = res.find_atom("CA", "*")
            if atom is None:
                continue
            p = [atom.pos.x, atom.pos.y, atom.pos.z]
            flat.append(p)
            seq.append(gemmi.find_tabulated_residue(res.name).one_letter_code.upper())
            xyz.append(p)
        if seq:
            per_chain[ch.name] = ("".join(seq), np.asarray(xyz, dtype=np.float64))
    return per_chain, np.asarray(flat, dtype=np.float64)


def pose_to_apo_xyz(
    apo: F.ApoFrame,
    cif_path: str | Path,
    sdf_path: str | Path,
    ref_flat: Chem.Mol,
    n_atoms: int,
) -> np.ndarray:
    """Align a pose complex onto the canonical apo pocket frame and return ordered heavy-atom xyz."""
    per_ch, flat_ca = extract_ca_flat_and_chains(cif_path)
    sup = Chem.SDMolSupplier(str(sdf_path), removeHs=True, sanitize=False)
    mol = Chem.RemoveAllHs(sup[0])
    mol_flat = F.flat_heavy(mol)
    match = mol_flat.GetSubstructMatch(ref_flat)
    xyz_raw = F.mol_xyz(mol)[list(match)] if (match and len(match) == n_atoms) else F.mol_xyz(mol)
    lig_apo, _, _, _, _ = apo.to_apo(flat_ca, per_ch, xyz_raw)
    return np.asarray(lig_apo, dtype=np.float64)


def make_mol_with_coords(ref_mol: Chem.Mol, xyz: np.ndarray) -> Chem.Mol:
    """Clone `ref_mol` and attach a single 3D conformer from `xyz`."""
    mol = Chem.Mol(ref_mol)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def symmetry_aware_rmsd(m1: Chem.Mol, m2: Chem.Mol) -> float:
    """Compute exact symmetry-corrected heavy-atom RMSD without re-alignment."""
    try:
        return float(rdMolAlign.CalcRMS(m1, m2))
    except Exception:
        return float(rdMolAlign.CalcRMS(F.flat_heavy(m1), F.flat_heavy(m2)))


def check_posebusters_dock(
    cif_path: str | Path,
    sdf_path: str | Path,
    pb_instance: Any = None,
    tmp_dir: Optional[str] = None,
) -> Tuple[bool, str]:
    """Run PoseBusters (`config='dock'`) on a receptor mmCIF/PDB and ligand SDF."""
    if pb_instance is None:
        return True, ""
    try:
        st = gemmi.read_structure(str(cif_path))
        for model in st:
            for ch in model:
                to_del = [
                    i
                    for i, res in enumerate(ch)
                    if not gemmi.find_tabulated_residue(res.name).is_amino_acid()
                ]
                for i in reversed(to_del):
                    del ch[i]
        work_tmp = tmp_dir or tempfile.gettempdir()
        os.makedirs(work_tmp, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=work_tmp, suffix=".pdb", mode="w", delete=False) as tf:
            tf.write(st.make_pdb_string())
            prot_pdb = tf.name
        try:
            res = pb_instance.bust(mol_pred=str(sdf_path), mol_true=None, mol_cond=prot_pdb)
            bool_cols = [c for c in res.columns if res[c].dtype == bool or str(res[c].dtype) == "bool"]
            row = res[bool_cols].iloc[0]
            failed = sorted(row.index[~row].tolist())
            return (len(failed) == 0), ";".join(failed)
        finally:
            try:
                os.unlink(prot_pdb)
            except OSError:
                pass
    except Exception as exc:
        return False, f"err:{type(exc).__name__}:{exc}"


def greedy_clusters(dist_mat: np.ndarray, scores: np.ndarray, radius: float = 1.50) -> List[List[int]]:
    """Greedy score-ordered clustering under heavy-atom RMSD threshold `radius` (A)."""
    order = list(np.argsort(-scores))
    assigned: set[int] = set()
    clusters: List[List[int]] = []
    for seed in order:
        if seed in assigned:
            continue
        cluster = [j for j in order if j not in assigned and dist_mat[seed, j] < radius]
        for j in cluster:
            assigned.add(j)
        clusters.append(cluster)
    return clusters


def cluster_medoid(dist_mat: np.ndarray, cluster: Sequence[int]) -> int:
    """Return index of the member minimizing total RMSD to all other members in `cluster`."""
    if len(cluster) == 1:
        return int(cluster[0])
    sub = dist_mat[np.ix_(cluster, cluster)]
    return int(cluster[int(np.argmin(sub.sum(axis=1)))])


def select_cross_family_medoid(
    family_xyzs: Dict[str, np.ndarray],
    ref_mol: Chem.Mol,
    radius: float = 1.50,
) -> Dict[str, Any]:
    """Cluster per-family medoids in apo frame and pick the largest-consensus cross-family medoid."""
    names = [k for k, v in family_xyzs.items() if v is not None]
    n_fam = len(names)
    if n_fam == 0:
        return {"medoid_family": "", "cluster_size": 0, "n_families": 0, "clusters": []}
    mols = [make_mol_with_coords(ref_mol, family_xyzs[k]) for k in names]
    dist_mat = np.zeros((n_fam, n_fam), dtype=np.float64)
    for i in range(n_fam):
        for j in range(i + 1, n_fam):
            dist_mat[i, j] = dist_mat[j, i] = symmetry_aware_rmsd(mols[i], mols[j])

    neighbor_counts = (dist_mat < radius).sum(axis=1).astype(np.float64)
    clusters = greedy_clusters(dist_mat, neighbor_counts, radius=radius)
    clusters.sort(key=lambda cl: (-len(cl), float(dist_mat[np.ix_(cl, cl)].mean())))
    best_cl = clusters[0]
    med_idx = cluster_medoid(dist_mat, best_cl)
    return {
        "medoid_family": names[med_idx],
        "cluster_size": len(best_cl),
        "cluster_members": [names[i] for i in best_cl],
        "n_families": n_fam,
        "clusters": [[names[i] for i in cl] for cl in clusters],
    }


def _find_extra_family_pose(search_dirs: Sequence[Path], target_id: str, arm_subdir: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """Locate a representative `(cif, sdf)` pair for an auxiliary family directory."""
    for base in search_dirs:
        tdir = base / target_id
        if not tdir.is_dir():
            continue
        sub: Optional[Path] = None
        if arm_subdir:
            cand = tdir / arm_subdir
            if cand.is_dir():
                sub = cand
        else:
            for cand in sorted(tdir.iterdir()):
                if cand.is_dir():
                    sub = cand
                    break
        if sub is None:
            continue
        cifs = [c for c in sorted(sub.glob("*.cif")) if "cluster_l1avg" not in c.name]
        sdfs = [s for s in sorted(sub.glob("*.sdf")) if "cluster_l1avg" not in s.name]
        if cifs and sdfs:
            return str(cifs[0]), str(sdfs[0])
    return None


def process_one_target(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Align candidate poses for one target, extract medoids, and compute discordance flags."""
    assert _WORKER_APO is not None, "Worker ApoFrame was not initialized."
    tid = str(task["target_id"])
    done_data = json.loads(Path(task["done_json"]).read_text())
    smi = str(done_data["smiles"])
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
    ref_flat = F.flat_heavy(ref_mol)
    n_atoms = ref_mol.GetNumAtoms()

    cluster_radius = float(task["cluster_radius"])
    discordance_rmsd = float(task["discordance_rmsd"])
    conf_thresh = float(task["confidence_threshold"])

    poses = done_data["poses"]
    n_poses = len(poses)
    apo_xyzs: List[np.ndarray] = []
    apo_mols: List[Chem.Mol] = []
    iptms = np.zeros(n_poses, dtype=np.float64)
    iptm_bls = np.zeros(n_poses, dtype=np.float64)
    iptm_als = np.zeros(n_poses, dtype=np.float64)
    plddt_ligs = np.zeros(n_poses, dtype=np.float64)
    n_nan = 0

    for i, pose in enumerate(poses):
        sdf_key = "sdf_heavy" if "sdf_heavy" in pose else "sdf"
        xyz = pose_to_apo_xyz(_WORKER_APO, pose["cif"], pose[sdf_key], ref_flat, n_atoms)
        if not np.all(np.isfinite(xyz)):
            n_nan += 1
        apo_xyzs.append(xyz)
        apo_mols.append(make_mol_with_coords(ref_mol, xyz))
        iptms[i] = float(pose["iptm"]) if pose.get("iptm") is not None else 0.0
        iptm_bls[i] = float(pose["iptm_BL"]) if pose.get("iptm_BL") is not None else 0.0
        iptm_als[i] = float(pose["iptm_AL"]) if pose.get("iptm_AL") is not None else 0.0
        plddt_ligs[i] = float(pose["plddt_lig"]) if pose.get("plddt_lig") is not None else 0.0

    dist_mat = np.zeros((n_poses, n_poses), dtype=np.float64)
    for i in range(n_poses):
        for j in range(i + 1, n_poses):
            dist_mat[i, j] = dist_mat[j, i] = symmetry_aware_rmsd(apo_mols[i], apo_mols[j])

    clusters = greedy_clusters(dist_mat, iptms, radius=cluster_radius)
    cl_meds = [cluster_medoid(dist_mat, cl) for cl in clusters]
    cl_max_iptm = [float(iptms[cl].max()) for cl in clusters]

    top1_idx = int(np.argmax(iptms))
    clmed_idx = cl_meds[0]
    top5_idx = list(np.argsort(-iptms)[: min(5, n_poses)])
    top5med_idx = cluster_medoid(dist_mat, top5_idx)

    top1_iptm = float(iptms[top1_idx])
    runner_iptm = cl_max_iptm[1] if len(clusters) > 1 else float("nan")
    iptm_margin = (top1_iptm - runner_iptm) if len(clusters) > 1 else float("nan")
    runner_cl_idx = cl_meds[1] if len(clusters) > 1 else -1

    pb_cache: Dict[int, Tuple[bool, str]] = {}
    check_indices = list(range(n_poses)) if task["pb_all"] else sorted({top1_idx, clmed_idx, top5med_idx})
    for idx in check_indices:
        sdf_key = "sdf_heavy" if "sdf_heavy" in poses[idx] else "sdf"
        pb_cache[idx] = check_posebusters_dock(
            poses[idx]["cif"],
            poses[idx][sdf_key],
            pb_instance=_WORKER_PB,
            tmp_dir=_WORKER_TMPDIR,
        )

    pb_top1_ok, pb_top1_fail = pb_cache[top1_idx]
    pb_clmed_ok, _ = pb_cache[clmed_idx]
    pb_all_pass = int(sum(1 for ok, _ in pb_cache.values() if ok))
    pb_all_total = len(pb_cache)

    # Baseline comparison (if baseline apo coordinates were supplied)
    baseline_xyz = task.get("baseline_xyz")
    d_top1_base = float("nan")
    d_clmed_base = float("nan")
    d_top5med_base = float("nan")
    min_d_base = float("nan")
    n_near_base = 0
    max_iptm_near_base = float("nan")
    iptm_gap_vs_base = float("nan")
    base_mol: Optional[Chem.Mol] = None

    if baseline_xyz is not None:
        base_mol = make_mol_with_coords(ref_mol, np.asarray(baseline_xyz, dtype=np.float64))
        ds_base = np.array([symmetry_aware_rmsd(apo_mols[i], base_mol) for i in range(n_poses)], dtype=np.float64)
        d_top1_base = float(ds_base[top1_idx])
        d_clmed_base = float(ds_base[clmed_idx])
        d_top5med_base = float(ds_base[top5med_idx])
        min_d_base = float(ds_base.min())
        near_base = ds_base < discordance_rmsd
        n_near_base = int(near_base.sum())
        max_iptm_near_base = float(iptms[near_base].max()) if near_base.any() else float("nan")
        iptm_gap_vs_base = (
            top1_iptm - max_iptm_near_base if np.isfinite(max_iptm_near_base) else float("nan")
        )

    # Cross-family medoid comparisons
    fams_apo: Dict[str, Optional[np.ndarray]] = dict(task.get("fams_apo") or {})
    aux_saved: Dict[str, np.ndarray] = {}
    for fam_name, spec in (task.get("extra_family_dirs") or {}).items():
        found = _find_extra_family_pose(
            [Path(p) for p in spec["dirs"]],
            tid,
            arm_subdir=spec.get("arm_subdir"),
        )
        if found is None:
            continue
        try:
            fxyz = pose_to_apo_xyz(_WORKER_APO, found[0], found[1], ref_flat, n_atoms)
            fams_apo[fam_name] = fxyz
            aux_saved[fam_name] = fxyz
        except Exception:
            continue

    d_top1_fams: Dict[str, float] = {}
    d_base_fams: Dict[str, float] = {}
    for fam_name, fxyz in fams_apo.items():
        if fxyz is None:
            continue
        fmol = make_mol_with_coords(ref_mol, np.asarray(fxyz, dtype=np.float64))
        d_top1_fams[fam_name] = symmetry_aware_rmsd(apo_mols[top1_idx], fmol)
        if base_mol is not None:
            d_base_fams[fam_name] = symmetry_aware_rmsd(base_mol, fmol)

    # Cross-family consensus medoid including this pool's cluster medoid
    all_fam_meds: Dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64) for k, v in fams_apo.items() if v is not None
    }
    all_fam_meds["query_clmed"] = apo_xyzs[clmed_idx]
    cross_fam = select_cross_family_medoid(all_fam_meds, ref_mol, radius=cluster_radius)

    competing_fams = [fn for fn, dval in d_base_fams.items() if dval >= discordance_rmsd]
    corrob_fams = sorted(fn for fn in competing_fams if d_top1_fams.get(fn, 99.0) < discordance_rmsd)

    best_fam = min(d_top1_fams, key=lambda k: d_top1_fams[k]) if d_top1_fams else ""
    best_fam_d = d_top1_fams[best_fam] if best_fam else float("nan")
    best_comp_fam = min(competing_fams, key=lambda k: d_top1_fams[k]) if competing_fams else ""
    best_comp_d = d_top1_fams[best_comp_fam] if best_comp_fam else float("nan")

    sharp_disagree = bool(np.isfinite(d_top1_base) and d_top1_base >= discordance_rmsd)
    needs_adjudication = bool(
        sharp_disagree and (top1_iptm >= conf_thresh or len(corrob_fams) >= 1)
    )

    sdf_key_top1 = "sdf_heavy" if "sdf_heavy" in poses[top1_idx] else "sdf"
    row: Dict[str, Any] = {
        "target_id": tid,
        "n_poses": n_poses,
        "n_nan": n_nan,
        "wall_s": done_data.get("wall_s", float("nan")),
        "top1_pose_id": poses[top1_idx]["pose_id"],
        "top1_arm": poses[top1_idx].get("arm", ""),
        "top1_cif": poses[top1_idx]["cif"],
        "top1_sdf": poses[top1_idx][sdf_key_top1],
        "top1_iptm": round(top1_iptm, 4),
        "top1_iptm_BL": round(float(iptm_bls[top1_idx]), 4),
        "top1_iptm_AL": round(float(iptm_als[top1_idx]), 4),
        "top1_plddt_lig": round(float(plddt_ligs[top1_idx]), 4),
        "top1_pb": pb_top1_ok,
        "top1_pb_fail": pb_top1_fail,
        "clmed_pose_id": poses[clmed_idx]["pose_id"],
        "clmed_iptm": round(float(iptms[clmed_idx]), 4),
        "clmed_pb": pb_clmed_ok,
        "top5med_pose_id": poses[top5med_idx]["pose_id"],
        "pb_checked_pass": pb_all_pass,
        "pb_checked_total": pb_all_total,
        "n_clusters": len(clusters),
        "top1_cluster_size": len(clusters[0]),
        "top1_cluster_frac": round(len(clusters[0]) / max(n_poses, 1), 3),
        "runner_iptm": round(runner_iptm, 4) if np.isfinite(runner_iptm) else float("nan"),
        "iptm_margin": round(iptm_margin, 4) if np.isfinite(iptm_margin) else float("nan"),
        "d_top1_baseline": round(d_top1_base, 3) if np.isfinite(d_top1_base) else float("nan"),
        "d_clmed_baseline": round(d_clmed_base, 3) if np.isfinite(d_clmed_base) else float("nan"),
        "d_top5med_baseline": round(d_top5med_base, 3) if np.isfinite(d_top5med_base) else float("nan"),
        "min_d_baseline": round(min_d_base, 3) if np.isfinite(min_d_base) else float("nan"),
        "n_near_baseline": n_near_base,
        "max_iptm_near_baseline": (
            round(max_iptm_near_base, 4) if np.isfinite(max_iptm_near_base) else float("nan")
        ),
        "iptm_gap_vs_baseline": (
            round(iptm_gap_vs_base, 4) if np.isfinite(iptm_gap_vs_base) else float("nan")
        ),
        "sharp_discordance": sharp_disagree,
        "needs_adjudication": needs_adjudication,
        "n_corrob_families": len(corrob_fams),
        "corrob_families": ",".join(corrob_fams),
        "best_match_family": best_fam,
        "best_match_d": round(best_fam_d, 3) if np.isfinite(best_fam_d) else float("nan"),
        "best_competing_family": best_comp_fam,
        "best_competing_d": round(best_comp_d, 3) if np.isfinite(best_comp_d) else float("nan"),
        "cross_family_medoid": cross_fam["medoid_family"],
        "cross_family_cluster_size": cross_fam["cluster_size"],
    }
    for fam_name, dval in sorted(d_top1_fams.items()):
        row[f"d_top1_{fam_name}"] = round(dval, 3)

    apo_bundle = {
        "target_id": tid,
        "top1_idx": top1_idx,
        "clmed_idx": clmed_idx,
        "top5med_idx": top5med_idx,
        "runner_cl_idx": runner_cl_idx,
        "clusters": clusters,
        "cl_meds": cl_meds,
        "cl_max_iptm": cl_max_iptm,
        "iptms": iptms,
        "iptm_BLs": iptm_bls,
        "plddt_ligs": plddt_ligs,
        "pose_ids": [p["pose_id"] for p in poses],
        "cifs": [p["cif"] for p in poses],
        "sdfs": [p["sdf_heavy" if "sdf_heavy" in p else "sdf"] for p in poses],
        "apo_xyz": np.stack(apo_xyzs, axis=0).astype(np.float32),
        "aux_families_apo": {k: v.astype(np.float32) for k, v in aux_saved.items()},
        "cross_family_medoid": cross_fam,
    }
    return row, apo_bundle


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Cluster candidate poses in apo frame, extract medoids, and flag discordant targets."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML/JSON repository config.")
    ap.add_argument("--input-dir", type=Path, required=True, help="Directory of per-target done JSON files.")
    ap.add_argument("--out-csv", type=Path, required=True, help="Output CSV with basin and discordance metrics.")
    ap.add_argument("--out-pkl", type=Path, default=None, help="Optional output pickle of apo-aligned basins.")
    ap.add_argument("--stratification-csv", type=Path, default=None, help="Optional metadata CSV to merge on target_id.")
    ap.add_argument("--baseline-cache", type=Path, default=None, help="Optional pickle mapping target_id -> apo xyz.")
    ap.add_argument("--family-cache", type=Path, default=None, help="Optional pickle of per-family apo medoid coords.")
    ap.add_argument("--family-cache-key", type=str, default=None, help="Optional top-level key inside --family-cache.")
    ap.add_argument("--apo-cif", type=Path, default=None, help="Canonical apo receptor mmCIF path.")
    ap.add_argument("--apo-ref-lig", type=Path, default=None, help="Canonical apo reference ligand SDF path.")
    ap.add_argument("--cluster-radius", type=float, default=1.50, help="Heavy-atom RMSD clustering radius (A).")
    ap.add_argument("--discordance-rmsd", type=float, default=1.50, help="RMSD threshold flagging discordance (A).")
    ap.add_argument("--confidence-threshold", type=float, default=0.96, help="High-confidence ipTM threshold.")
    ap.add_argument("--workers", type=int, default=8, help="Number of CPU worker processes.")
    ap.add_argument("--pb-all", action="store_true", help="Run PoseBusters on every pose instead of medoids only.")
    ap.add_argument("--skip-pb", action="store_true", help="Skip PoseBusters geometry checks.")
    ap.add_argument("--tmp-dir", type=Path, default=None, help="Temporary directory for PoseBusters scratch PDBs.")
    return ap.parse_args()


def _opt_path(cfg: Dict[str, Any], *keys: str) -> Optional[Path]:
    try:
        return resolve_path(cfg, *keys)
    except KeyError:
        return None


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    apo_cif = args.apo_cif or _opt_path(cfg, "paths", "apo_cif")
    apo_ref_lig = args.apo_ref_lig or _opt_path(cfg, "paths", "apo_ref_lig")
    tmp_dir = str(args.tmp_dir or _opt_path(cfg, "paths", "tmp_dir") or Path(tempfile.gettempdir()))

    baseline_apo: Dict[str, np.ndarray] = {}
    if args.baseline_cache and args.baseline_cache.is_file():
        with args.baseline_cache.open("rb") as fh:
            baseline_apo = pickle.load(fh)

    family_cache_raw: Dict[str, Any] = {}
    if args.family_cache and args.family_cache.is_file():
        with args.family_cache.open("rb") as fh:
            loaded = pickle.load(fh)
        if args.family_cache_key and isinstance(loaded, dict) and args.family_cache_key in loaded:
            family_cache_raw = loaded[args.family_cache_key]
        elif isinstance(loaded, dict):
            family_cache_raw = loaded

    done_files = sorted(args.input_dir.glob("*.json"))
    print(f"[cluster_and_medoid] Found {len(done_files)} target JSONs in {args.input_dir}", flush=True)
    if not done_files:
        return

    tasks: List[Dict[str, Any]] = []
    for df_p in done_files:
        tid = df_p.stem
        fam_entry = family_cache_raw.get(tid, {})
        fams_apo = fam_entry.get("fams_apo", fam_entry) if isinstance(fam_entry, dict) else {}
        tasks.append(
            {
                "target_id": tid,
                "done_json": str(df_p),
                "baseline_xyz": baseline_apo.get(tid),
                "fams_apo": fams_apo,
                "cluster_radius": args.cluster_radius,
                "discordance_rmsd": args.discordance_rmsd,
                "confidence_threshold": args.confidence_threshold,
                "pb_all": bool(args.pb_all),
            }
        )

    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    apo_bundles: Dict[str, Dict[str, Any]] = {}

    if args.workers <= 1:
        _init_worker(
            str(apo_cif) if apo_cif else None,
            str(apo_ref_lig) if apo_ref_lig else None,
            tmp_dir,
            not args.skip_pb,
        )
        for tk in tasks:
            row, bundle = process_one_target(tk)
            rows.append(row)
            apo_bundles[row["target_id"]] = bundle
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(
                str(apo_cif) if apo_cif else None,
                str(apo_ref_lig) if apo_ref_lig else None,
                tmp_dir,
                not args.skip_pb,
            ),
        ) as ex:
            for row, bundle in ex.map(process_one_target, tasks, chunksize=4):
                rows.append(row)
                apo_bundles[row["target_id"]] = bundle

    res_df = pd.DataFrame(rows)
    if args.stratification_csv and args.stratification_csv.is_file():
        strat = pd.read_csv(args.stratification_csv)
        res_df = strat.merge(res_df, on="target_id", how="inner")

    sort_cols = [c for c in ("tier_rank", "d_top1_baseline") if c in res_df.columns]
    if sort_cols:
        asc = [True if c == "tier_rank" else False for c in sort_cols]
        res_df = res_df.sort_values(sort_cols, ascending=asc).reset_index(drop=True)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(args.out_csv, index=False)

    if args.out_pkl is not None:
        args.out_pkl.parent.mkdir(parents=True, exist_ok=True)
        with args.out_pkl.open("wb") as fh:
            pickle.dump(apo_bundles, fh)

    elapsed = time.perf_counter() - t0
    n_disc = int(res_df["sharp_discordance"].sum())
    n_adj = int(res_df["needs_adjudication"].sum())
    print(
        f"[cluster_and_medoid] Processed {len(res_df)} targets in {elapsed:.1f}s -> {args.out_csv}\n"
        f"  NaN coords: {int(res_df['n_nan'].sum())} | Top-1 PB: {int(res_df['top1_pb'].sum())}/{len(res_df)} | "
        f"Discordant (>= {args.discordance_rmsd:.2f} A): {n_disc} | Flagged for adjudication: {n_adj}",
        flush=True,
    )


if __name__ == "__main__":
    main()
