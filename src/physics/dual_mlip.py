#!/usr/bin/env python3
"""Zero-Parameter Solvated Dual-MLIP Pairwise Basin Rescoring (Orb-v3-omol + SO3LR + OpenMM GBn2).

Evaluates competing ligand poses (`base` vs `alt`) on matched ACE/NME-capped pockets:
  - `prep` / `openmm_gbn2`: Delegates to anti-drift `src.physics.prep_gbn2`.
  - `orbmol`: Orb-v3-conservative-omol (PyTorch, 83 elements incl. Br/I/B) tethered LBFGS
    relaxation + anti-proton-transfer covalent X-H wall + unconstrained single-point
    dE = E(complex) - E(receptor) - E(ligand).
  - `so3lr`: SO3LR (JAX, `{H,C,N,O,F,P,S,Cl}`) tethered LBFGS relaxation + X-H wall +
    single-point dE = E(complex) - E(receptor) - E(ligand).
  - `aggregate`: Merges OpenMM GBn2 + Orb-v3-omol + SO3LR outputs, evaluates anti-artifact
    guards (vacuum explosion, extreme solvation shift, proton transfer, Trp50 rotamer match),
    and writes a summary CSV with consensus physics verdicts.
  - `all`: Dispatches `openmm_gbn2` -> `orbmol` -> `so3lr` -> `aggregate` sequentially using
    `OPENMM_PYTHON`, `ORBMOL_PYTHON`, and `SO3LR_PYTHON` environment variables.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENMM_CPU_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.common.config import load_config, resolve_path
from src.physics.prep_gbn2 import atomic_write_json, run_prep_gbn2

EV_TO_KCAL = 23.06054783
KCAL_TO_EV = 1.0 / EV_TO_KCAL

# Default anti-artifact guard thresholds (kcal/mol)
VACUUM_EXPLOSION_STRICT_KCAL = 20.0
VACUUM_EXPLOSION_HARD_KCAL = 30.0
GBN2_EXTREME_SHIFT_KCAL = 60.0
PROTON_TRANSFER_BOND_CUTOFF_A = 1.30


# ==============================================================================
# Tethered Relaxation & Anti-Proton-Transfer Constraint
# ==============================================================================

def make_tether_and_xh_constraint(
    fixed_idx: np.ndarray,
    tether_idx: np.ndarray,
    ref_pos: np.ndarray,
    k_tether_eVA2: float,
    xh_bonds: np.ndarray,
    d_xh_max: float = 1.18,
    k_xh_eVA2: float = 20.0,
) -> Any:
    """ASE constraint freezing backbone/caps, tethering heavy atoms, and bounding covalent X-H lengths."""
    class TetherAndXHWall:
        def __init__(self) -> None:
            self.fixed = np.asarray(fixed_idx, dtype=np.int64)
            self.tether = np.asarray(tether_idx, dtype=np.int64)
            self.ref = np.asarray(ref_pos, dtype=np.float64).copy()
            self.k_t = float(k_tether_eVA2)
            self.xh = np.asarray(xh_bonds, dtype=np.int64)
            self.d_max = float(d_xh_max)
            self.k_xh = float(k_xh_eVA2)

        def adjust_positions(self, atoms: Any, newpositions: np.ndarray) -> None:
            if len(self.fixed) > 0:
                newpositions[self.fixed] = self.ref[self.fixed]

        def adjust_forces(self, atoms: Any, forces: np.ndarray) -> None:
            pos = atoms.get_positions()
            if len(self.tether) > 0 and self.k_t > 0.0:
                disp = pos[self.tether] - self.ref[self.tether]
                forces[self.tether] -= self.k_t * disp
            if len(self.xh) > 0 and self.k_xh > 0.0:
                vec = pos[self.xh[:, 1]] - pos[self.xh[:, 0]]
                dist = np.linalg.norm(vec, axis=1)
                over = dist > self.d_max
                if np.any(over):
                    d_o = dist[over]
                    u_o = vec[over] / np.maximum(d_o[:, None], 1e-8)
                    f_mag = self.k_xh * (d_o - self.d_max)
                    f_vec = f_mag[:, None] * u_o
                    np.add.at(forces, self.xh[over, 1], -f_vec)
                    np.add.at(forces, self.xh[over, 0], +f_vec)
            if len(self.fixed) > 0:
                forces[self.fixed] = 0.0

        def adjust_potential_energy(self, atoms: Any) -> float:
            pos = atoms.get_positions()
            e_add = 0.0
            if len(self.tether) > 0 and self.k_t > 0.0:
                disp = pos[self.tether] - self.ref[self.tether]
                e_add += 0.5 * self.k_t * float(np.sum(disp * disp))
            if len(self.xh) > 0 and self.k_xh > 0.0:
                vec = pos[self.xh[:, 1]] - pos[self.xh[:, 0]]
                dist = np.linalg.norm(vec, axis=1)
                over = dist > self.d_max
                if np.any(over):
                    diff = dist[over] - self.d_max
                    e_add += 0.5 * self.k_xh * float(np.sum(diff * diff))
            return e_add

        def get_removed_dof(self, atoms: Any) -> int:
            return 3 * len(self.fixed)

        def copy(self) -> Any:
            return TetherAndXHWall()

    return TetherAndXHWall()


def score_one_pose_mlip(
    engine: str,
    calc: Any,
    prot_syms: List[str],
    prot_xyz: np.ndarray,
    prot_is_bb: np.ndarray,
    prot_xh: np.ndarray,
    lig_syms: List[str],
    lig_xyz: np.ndarray,
    lig_xh: np.ndarray,
    q_prot: int,
    q_lig: int,
    relax_steps: int = 40,
    fmax: float = 0.05,
    tether_k_kcal: float = 5.0,
) -> Dict[str, Any]:
    """Run raw single-point -> tethered LBFGS relaxation -> clean unconstrained single-point."""
    from ase import Atoms
    from ase.optimize import LBFGS

    t0 = time.perf_counter()
    n_prot = len(prot_syms)
    syms = prot_syms + lig_syms
    xyz0 = np.vstack([prot_xyz, lig_xyz]).astype(np.float64)
    q_cpx = int(q_prot + q_lig)

    def _reset_if_so3lr(n_atoms_next: int) -> None:
        if engine == "so3lr":
            prev_n = getattr(calc, "_last_n_atoms", None)
            if prev_n != n_atoms_next:
                calc.spatial_partitioning = None
                calc.neighbors = None
                calc._last_n_atoms = n_atoms_next

    def _make_atoms(s_list: List[str], pos: np.ndarray, q: int) -> Atoms:
        _reset_if_so3lr(len(s_list))
        at = Atoms(symbols=s_list, positions=pos.copy())
        at.info["charge"] = int(q)
        at.info["spin"] = 1
        at.info["multiplicity"] = 1
        at.calc = calc
        return at

    # 1. Raw single-point energies
    cpx_raw = _make_atoms(syms, xyz0, q_cpx)
    e_cpx_raw = float(cpx_raw.get_potential_energy())
    f_cpx_raw = np.asarray(cpx_raw.get_forces(), dtype=np.float64)
    max_f_raw_all = float(np.linalg.norm(f_cpx_raw, axis=1).max())
    max_f_raw_lig = float(np.linalg.norm(f_cpx_raw[n_prot:], axis=1).max())

    pkt_raw = _make_atoms(prot_syms, prot_xyz, q_prot)
    e_pkt_raw = float(pkt_raw.get_potential_energy())
    lig_raw = _make_atoms(lig_syms, lig_xyz, q_lig)
    e_lig_raw = float(lig_raw.get_potential_energy())
    de_raw_eV = e_cpx_raw - e_pkt_raw - e_lig_raw

    # 2. Short tethered LBFGS relaxation (backbone+caps frozen, sidechains+ligand tethered, X-H upper wall)
    is_heavy = np.array([s != "H" for s in syms], dtype=bool)
    fixed_mask = np.zeros(len(syms), dtype=bool)
    fixed_mask[:n_prot] = prot_is_bb & is_heavy[:n_prot]
    tether_mask = is_heavy & (~fixed_mask)

    fixed_idx = np.where(fixed_mask)[0]
    tether_idx = np.where(tether_mask)[0]
    all_xh = (
        np.vstack([prot_xh, lig_xh + n_prot])
        if (len(prot_xh) and len(lig_xh))
        else (prot_xh if len(prot_xh) else (lig_xh + n_prot))
    )

    t_rel0 = time.perf_counter()
    if relax_steps > 0:
        cpx_rel = _make_atoms(syms, xyz0, q_cpx)
        cons = make_tether_and_xh_constraint(
            fixed_idx=fixed_idx,
            tether_idx=tether_idx,
            ref_pos=xyz0,
            k_tether_eVA2=float(tether_k_kcal) * KCAL_TO_EV,
            xh_bonds=all_xh,
            d_xh_max=1.18,
            k_xh_eVA2=20.0,
        )
        cpx_rel.set_constraint(cons)
        opt = LBFGS(cpx_rel, maxstep=0.10, logfile=None)
        opt.run(fmax=float(fmax), steps=int(relax_steps))
        n_steps = int(opt.nsteps)
        pos_rel = np.asarray(cpx_rel.get_positions(), dtype=np.float64)
    else:
        n_steps = 0
        pos_rel = xyz0.copy()
    t_rel = time.perf_counter() - t_rel0

    bb_shift = float(np.linalg.norm(pos_rel[fixed_idx] - xyz0[fixed_idx], axis=1).max()) if len(fixed_idx) else 0.0
    assert bb_shift < 1e-6, f"Frozen backbone/cap atom shifted by {bb_shift:.6f} A"
    lig_heavy_idx = [n_prot + i for i, s in enumerate(lig_syms) if s != "H"]
    lig_heavy_rmsd = float(np.sqrt(np.mean(np.sum((pos_rel[lig_heavy_idx] - xyz0[lig_heavy_idx]) ** 2, axis=1))))
    lig_heavy_max = float(np.linalg.norm(pos_rel[lig_heavy_idx] - xyz0[lig_heavy_idx], axis=1).max())

    # Audit covalent X-H bonds for vacuum proton transfer
    d_xh_prot = np.linalg.norm(pos_rel[prot_xh[:, 0]] - pos_rel[prot_xh[:, 1]], axis=1) if len(prot_xh) else np.array([0.0])
    lig_xh_g = lig_xh + n_prot
    d_xh_lig = np.linalg.norm(pos_rel[lig_xh_g[:, 0]] - pos_rel[lig_xh_g[:, 1]], axis=1) if len(lig_xh) else np.array([0.0])
    n_pt = int(np.sum(d_xh_prot > PROTON_TRANSFER_BOND_CUTOFF_A) + np.sum(d_xh_lig > PROTON_TRANSFER_BOND_CUTOFF_A))

    # 3. Clean unconstrained single-point energies on relaxed geometry
    cpx_sp = _make_atoms(syms, pos_rel, q_cpx)
    e_cpx_rel = float(cpx_sp.get_potential_energy())
    f_cpx_rel = np.asarray(cpx_sp.get_forces(), dtype=np.float64)
    max_f_rel_all = float(np.linalg.norm(f_cpx_rel, axis=1).max())
    max_f_rel_lig = float(np.linalg.norm(f_cpx_rel[n_prot:], axis=1).max())

    pkt_sp = _make_atoms(prot_syms, pos_rel[:n_prot], q_prot)
    e_pkt_rel = float(pkt_sp.get_potential_energy())
    lig_sp = _make_atoms(lig_syms, pos_rel[n_prot:], q_lig)
    e_lig_rel = float(lig_sp.get_potential_energy())
    de_rel_eV = e_cpx_rel - e_pkt_rel - e_lig_rel

    return {
        "E_cpx_raw_eV": round(e_cpx_raw, 6),
        "E_pkt_raw_eV": round(e_pkt_raw, 6),
        "E_lig_raw_eV": round(e_lig_raw, 6),
        "dE_raw_kcal": round(de_raw_eV * EV_TO_KCAL, 4),
        "E_cpx_rel_eV": round(e_cpx_rel, 6),
        "E_pkt_rel_eV": round(e_pkt_rel, 6),
        "E_lig_rel_eV": round(e_lig_rel, 6),
        "dE_rel_kcal": round(de_rel_eV * EV_TO_KCAL, 4),
        "relax_steps": n_steps,
        "lig_heavy_rmsd_A": round(lig_heavy_rmsd, 4),
        "lig_heavy_max_shift_A": round(lig_heavy_max, 4),
        "max_dXH_prot_A": round(float(d_xh_prot.max()), 4),
        "max_dXH_lig_A": round(float(d_xh_lig.max()), 4),
        "n_proton_transfer": n_pt,
        "max_force_raw_all_eVA": round(max_f_raw_all, 3),
        "max_force_raw_lig_eVA": round(max_f_raw_lig, 3),
        "max_force_rel_all_eVA": round(max_f_rel_all, 3),
        "max_force_rel_lig_eVA": round(max_f_rel_lig, 3),
        "timing_relax_s": round(t_rel, 2),
        "timing_total_s": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# Anti-Artifact Guards & Consensus Verdict Classification
# ==============================================================================

def evaluate_anti_artifact_guards(
    ddE_orb_rel: float,
    ddG_orb_solv_rel: float,
    orb_pt: int,
    ddG_gbn2: float,
    so3_ok: bool,
    ddE_so3_rel: Optional[float] = None,
    ddG_so3_solv_rel: Optional[float] = None,
    so3_pt: int = 0,
    trp50_rotamer_matched: bool = True,
    vac_strict_kcal: float = VACUUM_EXPLOSION_STRICT_KCAL,
    vac_hard_kcal: float = VACUUM_EXPLOSION_HARD_KCAL,
    gbn2_max_kcal: float = GBN2_EXTREME_SHIFT_KCAL,
) -> Dict[str, Any]:
    """Evaluate Dual-MLIP anti-artifact guards and issue a consensus physics verdict.

    Guards:
      1. Vacuum explosion guard: ddE_rel < 20.0 (strict) and < 30.0 (hard) kcal/mol.
      2. Extreme solvation shift guard: |ddG_gbn2| < 60.0 kcal/mol.
      3. Proton transfer guard: n_proton_transfer == 0 across base and alt.
      4. Receptor Trp50 rotamer consistency flag.
    """
    so3_vac = float(ddE_so3_rel) if (so3_ok and ddE_so3_rel is not None and np.isfinite(ddE_so3_rel)) else 0.0
    vac_strict_ok = (ddE_orb_rel < vac_strict_kcal) and ((not so3_ok) or (so3_vac < vac_strict_kcal))
    vac_hard_ok = (ddE_orb_rel < vac_hard_kcal) and ((not so3_ok) or (so3_vac < vac_hard_kcal))
    gbn2_ok = abs(ddG_gbn2) < gbn2_max_kcal
    pt_ok = (orb_pt == 0) and ((not so3_ok) or (so3_pt == 0))

    flags: List[str] = []
    if not vac_hard_ok:
        flags.append(f"vacuum_explosion(orb={ddE_orb_rel:+.1f},so3={so3_vac:+.1f})")
    elif not vac_strict_ok:
        flags.append(f"vacuum_warn_20_30(orb={ddE_orb_rel:+.1f},so3={so3_vac:+.1f})")
    if not gbn2_ok:
        flags.append(f"extreme_gbn2_shift({ddG_gbn2:+.1f})")
    if not pt_ok:
        flags.append(f"proton_transfer(orb={orb_pt},so3={so3_pt})")
    if not trp50_rotamer_matched:
        flags.append("trp50_rotamer_mismatch")

    hard_artifact = (not vac_hard_ok) or (not gbn2_ok) or (not pt_ok)
    if hard_artifact:
        verdict = "VETO_ARTIFACT"
    elif so3_ok and ddG_so3_solv_rel is not None and np.isfinite(ddG_so3_solv_rel):
        if ddG_orb_solv_rel < 0.0 and ddG_so3_solv_rel < 0.0:
            verdict = "UNANIMOUS_STRONG" if (ddG_orb_solv_rel <= -1.0 and ddG_so3_solv_rel <= -1.0) else "UNANIMOUS_FAVOR"
        elif ddG_so3_solv_rel < 0.0 and ddG_orb_solv_rel >= 0.0:
            verdict = "SO3LR_ONLY_FAVOR"
        elif ddG_orb_solv_rel < 0.0 and ddG_so3_solv_rel >= 0.0:
            verdict = "SPLIT_ORBMOL_ONLY"
        elif ddG_orb_solv_rel > 15.0 and ddG_so3_solv_rel > 15.0:
            verdict = "REJECT_CLASH"
        else:
            verdict = "REJECT"
    else:
        verdict = "ORBMOL_ONLY_FAVOR" if ddG_orb_solv_rel < 0.0 else "REJECT"

    return {
        "vac_guard_strict_ok": bool(vac_strict_ok),
        "vac_guard_hard_ok": bool(vac_hard_ok),
        "gbn2_guard_ok": bool(gbn2_ok),
        "proton_transfer_guard_ok": bool(pt_ok),
        "trp50_rotamer_matched": bool(trp50_rotamer_matched),
        "all_hard_guards_pass": bool(not hard_artifact),
        "artifact_flags": ";".join(flags),
        "physics_verdict": verdict,
    }


# ==============================================================================
# MLIP Engine Runner (`orbmol` / `so3lr`) & Aggregator
# ==============================================================================

def run_mlip_engine(args: argparse.Namespace) -> None:
    """Run SO3LR or Orb-v3-conservative-omol scoring over prepped pocket pairs."""
    engine = str(args.engine)
    gpu_arg = str(args.gpu).strip().lower()
    use_cpu = gpu_arg in ("cpu", "")

    if use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if engine == "so3lr":
            os.environ["JAX_PLATFORMS"] = "cpu"
        device = "cpu"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_arg
        if engine == "so3lr":
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        device = "cuda:0"

    t_load0 = time.perf_counter()
    if engine == "so3lr":
        import jax
        from so3lr import So3lrCalculator

        print(
            f"[SO3LR] devices={jax.devices()} | preallocate={os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}",
            flush=True,
        )
        calc = So3lrCalculator(dtype=np.float32)
    elif engine == "orbmol":
        import torch
        from orb_models.forcefield.inference.calculator import ORBCalculator
        from orb_models.forcefield.pretrained import orb_v3_conservative_omol

        if not use_cpu:
            assert torch.cuda.is_available(), f"CUDA unavailable for --gpu {gpu_arg}"
            torch.cuda.reset_peak_memory_stats()
            free_b, tot_b = torch.cuda.mem_get_info(0)
            print(
                f"[ORBMOL] CUDA_VISIBLE_DEVICES={gpu_arg} | free={free_b / (1024**2):.0f}/{tot_b / (1024**2):.0f} MiB",
                flush=True,
            )
        model, adapter = orb_v3_conservative_omol(device=device, precision="float32-high", compile=False)
        calc = ORBCalculator(model, atoms_adapter=adapter, device=device)
    else:
        raise ValueError(f"Unsupported MLIP engine: {engine}")
    print(f"[{engine.upper()}] Loaded model in {time.perf_counter() - t_load0:.2f}s (device={device})", flush=True)

    pairs = json.loads(args.manifest.read_text())["pairs"]
    if args.target_id:
        pairs = [
            p
            for p in pairs
            if str(p.get("pair_id") or p["target_id"]) == args.target_id or p["target_id"] == args.target_id
        ]
    if args.limit > 0:
        pairs = pairs[: args.limit]

    out_dir = Path(args.out_dir)
    prep_dir = out_dir / "prep"
    eng_dir = out_dir / engine
    omm_dir = out_dir / "openmm_gbn2"
    eng_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for idx, item in enumerate(pairs, 1):
        tid = str(item.get("pair_id") or item["target_id"])
        out_json = eng_dir / f"{tid}.json"
        if out_json.is_file() and not args.overwrite:
            print(f"[{idx:2d}/{len(pairs)}] {tid:18s} SKIP (cached)", flush=True)
            continue

        npz_path = prep_dir / f"{tid}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(
                f"Missing prepped .npz for {tid}: {npz_path}. Run prep_gbn2.py or --engine openmm_gbn2 first."
            )

        d = np.load(npz_path)
        so3lr_ok = bool(d["so3lr_supported"])
        if engine == "so3lr" and not so3lr_ok:
            rec = {
                "target_id": tid,
                "engine": engine,
                "status": "skipped_unsupported_element",
                "dataset": item.get("dataset", ""),
                "label": int(item.get("label", -1)),
                "is_frag": bool(item.get("is_frag", False)),
                "butina040_series": int(item.get("butina040_series", -1)),
                "elements": item.get("elements", []),
            }
            atomic_write_json(out_json, rec)
            print(f"[{idx:2d}/{len(pairs)}] {tid:18s} SKIPPED (elements unsupported by SO3LR)", flush=True)
            continue

        prot_syms = [str(x) for x in d["prot_syms"]]
        lig_syms = [str(x) for x in d["lig_syms"]]
        prot_is_bb = d["prot_is_bb"].astype(bool)
        prot_xh = d["prot_xh_bonds"].astype(np.int32)
        lig_xh = d["lig_xh_bonds"].astype(np.int32)
        q_prot = int(d["q_prot"])
        q_lig = int(d["q_lig"])

        res_base = score_one_pose_mlip(
            engine,
            calc,
            prot_syms,
            d["prot_xyz_base"].astype(np.float64),
            prot_is_bb,
            prot_xh,
            lig_syms,
            d["lig_xyz_base"].astype(np.float64),
            lig_xh,
            q_prot,
            q_lig,
            args.relax_steps,
            args.fmax,
            args.tether_k,
        )
        res_alt = score_one_pose_mlip(
            engine,
            calc,
            prot_syms,
            d["prot_xyz_alt"].astype(np.float64),
            prot_is_bb,
            prot_xh,
            lig_syms,
            d["lig_xyz_alt"].astype(np.float64),
            lig_xh,
            q_prot,
            q_lig,
            args.relax_steps,
            args.fmax,
            args.tether_k,
        )

        peak_vram_mib = None
        if engine == "orbmol" and not use_cpu:
            import torch

            peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            torch.cuda.empty_cache()

        ddE_raw = res_alt["dE_raw_kcal"] - res_base["dE_raw_kcal"]
        ddE_rel = res_alt["dE_rel_kcal"] - res_base["dE_rel_kcal"]
        n_pt_tot = int(res_base["n_proton_transfer"]) + int(res_alt["n_proton_transfer"])

        ddG_solv_rel: Optional[float] = None
        ddG_solv_raw: Optional[float] = None
        gbn2_guard_ok: Optional[bool] = None
        omm_path = omm_dir / f"{tid}.json"
        if omm_path.is_file():
            omm_d = json.loads(omm_path.read_text())
            if omm_d.get("status") == "ok":
                ddg_gb = float(omm_d["ddG_gbn2_alt_minus_base_kcal"])
                ddG_solv_rel = round(ddE_rel + ddg_gb, 4)
                ddG_solv_raw = round(ddE_raw + ddg_gb, 4)
                gbn2_guard_ok = abs(ddg_gb) < GBN2_EXTREME_SHIFT_KCAL

        rec = {
            "target_id": tid,
            "engine": engine,
            "status": "ok",
            "device": device,
            "dataset": item.get("dataset", ""),
            "label": int(item.get("label", -1)),
            "is_frag": bool(item.get("is_frag", False)),
            "butina040_series": int(item.get("butina040_series", -1)),
            "n_prot_atoms": len(prot_syms),
            "n_lig_atoms": len(lig_syms),
            "n_total_atoms": len(prot_syms) + len(lig_syms),
            "q_prot": q_prot,
            "q_lig": q_lig,
            "q_complex": q_prot + q_lig,
            "relax_steps_cfg": int(args.relax_steps),
            "tether_k_kcal": float(args.tether_k),
            "base": res_base,
            "alt": res_alt,
            "ddE_raw_alt_minus_base_kcal": round(ddE_raw, 4),
            "ddE_rel_alt_minus_base_kcal": round(ddE_rel, 4),
            "ddG_solv_raw_alt_minus_base_kcal": ddG_solv_raw,
            "ddG_solv_rel_alt_minus_base_kcal": ddG_solv_rel,
            "vac_guard_strict_ok": bool(ddE_rel < VACUUM_EXPLOSION_STRICT_KCAL),
            "vac_guard_hard_ok": bool(ddE_rel < VACUUM_EXPLOSION_HARD_KCAL),
            "proton_transfer_guard_ok": bool(n_pt_tot == 0),
            "gbn2_guard_ok": gbn2_guard_ok,
            "peak_vram_mib": peak_vram_mib,
        }
        atomic_write_json(out_json, rec)
        vram_s = f" | vram={peak_vram_mib:.0f}MiB" if peak_vram_mib is not None else ""
        solv_s = f" | ddG_solv={ddG_solv_rel:+.2f}" if ddG_solv_rel is not None else ""
        print(
            f"[{idx:2d}/{len(pairs)}] {tid:18s} N={rec['n_total_atoms']:3d} "
            f"ddE_rel={ddE_rel:+7.2f}{solv_s} kcal | shift={res_base['lig_heavy_rmsd_A']:.2f}/{res_alt['lig_heavy_rmsd_A']:.2f}A "
            f"| PT={res_base['n_proton_transfer']}/{res_alt['n_proton_transfer']} "
            f"| t={res_base['timing_total_s'] + res_alt['timing_total_s']:.1f}s{vram_s}",
            flush=True,
        )

    print(f"[DONE {engine}] Finished {len(pairs)} pairs in {time.perf_counter() - t0:.1f}s", flush=True)


def aggregate_dual_mlip_results(manifest_path: Path, out_dir: Path, out_csv: Optional[Path] = None) -> pd.DataFrame:
    """Merge OpenMM GBn2, Orb-v3-omol, and SO3LR JSONs and evaluate anti-artifact guards."""
    pairs = json.loads(manifest_path.read_text())["pairs"]
    rows: List[Dict[str, Any]] = []

    for item in pairs:
        tid = str(item.get("pair_id") or item["target_id"])
        omm_p = out_dir / "openmm_gbn2" / f"{tid}.json"
        orb_p = out_dir / "orbmol" / f"{tid}.json"
        so3_p = out_dir / "so3lr" / f"{tid}.json"
        if not (omm_p.is_file() and orb_p.is_file()):
            continue

        omm = json.loads(omm_p.read_text())
        orb = json.loads(orb_p.read_text())
        so3 = json.loads(so3_p.read_text()) if so3_p.is_file() else None
        so3_ok = bool(so3 is not None and so3.get("status") == "ok")

        ddg_gbn2 = float(omm["ddG_gbn2_alt_minus_base_kcal"])
        ddg_mm = float(omm["ddG_mm_gbsa_alt_minus_base_kcal"])
        dde_orb_rel = float(orb["ddE_rel_alt_minus_base_kcal"])
        orb_solv_rel = float(orb["ddG_solv_rel_alt_minus_base_kcal"])
        orb_solv_raw = float(orb["ddG_solv_raw_alt_minus_base_kcal"])
        orb_pt = int(orb["base"]["n_proton_transfer"]) + int(orb["alt"]["n_proton_transfer"])

        if so3_ok and so3 is not None:
            dde_so3_rel = float(so3["ddE_rel_alt_minus_base_kcal"])
            so3_solv_rel = float(so3["ddG_solv_rel_alt_minus_base_kcal"])
            so3_solv_raw = float(so3["ddG_solv_raw_alt_minus_base_kcal"])
            so3_pt = int(so3["base"]["n_proton_transfer"]) + int(so3["alt"]["n_proton_transfer"])
        else:
            dde_so3_rel = float("nan")
            so3_solv_rel = float("nan")
            so3_solv_raw = float("nan")
            so3_pt = 0

        guards = evaluate_anti_artifact_guards(
            ddE_orb_rel=dde_orb_rel,
            ddG_orb_solv_rel=orb_solv_rel,
            orb_pt=orb_pt,
            ddG_gbn2=ddg_gbn2,
            so3_ok=so3_ok,
            ddE_so3_rel=dde_so3_rel if so3_ok else None,
            ddG_so3_solv_rel=so3_solv_rel if so3_ok else None,
            so3_pt=so3_pt,
            trp50_rotamer_matched=bool(omm.get("trp50_rotamer_matched", True)),
        )

        rows.append(
            {
                "pair_id": tid,
                "target_id": str(item["target_id"]),
                "q_prot": int(omm["q_prot"]),
                "q_lig": int(omm["q_lig"]),
                "pocket_heavy_rmsd_A": float(omm.get("pocket_heavy_rmsd_A", float("nan"))),
                "dG_gbn2_pkt_diff_kcal": float(omm.get("dG_gbn2_pkt_alt_minus_base_kcal", float("nan"))),
                "ddG_gbn2_kcal": round(ddg_gbn2, 4),
                "ddG_mm_gbsa_kcal": round(ddg_mm, 4),
                "ddE_orb_rel_kcal": round(dde_orb_rel, 4),
                "ddG_orb_solv_raw_kcal": round(orb_solv_raw, 4),
                "ddG_orb_solv_rel_kcal": round(orb_solv_rel, 4),
                "orb_pt": orb_pt,
                "so3lr_ok": so3_ok,
                "ddE_so3_rel_kcal": round(dde_so3_rel, 4) if so3_ok else float("nan"),
                "ddG_so3_solv_raw_kcal": round(so3_solv_raw, 4) if so3_ok else float("nan"),
                "ddG_so3_solv_rel_kcal": round(so3_solv_rel, 4) if so3_ok else float("nan"),
                "so3_pt": so3_pt,
                **guards,
            }
        )

    df = pd.DataFrame(rows)
    dest = out_csv or (out_dir / "dual_mlip_summary.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print(f"[aggregate] Wrote {len(df)} pairs -> {dest}", flush=True)
    return df


def _opt_path(cfg: Dict[str, Any], *keys: str) -> Optional[Path]:
    try:
        return resolve_path(cfg, *keys)
    except KeyError:
        return None


def dispatch_all(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """Sequentially invoke openmm_gbn2 -> orbmol -> so3lr -> aggregate using env/config Pythons."""
    cfg_openmm = _opt_path(cfg, "envs", "openmm_python")
    cfg_orbmol = _opt_path(cfg, "envs", "orbmol_python")
    cfg_so3lr = _opt_path(cfg, "envs", "so3lr_python")
    env_pythons = {
        "openmm_gbn2": os.environ.get("OPENMM_PYTHON") or (str(cfg_openmm) if cfg_openmm else sys.executable),
        "orbmol": os.environ.get("ORBMOL_PYTHON") or (str(cfg_orbmol) if cfg_orbmol else sys.executable),
        "so3lr": os.environ.get("SO3LR_PYTHON") or (str(cfg_so3lr) if cfg_so3lr else sys.executable),
    }
    script_path = str(Path(__file__).resolve())
    for eng in ("openmm_gbn2", "orbmol", "so3lr"):
        py = env_pythons[eng]
        cmd = [
            py,
            script_path,
            "--gpu", str(args.gpu),
            "--manifest", str(args.manifest),
            "--out-dir", str(args.out_dir),
            "--engine", eng,
            "--cutoff", str(args.cutoff),
            "--cutoff-mode", str(args.cutoff_mode),
            "--relax-steps", str(args.relax_steps),
            "--fmax", str(args.fmax),
            "--tether-k", str(args.tether_k),
            "--workers", str(args.workers),
        ]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        if args.limit > 0:
            cmd.extend(["--limit", str(args.limit)])
        if args.target_id:
            cmd.extend(["--target-id", str(args.target_id)])
        if args.overwrite:
            cmd.append("--overwrite")

        env = os.environ.copy()
        if str(args.gpu).strip().lower() in ("cpu", "") or eng == "openmm_gbn2":
            env["CUDA_VISIBLE_DEVICES"] = ""
            if eng == "so3lr":
                env["JAX_PLATFORMS"] = "cpu"
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            if eng == "so3lr":
                env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
                env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

        print(f"\n{'=' * 72}\n[DISPATCH] engine={eng} python={py} gpu={args.gpu}\n{'=' * 72}", flush=True)
        subprocess.run(cmd, env=env, check=True)

    aggregate_dual_mlip_results(args.manifest, args.out_dir, args.out_csv)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Zero-Parameter Solvated Dual-MLIP Pairwise Basin Rescoring")
    ap.add_argument("--config", type=Path, default=None, help="Optional repository config file.")
    ap.add_argument("--gpu", type=str, default="0", help="GPU id (e.g. 0) or 'cpu'.")
    ap.add_argument("--manifest", type=Path, required=True, help="Pairwise basin manifest JSON.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for engine JSONs and summaries.")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional summary CSV path for --engine aggregate/all.")
    ap.add_argument(
        "--engine",
        type=str,
        required=True,
        choices=("prep", "openmm_gbn2", "so3lr", "orbmol", "aggregate", "all"),
    )
    ap.add_argument("--cutoff", type=float, default=10.0, help="Pocket cutout radius in A (default: 10.0 A CA).")
    ap.add_argument("--cutoff-mode", type=str, default="ca", choices=("ca", "heavy"))
    ap.add_argument("--relax-steps", type=int, default=40, help="Max tethered LBFGS steps per pose.")
    ap.add_argument("--fmax", type=float, default=0.05, help="LBFGS force convergence threshold (eV/A).")
    ap.add_argument("--tether-k", type=float, default=5.0, help="Heavy-atom harmonic tether (kcal/mol/A^2).")
    ap.add_argument("--workers", type=int, default=8, help="CPU workers for prep/openmm_gbn2 (capped at 8).")
    ap.add_argument("--limit", type=int, default=0, help="Process only first N pairs (0 = all).")
    ap.add_argument("--target-id", type=str, default="", help="Process only a single target_id / pair_id.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite cached outputs.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    tmp_dir = _opt_path(cfg, "paths", "tmp_dir") or Path(tempfile.gettempdir())
    os.environ.setdefault("TMPDIR", str(tmp_dir))
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"]

    if args.engine == "all":
        dispatch_all(args, cfg)
    elif args.engine in ("prep", "openmm_gbn2"):
        run_prep_gbn2(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            workers=args.workers,
            cutoff_A=args.cutoff,
            cutoff_mode=args.cutoff_mode,
            run_gbn2=(args.engine == "openmm_gbn2"),
            target_id=args.target_id,
            limit=args.limit,
            overwrite=args.overwrite,
        )
    elif args.engine in ("so3lr", "orbmol"):
        run_mlip_engine(args)
    elif args.engine == "aggregate":
        aggregate_dual_mlip_results(args.manifest, args.out_dir, args.out_csv)


if __name__ == "__main__":
    main()
