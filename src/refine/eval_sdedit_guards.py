#!/usr/bin/env python3
"""Conservative Acceptance Guard Evaluator for SDEdit-Refined Complexes.

100% CPU-only evaluator that compares SDEdit-refined candidate poses (e.g.,
``cluster_l1avg``, ``kde_single``, ``l1avg_r250``) against their baseline
anchor complexes and applies strict acceptance guards before promoting any
refined structure into the final submission archive:

  * Anchor ligand drift (ApoFrame symmetry-aware RMSD):  ``<= 0.75 A``
  * Canonical pocket C-alpha RMSD (vs reference crystal): ``<  0.35 A``
  * B:TRP50 rotamer preservation: exact rotamer class match AND
    ``|d_chi1| < 15.0 deg`` and ``|d_chi2| < 15.0 deg``
  * Sanitized 4.0 A protein-ligand contact delta:        ``dc4 >= -2``
  * Sanitized 3.5 A polar (N/O) contact delta:           ``dpol35 >= 0``
  * Clash-free minimum protein-ligand distance:          ``min_d >= 2.20 A``
  * Chemical & format gates: canonical 2-chain 214-residue receptor,
    ``HETATM == {"LIG"}``, zero detached atoms, OBK bond-order pass,
    PoseBusters (``dock`` + identity), RDKit 3D InChI stereo, and all-H CIP.
  * Optional local receptor LDDT-LP proxy delta (vs top-5 NN holo templates):
    ``dLP >= -0.005`` when template structures are provided.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence
import warnings
import zipfile

warnings.filterwarnings("ignore")

import gemmi
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

# Ensure repository root is importable when executed directly
_THIS_FILE = Path(__file__).resolve()
_DEFAULT_REPO_ROOT = _THIS_FILE.parents[2]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402
from src.verify.verify_and_package import (  # noqa: E402
    CANONICAL_RESIDUE_COUNT,
    CanonicalReference,
    analyze_ligand_apo_and_contacts,
    angle_diff_deg,
    build_apo_frame,
    compare_receptors,
    count_protein_chains_and_residues,
    extract_canonical_residues,
    load_targets_metadata,
    measure_trp50,
    run_gate2_chemical_batch,
    symmetry_aware_rmsd,
)

# Default conservative acceptance guard thresholds
DEFAULT_MAX_ANCHOR_DRIFT_A = 0.75
DEFAULT_MAX_POCKET_CA_A = 0.35
DEFAULT_MAX_TRP50_DCHI_DEG = 15.0
DEFAULT_MIN_DC4 = -2
DEFAULT_MIN_DPOL35 = 0
DEFAULT_MIN_DIST_A = 2.20
DEFAULT_MIN_DLP = -0.005


def discover_candidates(
    refined_dir: Path,
    candidate_tags: Sequence[str],
    target_filter: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Discover refined candidate PDBs from ``refined_dir/done/*.json`` or ``refined_dir/poses/<tid>/``."""
    want = set(target_filter) if target_filter else None
    items: List[Dict[str, Any]] = []
    done_dir = refined_dir / "done"

    if done_dir.is_dir():
        for dp in sorted(done_dir.glob("*.json")):
            rec = json.loads(dp.read_text())
            tid = str(rec["target_id"])
            if want is not None and tid not in want:
                continue
            poses = rec.get("poses", {})
            for cname in candidate_tags:
                if cname in poses and Path(poses[cname]["pdb"]).is_file():
                    items.append({
                        "target_id": tid,
                        "candidate": cname,
                        "pdb_path": str(poses[cname]["pdb"]),
                        "n_cl_members": rec.get("n_cl_members", float("nan")),
                        "mean_pwrmsd": rec.get("mean_pwrmsd", float("nan")),
                        "cl_pre_shift": rec.get("cl_pre_shift", float("nan")),
                    })
    else:
        poses_root = refined_dir / "poses" if (refined_dir / "poses").is_dir() else refined_dir
        for tdir in sorted(poses_root.iterdir()):
            if not tdir.is_dir():
                continue
            tid = tdir.name
            if want is not None and tid not in want:
                continue
            for cname in candidate_tags:
                pdb_p = tdir / f"{tid}__{cname}.pdb"
                if pdb_p.is_file():
                    items.append({
                        "target_id": tid,
                        "candidate": cname,
                        "pdb_path": str(pdb_p),
                        "n_cl_members": float("nan"),
                        "mean_pwrmsd": float("nan"),
                        "cl_pre_shift": float("nan"),
                    })
    return items


def check_acceptance_guards(
    row: Dict[str, Any],
    *,
    max_anchor_drift: float = DEFAULT_MAX_ANCHOR_DRIFT_A,
    max_pocket_ca: float = DEFAULT_MAX_POCKET_CA_A,
    max_trp50_dchi: float = DEFAULT_MAX_TRP50_DCHI_DEG,
    min_dc4: int = DEFAULT_MIN_DC4,
    min_dpol35: int = DEFAULT_MIN_DPOL35,
    min_dist: float = DEFAULT_MIN_DIST_A,
    min_dlp: float = DEFAULT_MIN_DLP,
) -> Tuple[bool, List[str]]:
    """Evaluate all conservative SDEdit acceptance guards on a single candidate metrics dict."""
    reasons: List[str] = []

    if not math.isfinite(row["d_anchor_A"]) or float(row["d_anchor_A"]) > max_anchor_drift:
        reasons.append(f"d_anchor>{max_anchor_drift:.2f}({row['d_anchor_A']:.3f})")

    chem_ok = (
        bool(row["fmt_ok"])
        and bool(row["obk_ok"])
        and bool(row["pb_ok"])
        and bool(row["pb_id_ok"])
        and bool(row["inchi_ok"])
        and bool(row["cip_ok"])
        and bool(row["clash_free"])
        and int(row["n_detached"]) == 0
        and int(row["n_aa"]) == CANONICAL_RESIDUE_COUNT
        and bool(row["het_lig_only"])
    )
    if not chem_ok:
        reasons.append(f"chem_or_format_fail({row.get('pb_failed', '')})")

    if float(row["new_min_d"]) < min_dist:
        reasons.append(f"min_d<{min_dist:.2f}({row['new_min_d']:.3f})")

    if math.isfinite(row["new_pkCA"]) and float(row["new_pkCA"]) >= max_pocket_ca:
        reasons.append(f"pkCA>={max_pocket_ca:.2f}({row['new_pkCA']:.4f})")

    if not bool(row["trp50_rot_match"]):
        reasons.append(f"trp50_rot_flip({row['anc_trp50']}->{row['new_trp50']})")
    if math.isfinite(row["trp50_dchi1"]) and float(row["trp50_dchi1"]) >= max_trp50_dchi:
        reasons.append(f"trp50_dchi1>={max_trp50_dchi:.1f}({row['trp50_dchi1']:.1f})")
    if math.isfinite(row["trp50_dchi2"]) and float(row["trp50_dchi2"]) >= max_trp50_dchi:
        reasons.append(f"trp50_dchi2>={max_trp50_dchi:.1f}({row['trp50_dchi2']:.1f})")

    if int(row["dc4"]) < min_dc4:
        reasons.append(f"dc4<{min_dc4}({int(row['dc4']):+d})")

    if int(row["dpol35"]) < min_dpol35:
        reasons.append(f"dpol35<{min_dpol35}({int(row['dpol35']):+d})")

    if math.isfinite(row["dLP_t5"]) and float(row["dLP_t5"]) < min_dlp:
        reasons.append(f"dLP_t5<{min_dlp:.3f}({float(row['dLP_t5']):+.4f})")

    return len(reasons) == 0, reasons


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    ap = argparse.ArgumentParser(
        description="Evaluate conservative acceptance guards on SDEdit-refined complexes."
    )
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML/JSON pipeline config path.")
    ap.add_argument("--targets-csv", type=Path, default=None, help="Challenge targets CSV with Target ID and SMILES.")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional JSON manifest with target_id & smiles.")
    ap.add_argument("--refined-dir", type=Path, required=True, help="Output directory produced by soupfold_sdedit.py.")
    ap.add_argument("--anchor-dir", type=Path, default=None, help="Directory of baseline <target_id>.pdb anchors.")
    ap.add_argument("--anchor-zip", type=Path, default=None, help="ZIP archive of baseline <target_id>.pdb anchors.")
    ap.add_argument("--reference-cif", type=Path, default=None, help="Canonical reference receptor mmCIF/PDB (e.g., 29HN).")
    ap.add_argument("--apo-cif", type=Path, default=None, help="Apo reference receptor mmCIF for ApoFrame alignment.")
    ap.add_argument("--apo-ref-lig", type=Path, default=None, help="Reference ligand SDF defining the ApoFrame pocket.")
    ap.add_argument("--templates-dir", type=Path, default=None, help="Optional holo template mmCIF directory for LDDT-LP proxy.")
    ap.add_argument("--truth-manifest", type=Path, default=None, help="Optional JSON manifest mapping template PDB IDs to SMILES.")
    ap.add_argument("--candidates", type=str, default="cluster_l1avg,kde_single,l1avg_r250", help="Candidate pose tags to evaluate.")
    ap.add_argument("--select-candidate", type=str, default="cluster_l1avg", help="Primary candidate tag used for acceptance decisions.")
    ap.add_argument("--targets", type=str, default=None, help="Optional comma-separated target_id subset.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory for evaluation CSV, decisions CSV, and swap manifest JSON.")
    ap.add_argument("--workers", type=int, default=8, help="CPU workers for Gate 2 PoseBusters batch.")
    # Guard thresholds
    ap.add_argument("--max-anchor-drift", type=float, default=DEFAULT_MAX_ANCHOR_DRIFT_A)
    ap.add_argument("--max-pocket-ca", type=float, default=DEFAULT_MAX_POCKET_CA_A)
    ap.add_argument("--max-trp50-dchi", type=float, default=DEFAULT_MAX_TRP50_DCHI_DEG)
    ap.add_argument("--min-dc4", type=int, default=DEFAULT_MIN_DC4)
    ap.add_argument("--min-dpol35", type=int, default=DEFAULT_MIN_DPOL35)
    ap.add_argument("--min-dist", type=float, default=DEFAULT_MIN_DIST_A)
    ap.add_argument("--min-dlp", type=float, default=DEFAULT_MIN_DLP)
    args = ap.parse_args()

    t0 = time.perf_counter()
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

    if args.anchor_dir is None and args.anchor_zip is None:
        ap.error("Provide either --anchor-dir or --anchor-zip for baseline comparison.")

    meta = load_targets_metadata(targets_csv=targets_csv, manifest_json=manifest_json)
    candidate_tags = [c.strip() for c in args.candidates.split(",") if c.strip()]
    target_filter = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    eval_items = discover_candidates(args.refined_dir, candidate_tags, target_filter=target_filter)
    if not eval_items:
        raise RuntimeError(f"No refined candidate PDBs found under {args.refined_dir}")

    apo = build_apo_frame(apo_cif=apo_cif, apo_ref_lig=apo_ref_lig)
    ref_rec = CanonicalReference(reference_cif) if (reference_cif and reference_cif.is_file()) else None

    # Optional top-5 NN holo crystal templates for LDDT-LP proxy
    tpl_cache: Dict[str, Any] = {}
    tpl_fps: Dict[str, Any] = {}
    if ref_rec is not None and templates_dir and templates_dir.is_dir() and truth_manifest and truth_manifest.is_file():
        tm = json.loads(truth_manifest.read_text())
        entries = tm if isinstance(tm, list) else tm.get("entries", [])
        for item in entries:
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="sdedit_guards_") as td:
        wdir = Path(td)
        anc_stage = wdir / "anchors"
        anc_stage.mkdir()

        unique_tids = sorted({it["target_id"] for it in eval_items})
        z_anc = zipfile.ZipFile(args.anchor_zip, "r") if (args.anchor_zip and args.anchor_zip.is_file()) else None
        anc_paths: Dict[str, Path] = {}
        try:
            for tid in unique_tids:
                if args.anchor_dir is not None and (args.anchor_dir / f"{tid}.pdb").is_file():
                    anc_paths[tid] = args.anchor_dir / f"{tid}.pdb"
                elif z_anc is not None and f"{tid}.pdb" in z_anc.namelist():
                    p = anc_stage / f"{tid}.pdb"
                    p.write_bytes(z_anc.read(f"{tid}.pdb"))
                    anc_paths[tid] = p
                else:
                    raise FileNotFoundError(f"Anchor PDB not found for {tid}")
        finally:
            if z_anc is not None:
                z_anc.close()

        # Baseline anchor metrics per target
        anc_cache: Dict[str, Dict[str, Any]] = {}
        for tid in unique_tids:
            smi = meta[tid]["smiles"]
            anc_p = anc_paths[tid]
            g_anc = analyze_ligand_apo_and_contacts(anc_p, smi, apo)
            st = gemmi.read_structure(str(anc_p))
            st.remove_alternative_conformations()
            st.remove_hydrogens()
            n_pc, n_aa = count_protein_chains_and_residues(st)

            pk_ca = float("nan")
            trp = {"rotamer": "unknown", "chi1": float("nan"), "chi2": float("nan")}
            lp_t5 = float("nan")
            top5_pids: List[str] = []
            if ref_rec is not None:
                rm = extract_canonical_residues(st, ref_rec)
                cm = compare_receptors(rm, ref_rec.res_atoms)
                pk_ca = float(cm["pocket_ca"])
                trp = measure_trp50(rm, cm["trp50_hvy"])
                if tpl_fps:
                    fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)
                    top5_pids = [
                        pid for _, pid in sorted(
                            ((float(DataStructs.TanimotoSimilarity(fp, tfp)), pid) for pid, tfp in tpl_fps.items()),
                            reverse=True,
                        )[:5]
                    ]
                    lp_t5 = float(np.nanmean([compare_receptors(rm, _get_tpl_res(p))["approx_lp"] for p in top5_pids]))

            anc_cache[tid] = {
                "g": g_anc,
                "n_pc": n_pc,
                "n_aa": n_aa,
                "pkCA": pk_ca,
                "trp": trp,
                "lp_t5": lp_t5,
                "top5_pids": top5_pids,
            }

        # Batch Gate 2 PoseBusters + OBK + InChI stereo + All-H CIP + clash check
        pb_tasks = [
            (f"{it['target_id']}__{it['candidate']}__{idx}", it["pdb_path"], meta[it["target_id"]]["smiles"], int(meta[it["target_id"]]["n_heavy"]))
            for idx, it in enumerate(eval_items)
        ]
        pb_rows = run_gate2_chemical_batch(pb_tasks, n_workers=max(1, min(int(args.workers), 16)))
        pb_by_tag = {r["target_id"]: r for r in pb_rows}

        for idx, it in enumerate(eval_items):
            tid = it["target_id"]
            smi = meta[tid]["smiles"]
            tag = f"{tid}__{it['candidate']}__{idx}"
            pbr = pb_by_tag[tag]
            anc = anc_cache[tid]

            cp = Path(it["pdb_path"])
            gc_new = analyze_ligand_apo_and_contacts(cp, smi, apo)
            d_anc = symmetry_aware_rmsd(gc_new["lig_apo"], anc["g"]["lig_apo"], smi)

            st = gemmi.read_structure(str(cp))
            st.remove_alternative_conformations()
            st.remove_hydrogens()
            n_pc, n_aa = count_protein_chains_and_residues(st)
            het_names = sorted({r.name for m in st for ch in m for r in ch if r.het_flag == "H"})

            new_pkca = float("nan")
            new_trp = {"rotamer": "unknown", "chi1": float("nan"), "chi2": float("nan")}
            new_lp = float("nan")
            if ref_rec is not None:
                rm = extract_canonical_residues(st, ref_rec)
                cm = compare_receptors(rm, ref_rec.res_atoms)
                new_pkca = float(cm["pocket_ca"])
                new_trp = measure_trp50(rm, cm["trp50_hvy"])
                if anc["top5_pids"]:
                    new_lp = float(np.nanmean([compare_receptors(rm, _get_tpl_res(p))["approx_lp"] for p in anc["top5_pids"]]))

            dchi1 = angle_diff_deg(new_trp["chi1"], anc["trp"]["chi1"])
            dchi2 = angle_diff_deg(new_trp["chi2"], anc["trp"]["chi2"])
            rot_match = (new_trp["rotamer"] == anc["trp"]["rotamer"])
            trp_preserved = (
                rot_match
                and (not math.isfinite(dchi1) or dchi1 < args.max_trp50_dchi)
                and (not math.isfinite(dchi2) or dchi2 < args.max_trp50_dchi)
            )
            dc4 = int(gc_new["c4_san"]) - int(anc["g"]["c4_san"])
            dpol35 = int(gc_new["polar_35"]) - int(anc["g"]["polar_35"])
            dlp_t5 = (new_lp - anc["lp_t5"]) if (math.isfinite(new_lp) and math.isfinite(anc["lp_t5"])) else float("nan")

            row: Dict[str, Any] = {
                "target_id": tid,
                "mol_type": "Frag" if bool(meta[tid].get("is_frag", False)) else "Drug",
                "candidate": it["candidate"],
                "pdb_path": it["pdb_path"],
                "d_anchor_A": round(float(d_anc), 4),
                "n_pc": int(n_pc),
                "n_aa": int(n_aa),
                "het_lig_only": bool(het_names == ["LIG"]),
                "anc_trp50": anc["trp"]["rotamer"],
                "new_trp50": new_trp["rotamer"],
                "trp50_rot_match": bool(rot_match),
                "anc_trp_chi1": anc["trp"]["chi1"],
                "new_trp_chi1": new_trp["chi1"],
                "trp50_dchi1": round(dchi1, 2) if math.isfinite(dchi1) else float("nan"),
                "anc_trp_chi2": anc["trp"]["chi2"],
                "new_trp_chi2": new_trp["chi2"],
                "trp50_dchi2": round(dchi2, 2) if math.isfinite(dchi2) else float("nan"),
                "trp50_preserved": bool(trp_preserved),
                "anc_c4": int(anc["g"]["c4_san"]),
                "new_c4": int(gc_new["c4_san"]),
                "dc4": int(dc4),
                "anc_pol35": int(anc["g"]["polar_35"]),
                "new_pol35": int(gc_new["polar_35"]),
                "dpol35": int(dpol35),
                "anc_min_d": round(float(anc["g"]["min_d_san"]), 3),
                "new_min_d": round(float(gc_new["min_d_san"]), 3),
                "n_detached": int(pbr["n_detached"]),
                "anc_pkCA": round(anc["pkCA"], 4) if math.isfinite(anc["pkCA"]) else float("nan"),
                "new_pkCA": round(new_pkca, 4) if math.isfinite(new_pkca) else float("nan"),
                "anc_LP_t5": round(anc["lp_t5"], 4) if math.isfinite(anc["lp_t5"]) else float("nan"),
                "new_LP_t5": round(new_lp, 4) if math.isfinite(new_lp) else float("nan"),
                "dLP_t5": round(dlp_t5, 4) if math.isfinite(dlp_t5) else float("nan"),
                "n_cl_members": it["n_cl_members"],
                "mean_pwrmsd": it["mean_pwrmsd"],
                "fmt_ok": bool(pbr["fmt_ok"]),
                "obk_ok": bool(pbr["obk_ok"]),
                "pb_ok": bool(pbr["pb_ok"]),
                "pb_id_ok": bool(pbr["pb_identity_ok"]),
                "inchi_ok": bool(pbr["rdkit_inchi_stereo_ok"]),
                "cip_ok": bool(pbr["cip_ok"]),
                "clash_free": bool(pbr["clash_free"]),
                "pb_failed": ";".join(pbr.get("pb_failed", [])),
            }
            accepted, reasons = check_acceptance_guards(
                row,
                max_anchor_drift=args.max_anchor_drift,
                max_pocket_ca=args.max_pocket_ca,
                max_trp50_dchi=args.max_trp50_dchi,
                min_dc4=args.min_dc4,
                min_dpol35=args.min_dpol35,
                min_dist=args.min_dist,
                min_dlp=args.min_dlp,
            )
            row["decision"] = "ACCEPT" if accepted else "REJECT"
            row["reject_reasons"] = "; ".join(reasons)
            eval_rows.append(row)

    # Write full evaluation CSV
    all_csv = args.out_dir / "sdedit_candidates_eval.csv"
    with all_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(eval_rows[0].keys()))
        w.writeheader()
        w.writerows(eval_rows)

    # Filter decisions for primary selection candidate and write swap manifest
    sel_rows = [r for r in eval_rows if r["candidate"] == args.select_candidate]
    dec_csv = args.out_dir / "sdedit_acceptance_decisions.csv"
    if sel_rows:
        with dec_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sel_rows[0].keys()))
            w.writeheader()
            w.writerows(sel_rows)

    accepted_swaps = [
        {
            "target_id": r["target_id"],
            "pdb_path": r["pdb_path"],
            "source_tag": f"soupfold_sdedit_{r['candidate']}",
            "reason": (
                f"SDEdit {r['candidate']} passed all guards "
                f"(d_anchor={r['d_anchor_A']:.3f}A, dc4={r['dc4']:+d}, dpol35={r['dpol35']:+d}, min_d={r['new_min_d']:.2f}A)"
            ),
        }
        for r in sel_rows
        if r["decision"] == "ACCEPT"
    ]
    swap_manifest_path = args.out_dir / "accepted_sdedit_swaps.json"
    swap_manifest_path.write_text(json.dumps({"swaps": accepted_swaps}, indent=2) + "\n")

    n_acc = len(accepted_swaps)
    n_tot = len(sel_rows)
    elapsed = time.perf_counter() - t0
    print(
        f"[GUARDS COMPLETE] candidate={args.select_candidate}: {n_acc}/{n_tot} ACCEPTED "
        f"({n_tot - n_acc} rejected) in {elapsed:.1f}s",
        flush=True,
    )
    print(f"  Eval table:    {all_csv}", flush=True)
    print(f"  Decisions:     {dec_csv}", flush=True)
    print(f"  Swap manifest: {swap_manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
