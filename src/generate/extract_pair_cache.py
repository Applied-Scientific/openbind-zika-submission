#!/usr/bin/env python3
"""Extract Pairformer pair representations z (float16, aligned 1:1 to canonical
46 NS2B + 168 NS3 + N_lig blind-SDF heavy-atom token ordering) from either
Protenix (`--model protenix`) or Boltz-2 (`--model boltz2`) for cross-model
pair-blended diffusion.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import pickle
import shutil
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem, RDLogger

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.generate.protenix import (
    build_input_json as build_protenix_input_json,
    configure_template_dataloader,
    install_multichain_template_patches,
    verify_interchain_template_features,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", ".*Tensor Cores.*")

_PT = Chem.GetPeriodicTable()
LIG_CHAIN = "C"
LIG_KEY = "LIG1"
N_NS2B = 46
N_NS3 = 168
N_PROT = N_NS2B + N_NS3


# ---------------------------------------------------------------------------
# Token alignment and validation helpers
# ---------------------------------------------------------------------------

def compute_boltz2_to_blind_sdf_perm(
    structure: Any,
    boltz_lig_mol: Chem.Mol,
    blind_sdf_path: Path,
    label: str,
) -> tuple[list[int], list[int], bool, bool]:
    """Compute exact 1:1 permutation mapping Boltz-2 ligand tokens onto blind SDF atom order."""
    ch_c = [c for c in structure.chains if str(c["name"]) == LIG_CHAIN][0]
    lig_a0 = int(ch_c["atom_idx"])
    lig_na = int(ch_c["atom_num"])
    st_names = [str(structure.atoms[lig_a0 + k]["name"]).strip() for k in range(lig_na)]
    name_to_st_idx = {nm: k for k, nm in enumerate(st_names)}

    bmol = Chem.RemoveAllHs(Chem.Mol(boltz_lig_mol))
    Chem.SanitizeMol(bmol)
    assert bmol.GetNumAtoms() == lig_na, f"{label}: bmol atoms {bmol.GetNumAtoms()} != {lig_na}"
    bmol_idx_to_st = [name_to_st_idx[a.GetProp("name")] for a in bmol.GetAtoms()]

    blind_mol = Chem.RemoveAllHs(Chem.MolFromMolFile(str(blind_sdf_path), removeHs=False, sanitize=True))
    assert blind_mol is not None and blind_mol.GetNumAtoms() == lig_na, f"{label}: blind SDF mismatch"
    Chem.AssignStereochemistryFrom3D(blind_mol, replaceExistingTags=True)
    Chem.AssignStereochemistry(blind_mol, cleanIt=True, force=True)
    Chem.AssignStereochemistry(bmol, cleanIt=True, force=True)

    matches = blind_mol.GetSubstructMatches(bmol, uniquify=False, useChirality=True)
    used_chiral = True
    if not matches:
        matches = blind_mol.GetSubstructMatches(bmol, uniquify=False, useChirality=False)
        used_chiral = False
    assert matches, f"{label}: graph isomorphism failed between Boltz-2 ligand and {blind_sdf_path}"

    cand_perms: list[list[int]] = []
    for m in matches:
        perm = [-1] * lig_na
        for bi, blind_i in enumerate(m):
            perm[blind_i] = bmol_idx_to_st[bi]
        assert all(p >= 0 for p in perm) and len(set(perm)) == lig_na
        cand_perms.append(perm)

    ident = list(range(lig_na))
    if ident in cand_perms:
        best_perm, was_ident = ident, True
    else:
        best_perm = min(cand_perms, key=lambda p: sum(i != x for i, x in enumerate(p)))
        was_ident = False

    st_elems_by_idx = [0] * lig_na
    for bi, atom in enumerate(bmol.GetAtoms()):
        st_elems_by_idx[bmol_idx_to_st[bi]] = atom.GetAtomicNum()
    blind_elems = [a.GetAtomicNum() for a in blind_mol.GetAtoms()]
    assert [st_elems_by_idx[k] for k in best_perm] == blind_elems, f"{label}: element mismatch"
    return best_perm, blind_elems, was_ident, used_chiral


def validate_cached_pt(
    pt_path: Path,
    label: str,
    n_heavy: int,
    expected_engine: str,
    expected_cycles: int,
    expected_seed: int,
    blind_sdf: Path | None = None,
) -> tuple[bool, str]:
    """Validate shape, dtype, finiteness, metadata, and ligand elements of a cached pair tensor."""
    if not pt_path.is_file() or pt_path.stat().st_size == 0:
        return False, "missing_or_empty"
    try:
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"load_error:{exc}"

    n_tok = N_PROT + n_heavy
    z = payload.get("z")
    if not isinstance(z, torch.Tensor) or tuple(z.shape) != (n_tok, n_tok, 128) or z.dtype != torch.float16:
        return False, f"shape_or_dtype_mismatch:{getattr(z, 'shape', None)}"
    if not bool(torch.isfinite(z).all().item()):
        return False, "non_finite_z"
    if payload.get("label") != label or payload.get("engine") != expected_engine:
        return False, "label_or_engine_mismatch"
    if payload.get("seed") != expected_seed:
        return False, "seed_mismatch"
    cycle_key = "n_cycle" if expected_engine.startswith("protenix") else "recycling_steps"
    if payload.get(cycle_key) != expected_cycles:
        return False, f"{cycle_key}_mismatch"
    if blind_sdf is not None and blind_sdf.is_file():
        blind_mol = Chem.RemoveAllHs(Chem.MolFromMolFile(str(blind_sdf), removeHs=False, sanitize=True))
        blind_elems = [a.GetAtomicNum() for a in blind_mol.GetAtoms()]
        if payload.get("lig_elems") != blind_elems:
            return False, "lig_elems_mismatch"
    return True, "ok"


def verify_all_cached(
    entries: list[dict[str, Any]],
    out_dir: Path,
    summary_path: Path,
    expected_engine: str,
    expected_cycles: int,
    expected_seed: int,
) -> dict[str, Any]:
    """Run full verification over all expected pair cache files and write a JSON summary."""
    t0 = time.perf_counter()
    n_valid = 0
    failures: list[dict[str, str]] = []
    for ent in entries:
        lbl = ent.get("target_id", ent["name"])
        ok, reason = validate_cached_pt(
            out_dir / f"{lbl}.pt",
            label=lbl,
            n_heavy=int(ent["n_heavy"]),
            expected_engine=expected_engine,
            expected_cycles=expected_cycles,
            expected_seed=expected_seed,
            blind_sdf=Path(ent["blind_sdf"]) if ent.get("blind_sdf") else None,
        )
        if ok:
            n_valid += 1
        else:
            failures.append({"label": lbl, "reason": reason})

    summary = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": expected_engine,
        "out_dir": str(out_dir),
        "n_expected": len(entries),
        "n_valid": n_valid,
        "n_failures": len(failures),
        "all_valid": (n_valid == len(entries) and len(failures) == 0),
        "verify_wall_s": round(time.perf_counter() - t0, 2),
        "failures": failures[:50],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = summary_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(tmp, summary_path)
    print(f"[VERIFY] {expected_engine}: {n_valid}/{len(entries)} valid (failures={len(failures)}) -> {summary_path}")
    return summary


# ---------------------------------------------------------------------------
# Model-specific extractors
# ---------------------------------------------------------------------------

def extract_protenix(
    todo: list[dict[str, Any]],
    manifest: dict[str, Any],
    out_dir: Path,
    model_name: str,
    n_cycle: int,
    seed: int,
    kalign_bin: str,
    max_template_date: str,
) -> None:
    """Extract Protenix Pairformer pair representations z (float16) with blind-SDF parity check."""
    from protenix.data.inference.infer_dataloader import get_inference_dataloader
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device
    from runner.batch_inference import get_default_runner

    install_multichain_template_patches(use_mc_coupling=True)
    tpl_cfg = manifest.get("template_info", manifest.get("template_8a15", {}))
    in_json = build_protenix_input_json(
        todo, manifest["protein_chains"], out_dir / f"_protenix_extract_{os.getpid()}.json"
    )

    runner = get_default_runner(
        seeds=[seed],
        n_cycle=n_cycle,
        n_step=20,
        n_sample=1,
        dtype="bf16",
        model_name=model_name,
        use_msa=True,
        trimul_kernel="cuequivariance",
        triatt_kernel="cuequivariance",
        enable_cache=True,
        enable_fusion=True,
        enable_tf32=True,
        use_template=True,
        use_rna_msa=False,
        need_atom_confidence=False,
        kalign_binary_path=kalign_bin,
        use_tfg_guidance=False,
    )
    configs = runner.configs
    configs.input_json_path = str(in_json)
    configs.dump_dir = str(out_dir / "_raw_dump")
    configs.num_workers = 0
    configs.data.template.prot_template_mmcif_dir = tpl_cfg["mmcif_dir"]
    configs.data.template.prot_template_cache_dir = None
    configs.data.template.release_dates_path = tpl_cfg["release_date_cache"]
    configs.data.template.fetch_remote = False

    dataloader = get_inference_dataloader(configs=configs)
    configure_template_dataloader(
        dataloader, max_template_date=max_template_date, zero_center_positions=False
    )

    model = runner.model
    device = runner.device
    ent_by_id = {e.get("target_id", e["name"]): e for e in todo}

    try:
        for idx, batch in enumerate(dataloader, 1):
            data, atom_array, err_msg = batch[0]
            lbl = data["sample_name"]
            assert not err_msg, f"{lbl}: dataloader error: {err_msg}"
            ent = ent_by_id[lbl]
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)

            feat = to_device(data["input_feature_dict"], device)
            tpl_audit = verify_interchain_template_features(lbl, feat)
            assert tpl_audit["n_tpl_chains"] == 2 and tpl_audit["n_cross_pairs"] > 0

            centre = atom_array[atom_array.centre_atom_mask.astype(bool)]
            n_tok = int(feat["residue_index"].shape[-1])
            n_l = n_tok - N_PROT
            assert len(centre) == n_tok and n_l == int(ent["n_heavy"])

            tok_chains = [str(c) for c in centre.chain_id]
            tok_res_ids = [int(r) for r in centre.res_id]
            tok_res_names = [str(r) for r in centre.res_name]
            tok_elems = [str(e).capitalize() for e in centre.element]
            assert tok_chains[:N_NS2B] == ["A"] * N_NS2B and tok_chains[N_NS2B:N_PROT] == ["B"] * N_NS3

            blind_mol = Chem.RemoveAllHs(
                Chem.MolFromMolFile(ent["blind_sdf"], removeHs=False, sanitize=True)
            )
            blind_elems = [a.GetAtomicNum() for a in blind_mol.GetAtoms()]
            px_lig_elems = [_PT.GetAtomicNumber(e) for e in tok_elems[N_PROT:]]
            assert px_lig_elems == blind_elems, f"{lbl}: Protenix ligand elements != blind SDF"

            is_lig = feat["is_ligand"].detach().cpu().numpy() > 0.5
            sdf_xyz = np.asarray(blind_mol.GetConformer(0).GetPositions(), dtype=np.float64)
            arr_xyz = np.asarray(atom_array[is_lig].coord, dtype=np.float64)
            d_sdf = np.linalg.norm(sdf_xyz[:, None, :] - sdf_xyz[None, :, :], axis=-1)
            d_arr = np.linalg.norm(arr_xyz[:, None, :] - arr_xyz[None, :, :], axis=-1)
            max_dmat_err = float(np.max(np.abs(d_sdf - d_arr)))
            assert max_dmat_err < 1e-3, f"{lbl}: ligand distance-matrix mismatch {max_dmat_err:.6f} A"

            chunk_size = (
                model._get_dynamic_chunk_size(n_tok) if hasattr(model, "_get_dynamic_chunk_size") else 4
            )
            seed_everything(seed, deterministic=False)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat = model.relative_position_encoding.generate_relp(feat)
                feat = update_input_feature_dict(feat)
                _, _, z = model.get_pairformer_output(
                    input_feature_dict=feat,
                    N_cycle=n_cycle,
                    inplace_safe=True,
                    chunk_size=chunk_size,
                    mc_dropout=False,
                )
            if z.dim() == 4:
                z = z[0]
            assert tuple(z.shape) == (n_tok, n_tok, 128) and torch.isfinite(z).all()
            z_fp16 = z.detach().to(torch.float16).cpu()
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            wall_s = time.perf_counter() - t0

            payload = {
                "label": lbl,
                "engine": "protenix_closed_tpl",
                "model_name": model_name,
                "seed": seed,
                "n_cycle": n_cycle,
                "z": z_fp16,
                "n_tokens": n_tok,
                "n_prot_tokens": N_PROT,
                "n_lig_tokens": n_l,
                "token_chains": tok_chains,
                "token_res_ids": tok_res_ids,
                "token_res_names": tok_res_names,
                "lig_elems": px_lig_elems,
                "max_dmat_err_vs_blind_sdf": round(max_dmat_err, 6),
                "wall_s": round(wall_s, 3),
                "peak_vram_gib": round(peak_gib, 3),
            }
            dst = out_dir / f"{lbl}.pt"
            tmp = out_dir / f".{lbl}.{os.getpid()}.tmp.pt"
            torch.save(payload, tmp)
            os.replace(tmp, dst)

            if idx <= 5 or idx % 20 == 0 or idx == len(todo):
                print(
                    f"  [Protenix {idx:3d}/{len(todo)}] {lbl:20s} z={tuple(z_fp16.shape)} "
                    f"dmat_err={max_dmat_err:.6f} {wall_s:.2f}s VRAM={peak_gib:.2f}GiB",
                    flush=True,
                )
            del feat, z, z_fp16
            torch.cuda.empty_cache()
    finally:
        in_json.unlink(missing_ok=True)
        del runner, model
        gc.collect()
        torch.cuda.empty_cache()


def extract_boltz2(
    todo: list[dict[str, Any]],
    processed_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    recycling_steps: int,
    seed: int,
) -> None:
    """Extract Boltz-2 Pairformer pair representations z (float16) aligned to blind SDF order."""
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest, StructureV2
    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )
    from boltz.model.models.boltz2 import Boltz2

    device = torch.device("cuda:0")
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    model = Boltz2.load_from_checkpoint(
        str(cache_dir / "boltz2_conf.ckpt"),
        strict=True,
        predict_args={"recycling_steps": recycling_steps, "sampling_steps": 20, "diffusion_samples": 1},
        map_location="cpu",
        diffusion_process_args=asdict(Boltz2DiffusionParams()),
        ema=False,
        use_kernels=True,
        pairformer_args=asdict(PairformerArgsV2()),
        msa_args=asdict(MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)),
        steering_args=asdict(BoltzSteeringParams()),
    )
    model.eval()
    model.to(device)
    model.setup("predict")

    manifest_obj = Manifest.load(processed_dir / "manifest.json")
    rec_by_id = {r.id: r for r in manifest_obj.records}
    ent_by_id = {e.get("target_id", e["name"]): e for e in todo}
    sub = Manifest([rec_by_id[lbl] for lbl in ent_by_id if lbl in rec_by_id])
    dm = Boltz2InferenceDataModule(
        manifest=sub,
        target_dir=processed_dir / "structures",
        msa_dir=processed_dir / "msa",
        mol_dir=cache_dir / "mols",
        num_workers=0,
        constraints_dir=processed_dir / "constraints",
        template_dir=processed_dir / "templates",
        extra_mols_dir=processed_dir / "mols",
    )

    use_k = bool(model.use_kernels)
    for idx, batch in enumerate(dm.predict_dataloader(), 1):
        lbl = batch["record"][0].id
        ent = ent_by_id[lbl]
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)

        feats = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        tok_mask = feats["token_pad_mask"][0].bool()
        asym = feats["asym_id"][0][tok_mask].detach().cpu().numpy()
        res_idx = feats["residue_index"][0][tok_mask].detach().cpu().numpy()
        n_tok = int(tok_mask.sum().item())
        n_l = n_tok - N_PROT
        assert int((asym == 0).sum()) == N_NS2B and int((asym == 1).sum()) == N_NS3
        assert np.all(asym[:N_NS2B] == 0) and np.all(asym[N_NS2B:N_PROT] == 1) and np.all(asym[N_PROT:] == 2)

        structure = StructureV2.load(processed_dir / "structures" / f"{lbl}.npz")
        extra_mols = pickle.loads((processed_dir / "mols" / f"{lbl}.pkl").read_bytes())
        lig_perm, blind_elems, was_ident, used_chiral = compute_boltz2_to_blind_sdf_perm(
            structure, extra_mols[LIG_KEY], Path(ent["blind_sdf"]), lbl
        )
        assert len(lig_perm) == n_l == int(ent["n_heavy"])

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            s_inputs = model.input_embedder(feats)
            s_init = model.s_init(s_inputs)
            z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
            z_init = z_init + model.rel_pos(feats)
            z_init = z_init + model.token_bonds(feats["token_bonds"].float())
            if model.bond_type_feature:
                z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
            z_init = z_init + model.contact_conditioning(feats)

            s = torch.zeros_like(s_init)
            z = torch.zeros_like(z_init)
            mask = feats["token_pad_mask"].float()
            pair_mask = mask[:, :, None] * mask[:, None, :]

            for _ in range(recycling_steps + 1):
                s = s_init + model.s_recycle(model.s_norm(s))
                z = z_init + model.z_recycle(model.z_norm(z))
                if model.use_templates:
                    z = z + model.template_module(z, feats, pair_mask, use_kernels=use_k)
                z = z + model.msa_module(z, s_inputs, feats, use_kernels=use_k)
                s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_k)

        z_valid = z[0, tok_mask][:, tok_mask]
        full_perm = list(range(N_PROT)) + [N_PROT + p for p in lig_perm]
        perm_t = torch.tensor(full_perm, dtype=torch.long, device=z_valid.device)
        z_aligned = z_valid.index_select(0, perm_t).index_select(1, perm_t)
        assert tuple(z_aligned.shape) == (n_tok, n_tok, 128) and torch.isfinite(z_aligned).all()
        z_fp16 = z_aligned.detach().to(torch.float16).cpu()
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        wall_s = time.perf_counter() - t0

        payload = {
            "label": lbl,
            "engine": "boltz2_closed_tpl",
            "seed": seed,
            "recycling_steps": recycling_steps,
            "z": z_fp16,
            "n_tokens": n_tok,
            "n_prot_tokens": N_PROT,
            "n_lig_tokens": n_l,
            "asym_id": asym.tolist(),
            "res_idx": res_idx.tolist(),
            "lig_perm_b2_to_blind": lig_perm,
            "lig_perm_was_identity": was_ident,
            "lig_elems": blind_elems,
            "wall_s": round(wall_s, 3),
            "peak_vram_gib": round(peak_gib, 3),
        }
        dst = out_dir / f"{lbl}.pt"
        tmp = out_dir / f".{lbl}.{os.getpid()}.tmp.pt"
        torch.save(payload, tmp)
        os.replace(tmp, dst)

        if idx <= 5 or idx % 20 == 0 or idx == len(todo):
            print(
                f"  [Boltz-2 {idx:3d}/{len(todo)}] {lbl:20s} z={tuple(z_fp16.shape)} "
                f"chiral={used_chiral} ident={was_ident} {wall_s:.2f}s VRAM={peak_gib:.2f}GiB",
                flush=True,
            )
        del feats, s_inputs, s_init, z_init, s, z, z_valid, z_aligned, z_fp16
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Extract Pairformer pair representations for pair-blended diffusion."
    )
    ap.add_argument("--model", choices=["protenix", "boltz2"], required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared targets manifest JSON.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Directory to write per-target .pt pair caches.")
    ap.add_argument("--summary-json", type=Path, default=None)
    ap.add_argument("--protenix-model-name", type=str, default="protenix_base_20250630_v1.0.0")
    ap.add_argument("--boltz-processed-dir", type=Path, default=None)
    ap.add_argument("--boltz-cache", type=Path, default=None)
    ap.add_argument("--cycles", type=int, default=10, help="Pairformer recycles (N_cycle / recycling_steps).")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-template-date", type=str, default="2025-06-30")
    ap.add_argument("--kalign-bin", type=str, default=None)
    ap.add_argument("--only-targets", type=str, default=None)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    manifest_path = args.manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("targets", manifest.get("blind_400", []))
    if args.only_targets:
        want = {x.strip() for x in args.only_targets.split(",") if x.strip()}
        entries = [e for e in entries if e.get("target_id", e["name"]) in want]

    expected_engine = "protenix_closed_tpl" if args.model == "protenix" else "boltz2_closed_tpl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary_json or (args.out_dir / f"{args.model}_pair_cache_summary.json")

    if args.verify_only:
        verify_all_cached(entries, args.out_dir, summary_path, expected_engine, args.cycles, args.seed)
        return

    todo: list[dict[str, Any]] = []
    for ent in entries:
        lbl = ent.get("target_id", ent["name"])
        dst = args.out_dir / f"{lbl}.pt"
        if not args.overwrite:
            ok, _ = validate_cached_pt(
                dst, lbl, int(ent["n_heavy"]), expected_engine, args.cycles, args.seed
            )
            if ok:
                continue
        todo.append(ent)

    print(
        f"[ExtractPairCache:{args.model}] total={len(entries)} todo={len(todo)} "
        f"cycles={args.cycles} seed={args.seed} out={args.out_dir}",
        flush=True,
    )
    if todo:
        if args.model == "protenix":
            kalign_bin = (
                args.kalign_bin
                or (cfg.get("tools", {}).get("kalign_bin") if isinstance(cfg.get("tools"), dict) else None)
                or os.environ.get("KALIGN_BIN")
                or shutil.which("kalign")
                or "kalign"
            )
            extract_protenix(
                todo=todo,
                manifest=manifest,
                out_dir=args.out_dir,
                model_name=args.protenix_model_name,
                n_cycle=args.cycles,
                seed=args.seed,
                kalign_bin=str(kalign_bin),
                max_template_date=args.max_template_date,
            )
        else:
            cache_dir = args.boltz_cache or Path(
                os.environ.get("BOLTZ_CACHE")
                or resolve_path(cfg, "models", "boltz_cache", default="checkpoints/boltz")
            )
            os.environ["BOLTZ_CACHE"] = str(cache_dir)
            proc_dir = args.boltz_processed_dir or resolve_path(
                cfg, "paths", "boltz_processed_dir", default=REPO_ROOT / "work" / "boltz_inputs" / "processed"
            )
            extract_boltz2(
                todo=todo,
                processed_dir=proc_dir,
                cache_dir=cache_dir,
                out_dir=args.out_dir,
                recycling_steps=args.cycles,
                seed=args.seed,
            )

    if not args.only_targets:
        verify_all_cached(entries, args.out_dir, summary_path, expected_engine, args.cycles, args.seed)


if __name__ == "__main__":
    main()
