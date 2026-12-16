#!/usr/bin/env python3
"""Lightweight Boltz-2 diffusion-module LoRA adaptation on public pre-cutoff structures.

Supports two stages in one self-contained module:
  1. Optional frozen Pairformer trunk precomputation (``--precompute-trunk`` or
     ``--precompute-trunk-only``): runs the frozen Boltz-2 Pairformer trunk once
     with ``recycling_steps=3`` (4 passes) in ``bfloat16`` and caches
     ``(s_trunk, z_trunk, s_inputs, rel_pos)`` per complex for exact train/inference
     parity and low-VRAM training.
  2. Diffusion-module LoRA training (``diffusion_conditioning`` +
     ``structure_module.score_model``): trains low-rank adapters with L2-SP
     regularization, EMA tracking, pocket-locked EDM denoising loss (65% ligand /
     25% 8 A pocket / 10% remaining protein), differentiable lDDT-PLI + global
     smooth lDDT losses, and symmetry-aware ligand automorphism + SE(3)
     augmentation.

Exported checkpoints (``lora_best_ema.pt``, ``lora_last_ema.pt``) use the exact
``ema_state_dict`` and ``lora_cfg`` schema consumed by ``src.generate.boltz2``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "2")

import numpy as np
import torch

warnings.filterwarnings("ignore", ".*Tensor Cores.*")

# Ensure repository root is importable when executed directly
_THIS_FILE = Path(__file__).resolve()
_DEFAULT_REPO_ROOT = _THIS_FILE.parents[2]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402
from src.common.lora import (  # noqa: E402
    LoRAEMA,
    compute_l2sp_loss,
    compute_l2sp_penalty,
    extract_lora_state_dict,
    inject_boltz2_lora_v2,
)

# Minimal Boltz-2 feature keys required by diffusion_conditioning + score_model
DIFF_FEAT_KEYS = {
    "atom_pad_mask",
    "atom_to_token",
    "token_pad_mask",
    "mol_type",
    "ref_pos",
    "ref_charge",
    "ref_element",
    "ref_atom_name_chars",
    "ref_space_uid",
    "ref_chirality",
    "atom_backbone_feat",
    "token_to_rep_atom",
    "token_to_center_atom",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_rdkit_and_torch() -> None:
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    except ImportError:
        pass


def _load_boltz2_checkpoint(
    boltz2_ckpt: Path,
    recycling_steps: int = 3,
    use_kernels: bool = True,
) -> Any:
    """Instantiate Boltz-2 on CPU from a public ``boltz2_conf.ckpt`` checkpoint."""
    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )
    from boltz.model.models.boltz2 import Boltz2

    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.5
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(
        subsample_msa=True,
        num_subsampled_msa=1024,
        use_paired_feature=True,
    )
    steering_args = BoltzSteeringParams()
    predict_args = {
        "recycling_steps": int(recycling_steps),
        "sampling_steps": 200,
        "diffusion_samples": 10,
        "max_parallel_samples": 10,
        "write_confidence_summary": False,
        "write_full_pae": False,
        "write_full_pde": False,
    }
    return Boltz2.load_from_checkpoint(
        str(boltz2_ckpt),
        strict=True,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=bool(use_kernels),
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
    )


@torch.no_grad()
def precompute_frozen_trunks(
    feats_cache_path: Path,
    trunk_cache_dir: Path,
    boltz2_ckpt: Path,
    device: torch.device,
    recycling_steps: int = 3,
    labels: list[str] | None = None,
    use_kernels: bool = True,
    overwrite: bool = False,
) -> None:
    """Precompute frozen Boltz-2 Pairformer trunk outputs in bfloat16."""
    trunk_cache_dir.mkdir(parents=True, exist_ok=True)
    _configure_rdkit_and_torch()

    all_feats = torch.load(feats_cache_path, map_location="cpu", weights_only=False)
    all_labels = sorted(all_feats.keys()) if labels is None else sorted(labels)
    todo = [
        lbl
        for lbl in all_labels
        if overwrite or not (trunk_cache_dir / f"{lbl}.pt").is_file()
    ]
    if not todo:
        print(
            f"[Trunk Precompute] All {len(all_labels)} trunks already cached in {trunk_cache_dir}",
            flush=True,
        )
        return

    print(
        f"[Trunk Precompute] Computing {len(todo)}/{len(all_labels)} frozen trunks "
        f"(recycling_steps={recycling_steps}) -> {trunk_cache_dir}",
        flush=True,
    )
    model = _load_boltz2_checkpoint(
        boltz2_ckpt,
        recycling_steps=recycling_steps,
        use_kernels=use_kernels,
    )
    model.eval()
    model.to(device)
    model.setup("predict")

    use_autocast = device.type == "cuda"
    t0 = time.perf_counter()
    for idx, lbl in enumerate(todo, 1):
        feats = {k: v.to(device, non_blocking=True) for k, v in all_feats[lbl].items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            s_inputs = model.input_embedder(feats)
            s_init = model.s_init(s_inputs)
            z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
            rel_pos = model.rel_pos(feats)
            z_init = z_init + rel_pos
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
                    z = z + model.template_module(z, feats, pair_mask, use_kernels=model.use_kernels)
                z = z + model.msa_module(z, s_inputs, feats, use_kernels=model.use_kernels)
                s, z = model.pairformer_module(
                    s, z, mask=mask, pair_mask=pair_mask, use_kernels=model.use_kernels
                )

        out = {
            "s_trunk": s.to(torch.bfloat16).cpu(),
            "z_trunk": z.to(torch.bfloat16).cpu(),
            "s_inputs": s_inputs.to(torch.bfloat16).cpu(),
            "rel_pos": rel_pos.to(torch.bfloat16).cpu(),
        }
        dst = trunk_cache_dir / f"{lbl}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(out, tmp)
        os.replace(tmp, dst)

        if idx % 20 == 0 or idx == len(todo):
            dt = time.perf_counter() - t0
            vram = (
                f", VRAM={torch.cuda.max_memory_allocated(device) / 1e9:.2f}GB"
                if device.type == "cuda"
                else ""
            )
            print(
                f"  [{idx:3d}/{len(todo)}] cached {lbl} ({dt:.1f}s elapsed, {dt / idx:.2f}s/lig{vram})",
                flush=True,
            )

    del model, all_feats
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Trunk Precompute] Done in {time.perf_counter() - t0:.1f}s", flush=True)


def load_base_boltz2_diff_only(
    boltz2_ckpt: Path,
    device: torch.device,
    recycling_steps: int = 3,
    use_kernels: bool = True,
) -> Any:
    """Load Boltz-2 and place only diffusion_conditioning + structure_module on device."""
    _configure_rdkit_and_torch()
    model = _load_boltz2_checkpoint(
        boltz2_ckpt,
        recycling_steps=recycling_steps,
        use_kernels=use_kernels,
    )
    for mod in model.modules():
        if hasattr(mod, "activation_checkpointing"):
            mod.activation_checkpointing = False

    model.diffusion_conditioning.to(device)
    model.structure_module.to(device)
    return model


def smooth_lddt_pli_loss(
    pred_coords: torch.Tensor,
    true_coords: torch.Tensor,
    lig_mask: torch.Tensor,
    prot_mask: torch.Tensor,
    cutoff: float = 15.0,
) -> torch.Tensor:
    """Differentiable protein-ligand interface lDDT loss over pairs within ``cutoff`` A."""
    lig_idx = torch.where(lig_mask[0] > 0.5)[0]
    prot_idx = torch.where(prot_mask[0] > 0.5)[0]
    if lig_idx.numel() == 0 or prot_idx.numel() == 0:
        return pred_coords.new_tensor(0.0)
    p_lig = pred_coords[:, lig_idx, :]
    p_prot = pred_coords[:, prot_idx, :]
    t_lig = true_coords[:, lig_idx, :]
    t_prot = true_coords[:, prot_idx, :]
    d_pred = torch.cdist(p_lig, p_prot)
    d_true = torch.cdist(t_lig, t_prot)
    pair_mask = (d_true < cutoff).float()
    diff = (d_true - d_pred).abs()
    eps = (
        torch.sigmoid(0.5 - diff)
        + torch.sigmoid(1.0 - diff)
        + torch.sigmoid(2.0 - diff)
        + torch.sigmoid(4.0 - diff)
    ) * 0.25
    lddt_pli = (eps * pair_mask).sum(dim=(-1, -2)) / pair_mask.sum(dim=(-1, -2)).clamp_min(1.0)
    return (1.0 - lddt_pli).mean()


def forward_diff_step(
    model: Any,
    feats: dict[str, torch.Tensor],
    trunk: dict[str, torch.Tensor],
    gt_rec: dict[str, Any],
    device: torch.device,
    multiplicity: int,
    fixed_sigmas: list[float] | None = None,
    train_mode: bool = True,
) -> dict[str, torch.Tensor]:
    """Run one diffusion denoising forward pass with pocket-locked EDM + lDDT-PLI loss."""
    from boltz.model.loss.diffusionv2 import smooth_lddt_loss, weighted_rigid_align
    from boltz.model.modules.utils import center_random_augmentation

    n_pad = int(feats["atom_pad_mask"].shape[1])
    n_atoms = int(gt_rec["n_atoms"])
    lig_a0 = int(gt_rec["lig_a0"])
    lig_na = int(gt_rec["lig_na"])

    s_trunk = trunk["s_trunk"].to(device, non_blocking=True)
    z_trunk = trunk["z_trunk"].to(device, non_blocking=True)
    s_inputs = trunk["s_inputs"].to(device, non_blocking=True)
    rel_pos = trunk["rel_pos"].to(device, non_blocking=True)

    use_autocast = device.type == "cuda"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
        q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = model.diffusion_conditioning(
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=rel_pos,
            feats=feats,
        )

    diffusion_conditioning = {
        "q": q,
        "c": c,
        "to_keys": to_keys,
        "atom_enc_bias": atom_enc_bias,
        "atom_dec_bias": atom_dec_bias,
        "token_trans_bias": token_trans_bias,
    }

    base_coords = torch.zeros((n_pad, 3), dtype=torch.float32, device=device)
    base_coords[:n_atoms] = gt_rec["coords"].to(device)
    sym_all = gt_rec["lig_sym_coords"].to(device)

    gt_list = []
    for _ in range(multiplicity):
        c_m = base_coords.clone()
        if train_mode and sym_all.shape[0] > 1:
            c_m[lig_a0 : lig_a0 + lig_na] = sym_all[random.randrange(sym_all.shape[0])]
        gt_list.append(c_m)
    atom_coords = torch.stack(gt_list, dim=0)

    resolved_1 = torch.zeros((n_pad,), dtype=torch.float32, device=device)
    resolved_1[:n_atoms] = gt_rec["resolved"].float().to(device)
    lig_1 = torch.zeros((n_pad,), dtype=torch.float32, device=device)
    lig_1[:n_atoms] = gt_rec["is_ligand"].float().to(device)
    pock_1 = torch.zeros((n_pad,), dtype=torch.float32, device=device)
    pock_1[:n_atoms] = (gt_rec["is_pocket"] & gt_rec["resolved"]).float().to(device)
    prot_1 = resolved_1 * (1.0 - lig_1)
    other_prot_1 = prot_1 * (1.0 - pock_1)

    resolved_m = resolved_1.unsqueeze(0).expand(multiplicity, -1)
    lig_m = lig_1.unsqueeze(0).expand(multiplicity, -1)
    pock_m = pock_1.unsqueeze(0).expand(multiplicity, -1)
    prot_m = prot_1.unsqueeze(0).expand(multiplicity, -1)
    other_prot_m = other_prot_1.unsqueeze(0).expand(multiplicity, -1)

    with torch.amp.autocast("cuda", enabled=False):
        if fixed_sigmas is not None:
            sigmas = torch.tensor(fixed_sigmas[:multiplicity], dtype=torch.float32, device=device)
            aug = False
        else:
            sigmas = model.structure_module.noise_distribution(multiplicity).clamp(0.05, 160.0).to(device)
            aug = True

        atom_coords = center_random_augmentation(atom_coords, resolved_m, augmentation=aug)
        noise = torch.randn_like(atom_coords)
        noised_coords = atom_coords + sigmas[:, None, None] * noise

        denoised_coords = model.structure_module.preconditioned_network_forward(
            noised_coords,
            sigmas,
            network_condition_kwargs={
                "s_inputs": s_inputs.float(),
                "s_trunk": s_trunk.float(),
                "feats": feats,
                "multiplicity": multiplicity,
                "diffusion_conditioning": diffusion_conditioning,
            },
        )

        # Pocket-locked rigid alignment: receptor + 3x pocket, 0x ligand
        align_w = other_prot_m + 3.0 * pock_m
        gt_aligned = weighted_rigid_align(
            atom_coords.detach(),
            denoised_coords.detach(),
            align_w.detach(),
            mask=prot_m.detach(),
        ).to(denoised_coords.dtype)

        sq_err = ((denoised_coords - gt_aligned) ** 2).sum(dim=-1) / 3.0
        mse_lig = (sq_err * lig_m).sum(dim=-1) / lig_m.sum(dim=-1).clamp_min(1.0)
        mse_pock = (sq_err * pock_m).sum(dim=-1) / pock_m.sum(dim=-1).clamp_min(1.0)
        mse_other = (sq_err * other_prot_m).sum(dim=-1) / other_prot_m.sum(dim=-1).clamp_min(1.0)

        w_sigma = model.structure_module.loss_weight(sigmas).clamp(max=10.0)
        loss_edm = ((0.65 * mse_lig + 0.25 * mse_pock + 0.10 * mse_other) * w_sigma).mean()

        lig_rmsd_diag = torch.sqrt((mse_lig * 3.0).clamp_min(1e-8)).mean()

        loss_lddt_pli = smooth_lddt_pli_loss(denoised_coords, atom_coords, lig_m, prot_m, cutoff=15.0)
        loss_lddt_glob = smooth_lddt_loss(
            denoised_coords,
            atom_coords,
            torch.zeros_like(resolved_1).unsqueeze(0),
            coords_mask=resolved_1.unsqueeze(0),
            multiplicity=multiplicity,
        )

        total_loss = 10.0 * loss_edm + 1.0 * loss_lddt_pli + 0.25 * loss_lddt_glob

    return {
        "loss": total_loss,
        "loss_edm": loss_edm.detach(),
        "loss_lddt_pli": loss_lddt_pli.detach(),
        "loss_lddt_glob": loss_lddt_glob.detach(),
        "lig_rmsd_diag": lig_rmsd_diag.detach(),
    }


def _extract_label_list(items: list[Any]) -> list[str]:
    out: list[str] = []
    for it in items:
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, dict):
            lbl = it.get("label") or it.get("target_id") or it.get("name")
            if not lbl:
                raise ValueError(f"Split entry missing label/target_id/name: {it}")
            out.append(str(lbl))
        else:
            raise ValueError(f"Unsupported split entry type: {type(it).__name__}")
    return sorted(out)


def load_cv_split(split_manifest: Path, fold: int | None) -> tuple[list[str], list[str]]:
    """Load train and validation labels from a k-fold or explicit train/val JSON manifest."""
    data = json.loads(split_manifest.read_text(encoding="utf-8"))
    if "folds" in data:
        if fold is None:
            raise ValueError("--fold is required when --split-manifest contains 'folds'")
        folds = data["folds"]
        fold_key = str(fold)
        if fold_key not in folds:
            raise KeyError(f"Fold {fold} not found in {split_manifest} (available: {sorted(folds.keys())})")
        val_ligs = _extract_label_list(folds[fold_key]["val_labels"])
        train_ligs = sorted(
            lbl
            for fid, rec in folds.items()
            if str(fid) != fold_key
            for lbl in _extract_label_list(rec["val_labels"])
        )
    elif "train" in data and "val" in data:
        train_ligs = _extract_label_list(data["train"])
        val_ligs = _extract_label_list(data["val"])
    else:
        raise ValueError(
            f"Split manifest {split_manifest} must contain either 'folds' or ('train', 'val') keys"
        )

    overlap = set(train_ligs) & set(val_ligs)
    assert len(overlap) == 0, f"Train/val leakage detected: {sorted(overlap)[:5]}"
    return train_ligs, val_ligs


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train Boltz-2 diffusion-module LoRA adapters with optional frozen trunk precomputation.",
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML path configuration.")
    ap.add_argument(
        "--boltz2-ckpt",
        type=Path,
        default=None,
        help="Path to base Boltz-2 checkpoint (defaults to checkpoints.boltz2 in config).",
    )
    ap.add_argument(
        "--boltz-cache-dir",
        type=Path,
        default=None,
        help="Optional Boltz-2 cache directory (defaults to parent directory of --boltz2-ckpt).",
    )
    ap.add_argument(
        "--feats-cache",
        type=Path,
        required=True,
        help="Path to pre-featurized complex dictionary (.pt mapping label -> feature dict).",
    )
    ap.add_argument(
        "--gt-coords",
        type=Path,
        default=None,
        help="Path to ground-truth crystal coordinate dictionary (.pt; required for training).",
    )
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Path to JSON scaffold-CV split manifest ('folds' or 'train'/'val'; required for training).",
    )
    ap.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Validation fold index when --split-manifest defines k-fold CV splits.",
    )
    ap.add_argument(
        "--trunk-cache-dir",
        type=Path,
        default=None,
        help="Directory holding cached frozen Pairformer trunks (<label>.pt).",
    )
    ap.add_argument(
        "--precompute-trunk",
        action="store_true",
        help="Precompute missing frozen Pairformer trunks into --trunk-cache-dir before training.",
    )
    ap.add_argument(
        "--precompute-trunk-only",
        action="store_true",
        help="Precompute frozen Pairformer trunks and exit without running LoRA training.",
    )
    ap.add_argument(
        "--overwrite-trunk",
        action="store_true",
        help="Recompute existing trunk cache files when precomputing trunks.",
    )
    ap.add_argument(
        "--recycling-steps",
        type=int,
        default=3,
        help="Number of Pairformer recycling steps for trunk precomputation (default: 3).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for LoRA EMA checkpoints and training history JSON.",
    )
    ap.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25).")
    ap.add_argument("--lr", type=float, default=2.0e-4, help="Peak AdamW learning rate (default: 2e-4).")
    ap.add_argument(
        "--weight-decay",
        type=float,
        default=2e-2,
        help="AdamW weight decay on LoRA A/B weights (default: 2e-2).",
    )
    ap.add_argument(
        "--l2sp-lambda",
        type=float,
        default=0.0,
        help="Optional explicit exact L2-SP penalty coefficient on sum ||W - W_0||_F^2 (default: 0.0).",
    )
    ap.add_argument("--lora-r", type=int, default=32, help="LoRA rank for diffusion modules (default: 32).")
    ap.add_argument("--lora-alpha", type=float, default=64.0, help="LoRA alpha scaling (default: 64.0).")
    ap.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout probability (default: 0.05).")
    ap.add_argument("--multiplicity", type=int, default=8, help="Noise samples per training complex (default: 8).")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4).")
    ap.add_argument("--ema-decay", type=float, default=0.985, help="EMA decay over LoRA parameters (default: 0.985).")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clip threshold (default: 1.0).")
    ap.add_argument("--no-kernels", action="store_true", help="Disable cuEquivariance kernels when loading Boltz-2.")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42).")
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device (default: cuda:0 if available else cpu).",
    )
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    cfg = load_config(args.config)
    work_dir = resolve_path(cfg, "work_dir", default="work")
    boltz2_ckpt = args.boltz2_ckpt or resolve_path(cfg, "checkpoints", "boltz2")
    boltz_cache = args.boltz_cache_dir or boltz2_ckpt.parent
    os.environ.setdefault("BOLTZ_CACHE", str(boltz_cache))

    trunk_cache_dir = args.trunk_cache_dir or (work_dir / "boltz2_trunk_cache")
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_kernels = not args.no_kernels

    if args.precompute_trunk or args.precompute_trunk_only:
        precompute_frozen_trunks(
            feats_cache_path=args.feats_cache,
            trunk_cache_dir=trunk_cache_dir,
            boltz2_ckpt=boltz2_ckpt,
            device=device,
            recycling_steps=args.recycling_steps,
            use_kernels=use_kernels,
            overwrite=args.overwrite_trunk,
        )
        if args.precompute_trunk_only:
            return

    if args.gt_coords is None:
        ap.error("--gt-coords is required unless --precompute-trunk-only is set")
    if args.split_manifest is None:
        ap.error("--split-manifest is required unless --precompute-trunk-only is set")

    fold_id = args.fold if args.fold is not None else 0
    out_dir = args.out_dir or (work_dir / "boltz2_lora" / f"fold{fold_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed + fold_id * 100)
    train_ligs, val_ligs = load_cv_split(args.split_manifest, args.fold)
    tag_prefix = f"Fold {fold_id}" if args.fold is not None else "Split"
    print(f"[{tag_prefix}] Strict split: train={len(train_ligs)}, val={len(val_ligs)}", flush=True)

    t0 = time.perf_counter()
    gt_db = torch.load(args.gt_coords, map_location="cpu", weights_only=False)
    all_feats_raw = torch.load(args.feats_cache, map_location="cpu", weights_only=False)
    all_needed = train_ligs + val_ligs
    feats_db = {
        lbl: {k: v for k, v in all_feats_raw[lbl].items() if k in DIFF_FEAT_KEYS}
        for lbl in all_needed
    }
    del all_feats_raw

    missing_trunks = [lbl for lbl in all_needed if not (trunk_cache_dir / f"{lbl}.pt").is_file()]
    if missing_trunks:
        raise FileNotFoundError(
            f"Missing {len(missing_trunks)} trunk cache file(s) in {trunk_cache_dir} "
            f"(e.g. {missing_trunks[:3]}). Pass --precompute-trunk to generate them."
        )
    trunk_db = {
        lbl: torch.load(trunk_cache_dir / f"{lbl}.pt", map_location="cpu", weights_only=False)
        for lbl in all_needed
    }
    print(
        f"[{tag_prefix}] Loaded features + frozen trunks in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    model = load_base_boltz2_diff_only(
        boltz2_ckpt=boltz2_ckpt,
        device=device,
        recycling_steps=args.recycling_steps,
        use_kernels=use_kernels,
    )
    counts = inject_boltz2_lora_v2(
        model,
        n_pairformer_top=0,
        r_diff=args.lora_r,
        alpha_diff=args.lora_alpha,
        dropout=args.lora_dropout,
        include_diffusion_cond=True,
        include_score_model=True,
    )
    model.diffusion_conditioning.to(device)
    model.structure_module.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable_params)
    print(
        f"[{tag_prefix}] LoRA (r={args.lora_r}, alpha={args.lora_alpha}, "
        f"wd={args.weight_decay}, l2sp={args.l2sp_lambda}): {counts['linears']}, "
        f"trainable={n_train_p / 1e6:.2f}M params",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )
    steps_per_epoch = math.ceil(len(train_ligs) / max(1, args.grad_accum))
    total_opt_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(10, int(0.06 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = LoRAEMA(model, decay=args.ema_decay)

    @torch.no_grad()
    def run_val(tag: str) -> dict[str, float]:
        model.diffusion_conditioning.eval()
        model.structure_module.eval()
        rng_state = torch.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        torch.manual_seed(12345)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(12345)
        agg: dict[str, list[float]] = {
            k: [] for k in ("loss", "loss_edm", "loss_lddt_pli", "lig_rmsd_diag")
        }
        for lig in val_ligs:
            feats = {k: v.to(device, non_blocking=True) for k, v in feats_db[lig].items()}
            out = forward_diff_step(
                model,
                feats,
                trunk_db[lig],
                gt_db[lig],
                device,
                multiplicity=6,
                fixed_sigmas=[0.3, 0.8, 2.0, 4.0, 8.0, 16.0],
                train_mode=False,
            )
            for k in agg:
                agg[k].append(float(out[k].item()))
        torch.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)
        res = {k: round(float(np.mean(v)), 4) for k, v in agg.items()}
        print(
            f"  [VAL {tag:14s}] loss={res['loss']:.4f} edm={res['loss_edm']:.4f} "
            f"lddt_pli={res['loss_lddt_pli']:.4f} lig_rmsd_diag={res['lig_rmsd_diag']:.3f}A",
            flush=True,
        )
        return res

    history: list[dict[str, Any]] = []
    val0 = run_val("ep00_zeroshot")
    history.append({"epoch": 0, "val_ema": val0})
    best_val_loss = val0["loss"]
    best_epoch = 0
    opt_step = 0
    t_train = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.diffusion_conditioning.train()
        model.structure_module.train()
        order = list(train_ligs)
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_stats: dict[str, list[float]] = {
            k: [] for k in ("loss", "loss_edm", "loss_lddt_pli", "lig_rmsd_diag")
        }
        t_ep = time.perf_counter()

        for i, lig in enumerate(order, 1):
            feats = {k: v.to(device, non_blocking=True) for k, v in feats_db[lig].items()}
            out = forward_diff_step(
                model,
                feats,
                trunk_db[lig],
                gt_db[lig],
                device,
                multiplicity=args.multiplicity,
                fixed_sigmas=None,
                train_mode=True,
            )
            step_loss = out["loss"]
            if args.l2sp_lambda > 0.0:
                step_loss = step_loss + args.l2sp_lambda * compute_l2sp_loss(model, device=device)
            (step_loss / float(args.grad_accum)).backward()
            for k in ep_stats:
                ep_stats[k].append(float(out[k].item()))

            if (i % args.grad_accum == 0) or (i == len(order)):
                if opt_step == 0:
                    gstat = {}
                    for grp in ("diffusion_conditioning", "score_model"):
                        bs = [
                            p
                            for n, p in model.named_parameters()
                            if p.requires_grad and grp in n and ".lora_B" in n
                        ]
                        nz = sum(1 for p in bs if p.grad is not None and p.grad.norm().item() > 0)
                        gstat[grp] = f"{nz}/{len(bs)}"
                    print(f"  [GRAD AUDIT step 1] non-zero lora_B grads: {gstat}", flush=True)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                opt_step += 1

        dt_ep = time.perf_counter() - t_ep
        vram_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
        tr_res = {k: round(float(np.mean(v)), 4) for k, v in ep_stats.items()}
        lr_now = optimizer.param_groups[0]["lr"]

        raw_sd = extract_lora_state_dict(model)
        model.load_state_dict(ema.state_dict(), strict=False)
        val_res = run_val(f"ep{epoch:02d}_ema")
        l2sp_stats = compute_l2sp_penalty(model)
        model.load_state_dict(raw_sd, strict=False)

        print(
            f"[{tag_prefix} | Ep {epoch:2d}/{args.epochs}] ({dt_ep:.1f}s, VRAM={vram_gb:.2f}GB, "
            f"lr={lr_now:.2e}, l2sp={l2sp_stats['total_l2sp_l2']:.2f}) "
            f"tr_loss={tr_res['loss']:.4f} tr_rmsd={tr_res['lig_rmsd_diag']:.3f}A | "
            f"val_loss={val_res['loss']:.4f} val_rmsd={val_res['lig_rmsd_diag']:.3f}A",
            flush=True,
        )
        history.append(
            {
                "epoch": epoch,
                "train": tr_res,
                "val_ema": val_res,
                "l2sp_l2": round(l2sp_stats["total_l2sp_l2"], 4),
                "wall_s": round(dt_ep, 1),
            }
        )

        ckpt_meta = {
            "fold": fold_id,
            "epoch": epoch,
            "lora_cfg": {
                "n_pf_top": 0,
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
            },
            "train_ligands": train_ligs,
            "val_ligands": val_ligs,
            "val_ema": val_res,
            "l2sp_norm": l2sp_stats,
            "ema_state_dict": ema.state_dict(),
        }
        torch.save(ckpt_meta, out_dir / "lora_last_ema.pt")
        if val_res["loss"] < best_val_loss:
            best_val_loss = val_res["loss"]
            best_epoch = epoch
            torch.save(ckpt_meta, out_dir / "lora_best_ema.pt")

    total_min = (time.perf_counter() - t_train) / 60.0
    peak_vram = round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0
    (out_dir / "train_history.json").write_text(
        json.dumps(
            {
                "fold": fold_id,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "total_min": round(total_min, 2),
                "peak_vram_gb": peak_vram,
                "history": history,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[{tag_prefix}] DONE in {total_min:.1f} min! best_ep={best_epoch} "
        f"(val_loss={best_val_loss:.4f}), VRAM={peak_vram:.2f}GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
