#!/usr/bin/env python3
"""Dependency-free alias-safe LoRA adapters, differential parameter groups,
L2-SP regularization, EMA, in-place merging, and Protenix holo-template patches.

Supports both Boltz-2 (top-N Pairformer + DiffusionConditioning + ScoreModel)
and Protenix (top-N Pairformer + DiffusionModule, preserving ``precision``).
"""
from __future__ import annotations

import datetime
import math
import re
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` with frozen base weight + low-rank adapter.

    Initialized with ``lora_B = 0`` so step 0 is bit-identical to the pretrained base
    Linear and exact L2-SP delta norm ``||scaling * (B @ A)||_F^2 == 0.0``.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.precision = getattr(base, "precision", None)

        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        """Differentiable effective weight for callers accessing ``.weight`` directly."""
        delta = (self.lora_B @ self.lora_A) * self.scaling
        return self.base.weight + delta.to(dtype=self.base.weight.dtype)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_in = self.dropout(x)
        if self.precision is not None:
            dev_type = "cuda" if x.is_cuda else "cpu"
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                x_cast = x_in.to(dtype=self.precision)
                xa = F.linear(x_cast, self.lora_A.to(dtype=self.precision))
                delta = F.linear(xa, self.lora_B.to(dtype=self.precision)) * self.scaling
            return out + delta.to(dtype=out.dtype)
        xa = F.linear(x_in, self.lora_A.to(dtype=x_in.dtype))
        delta = F.linear(xa, self.lora_B.to(dtype=x_in.dtype)) * self.scaling
        return out + delta.to(dtype=out.dtype)

    def delta_weight_fro_sq_tensor(self) -> torch.Tensor:
        """Differentiable exact L2-SP squared Frobenius norm ``||scaling * B @ A||_F^2``."""
        b = self.lora_B.float()
        a = self.lora_A.float()
        btb = b.T @ b
        aat = a @ a.T
        return (self.scaling ** 2) * (btb * aat).sum()

    @torch.no_grad()
    def delta_weight_fro_sq(self) -> float:
        """Detached exact L2-SP squared Frobenius norm ``||W - W_0||_F^2``."""
        return float(self.delta_weight_fro_sq_tensor().item())

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Return the underlying ``nn.Linear`` with ``scaling * (B @ A)`` merged in-place."""
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.add_(
            delta_w.to(dtype=self.base.weight.dtype, device=self.base.weight.device)
        )
        return self.base


def _inject_lora_recursive(
    module: nn.Module,
    r: int,
    alpha: float,
    dropout: float,
    min_dim: int = 32,
    min_base_max_abs: float = 0.0,
    _seen: dict[int, LoRALinear] | None = None,
    _skipped_dead: list[str] | None = None,
    _prefix: str = "",
) -> int:
    """Recursively wrap ``nn.Linear`` (``min_dim >= threshold``) in alias-safe ``LoRALinear``."""
    if _seen is None:
        _seen = {}
    replaced = 0
    for name, child in list(module.named_children()):
        full_name = f"{_prefix}.{name}" if _prefix else name
        if isinstance(child, LoRALinear):
            continue
        if isinstance(child, nn.Linear):
            if min(child.in_features, child.out_features) >= min_dim:
                if min_base_max_abs > 0.0:
                    w_max = float(child.weight.detach().float().abs().max().item())
                    if w_max < min_base_max_abs:
                        if _skipped_dead is not None:
                            _skipped_dead.append(full_name)
                        continue
                cid = id(child)
                if cid in _seen:
                    setattr(module, name, _seen[cid])
                else:
                    wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                    _seen[cid] = wrapped
                    setattr(module, name, wrapped)
                    replaced += 1
        else:
            replaced += _inject_lora_recursive(
                child,
                r=r,
                alpha=alpha,
                dropout=dropout,
                min_dim=min_dim,
                min_base_max_abs=min_base_max_abs,
                _seen=_seen,
                _skipped_dead=_skipped_dead,
                _prefix=full_name,
            )
    return replaced


def inject_boltz2_lora_v2(
    model: nn.Module,
    n_pairformer_top: int = 16,
    r_pf: int = 16,
    alpha_pf: float = 32.0,
    r_diff: int = 48,
    alpha_diff: float = 96.0,
    dropout: float = 0.05,
    include_diffusion_cond: bool = True,
    include_score_model: bool = True,
    min_dim: int = 32,
) -> dict[str, Any]:
    """Freeze all Boltz-2 weights and inject group-specific LoRA into Pairformer + Diffusion."""
    for p in model.parameters():
        p.requires_grad_(False)

    counts = {"pairformer": 0, "diffusion_conditioning": 0, "score_model": 0}
    if n_pairformer_top > 0:
        pf_layers = model.pairformer_module.layers
        assert n_pairformer_top <= len(pf_layers), (
            f"n_pairformer_top={n_pairformer_top} > total blocks={len(pf_layers)}"
        )
        for layer in pf_layers[-n_pairformer_top:]:
            counts["pairformer"] += _inject_lora_recursive(
                layer, r=r_pf, alpha=alpha_pf, dropout=dropout, min_dim=min_dim
            )

    if include_diffusion_cond:
        counts["diffusion_conditioning"] += _inject_lora_recursive(
            model.diffusion_conditioning, r=r_diff, alpha=alpha_diff, dropout=dropout, min_dim=min_dim
        )

    if include_score_model:
        counts["score_model"] += _inject_lora_recursive(
            model.structure_module.score_model, r=r_diff, alpha=alpha_diff, dropout=dropout, min_dim=min_dim
        )

    params_by_group = {"pairformer": 0, "diffusion_conditioning": 0, "score_model": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("pairformer_module."):
            params_by_group["pairformer"] += p.numel()
        elif name.startswith("diffusion_conditioning."):
            params_by_group["diffusion_conditioning"] += p.numel()
        elif name.startswith("structure_module.score_model."):
            params_by_group["score_model"] += p.numel()
        else:
            raise RuntimeError(f"Unexpected trainable param outside target groups: {name}")

    return {
        "linears": counts,
        "total_linears": sum(counts.values()),
        "params": params_by_group,
        "total_trainable_params": sum(params_by_group.values()),
    }


def inject_ptx_lora(
    model: nn.Module,
    n_pf_top: int = 16,
    r_pf: int = 16,
    alpha_pf: float = 32.0,
    r_diff: int = 32,
    alpha_diff: float = 64.0,
    dropout: float = 0.05,
    include_diffusion: bool = True,
    min_dim: int = 32,
    min_base_max_abs: float = 1e-4,
) -> dict[str, Any]:
    """Freeze all Protenix weights and inject alias-safe LoRA into live Pairformer + Diffusion linears."""
    for p in model.parameters():
        p.requires_grad_(False)

    seen: dict[int, LoRALinear] = {}
    skipped_dead: list[str] = []
    counts = {"pairformer": 0, "diffusion_module": 0}

    pf_blocks = model.pairformer_stack.blocks
    n_pf_total = len(pf_blocks)
    if n_pf_top > 0:
        assert 1 <= n_pf_top <= n_pf_total, (
            f"n_pf_top={n_pf_top} out of range for {n_pf_total} Pairformer blocks"
        )
        for blk_idx, blk in enumerate(pf_blocks[-n_pf_top:], start=n_pf_total - n_pf_top):
            counts["pairformer"] += _inject_lora_recursive(
                blk,
                r=r_pf,
                alpha=alpha_pf,
                dropout=dropout,
                min_dim=min_dim,
                min_base_max_abs=min_base_max_abs,
                _seen=seen,
                _skipped_dead=skipped_dead,
                _prefix=f"pairformer_stack.blocks.{blk_idx}",
            )

    if include_diffusion:
        counts["diffusion_module"] += _inject_lora_recursive(
            model.diffusion_module,
            r=r_diff,
            alpha=alpha_diff,
            dropout=dropout,
            min_dim=min_dim,
            min_base_max_abs=min_base_max_abs,
            _seen=seen,
            _skipped_dead=skipped_dead,
            _prefix="diffusion_module",
        )

    params_by_group = {"pairformer": 0, "diffusion_module": 0}
    n_pf_frozen = n_pf_total - n_pf_top
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("pairformer_stack.blocks."):
            blk_idx = int(name.split(".")[2])
            assert blk_idx >= n_pf_frozen, f"Frozen Pairformer block {blk_idx} has trainable param: {name}"
            params_by_group["pairformer"] += p.numel()
        elif name.startswith("diffusion_module."):
            params_by_group["diffusion_module"] += p.numel()
        else:
            raise RuntimeError(f"Unexpected trainable param outside target groups: {name}")

    total_unique = sum(p.numel() for _, p in model.named_parameters())
    total_trainable = sum(params_by_group.values())
    return {
        "n_pf_total": n_pf_total,
        "n_pf_frozen": n_pf_frozen,
        "n_pf_top": n_pf_top,
        "linears": counts,
        "total_linears": sum(counts.values()),
        "n_skipped_dead_linears": len(skipped_dead),
        "params": params_by_group,
        "total_trainable_params": total_trainable,
        "total_unique_model_params": total_unique,
        "trainable_pct": round(100.0 * total_trainable / max(total_unique, 1), 3),
    }


def build_lora_param_groups(
    model: nn.Module,
    lr_pf: float = 5e-5,
    lr_diff: float = 2e-4,
    weight_decay: float = 2e-2,
) -> list[dict[str, Any]]:
    """Return AdamW parameter groups with differential learning rates for Pairformer vs Diffusion."""
    pf_params = []
    diff_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("pairformer_module.", "pairformer_stack.")):
            pf_params.append(p)
        elif name.startswith(("diffusion_conditioning.", "structure_module.score_model.", "diffusion_module.")):
            diff_params.append(p)
        else:
            raise RuntimeError(f"Unexpected trainable param: {name}")

    groups: list[dict[str, Any]] = []
    if pf_params:
        groups.append({"name": "pairformer", "params": pf_params, "lr": lr_pf, "weight_decay": weight_decay})
    if diff_params:
        groups.append({"name": "diffusion", "params": diff_params, "lr": lr_diff, "weight_decay": weight_decay})
    assert len(groups) > 0, "No trainable LoRA parameters found"
    return groups


def compute_l2sp_loss(
    model: nn.Module,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Differentiable exact L2-SP trust-region penalty ``sum_l ||W_l - W_{0,l}||_F^2``."""
    seen: set[int] = set()
    terms: list[torch.Tensor] = []
    for mod in model.modules():
        if isinstance(mod, LoRALinear) and id(mod) not in seen:
            seen.add(id(mod))
            terms.append(mod.delta_weight_fro_sq_tensor())
    if not terms:
        if device is None:
            try:
                device = next(model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        return torch.zeros((), device=device, dtype=torch.float32)
    return torch.stack(terms).sum()


@torch.no_grad()
def compute_l2sp_penalty(model: nn.Module) -> dict[str, float]:
    """Compute exact L2-SP delta weight Frobenius norms ``||W - W_0||_F`` per group and total."""
    seen: set[int] = set()
    sq = {"pairformer": 0.0, "diffusion_conditioning": 0.0, "score_model": 0.0, "diffusion_module": 0.0}
    for name, mod in model.named_modules():
        if not isinstance(mod, LoRALinear) or id(mod) in seen:
            continue
        seen.add(id(mod))
        val = mod.delta_weight_fro_sq()
        if name.startswith(("pairformer_module.", "pairformer_stack.")):
            sq["pairformer"] += val
        elif name.startswith("diffusion_conditioning."):
            sq["diffusion_conditioning"] += val
        elif name.startswith("structure_module.score_model."):
            sq["score_model"] += val
        elif name.startswith("diffusion_module."):
            sq["diffusion_module"] += val
    total_sq = sum(sq.values())
    return {
        "total_l2sp_sq": total_sq,
        "total_l2sp_l2": math.sqrt(max(total_sq, 0.0)),
        "pf_l2sp_l2": math.sqrt(max(sq["pairformer"], 0.0)),
        "diff_cond_l2sp_l2": math.sqrt(max(sq["diffusion_conditioning"], 0.0)),
        "score_l2sp_l2": math.sqrt(max(sq["score_model"], 0.0)),
        "diff_mod_l2sp_l2": math.sqrt(max(sq["diffusion_module"], 0.0)),
    }


def extract_lora_state_dict(
    model: nn.Module,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Extract unique LoRA parameters (deduplicated across aliased modules)."""
    sd = {
        k: p.detach().cpu().clone()
        for k, p in model.named_parameters()
        if ".lora_A" in k or ".lora_B" in k
    }
    if meta is None:
        return sd
    payload = dict(meta)
    payload["lora_state_dict"] = sd
    return payload


def load_lora_state_dict(model: nn.Module, lora_sd: dict[str, Any]) -> None:
    """Load unique LoRA parameters cleanly and verify 100% key coverage."""
    if "ema_state_dict" in lora_sd and isinstance(lora_sd["ema_state_dict"], dict):
        sd = lora_sd["ema_state_dict"]
    elif "lora_state_dict" in lora_sd and isinstance(lora_sd["lora_state_dict"], dict):
        sd = lora_sd["lora_state_dict"]
    else:
        sd = lora_sd
    _, unexpected = model.load_state_dict(sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected LoRA keys: {unexpected[:5]}"
    unique_lora_keys = {k for k, _ in model.named_parameters() if ".lora_A" in k or ".lora_B" in k}
    truly_missing = sorted(unique_lora_keys - set(sd.keys()))
    assert len(truly_missing) == 0, f"Missing unique LoRA keys: {truly_missing[:5]}"


def get_lora_scaling_for_module(full_name: str, lora_cfg: dict[str, Any]) -> float:
    """Resolve exact LoRA scaling (``alpha / r``) for split or uniform configs."""
    if "r_pf" in lora_cfg and "r_diff" in lora_cfg:
        if full_name.startswith(("pairformer_module.", "pairformer_stack.")):
            return float(lora_cfg["alpha_pf"]) / float(lora_cfg["r_pf"])
        return float(lora_cfg["alpha_diff"]) / float(lora_cfg["r_diff"])
    return float(lora_cfg["alpha"]) / float(lora_cfg["r"])


@torch.no_grad()
def merge_lora_into_base(model: nn.Module, _seen: dict[int, nn.Linear] | None = None) -> int:
    """In-place merge every unique ``LoRALinear`` back into plain ``nn.Linear`` (alias-safe)."""
    if _seen is None:
        _seen = {}
    merged = 0
    for name, child in list(model.named_children()):
        if isinstance(child, LoRALinear):
            cid = id(child)
            if cid in _seen:
                setattr(model, name, _seen[cid])
            else:
                lin = child.merged_linear()
                _seen[cid] = lin
                setattr(model, name, lin)
                merged += 1
        else:
            merged += merge_lora_into_base(child, _seen=_seen)
    return merged


class LoRAEMA:
    """Exponential moving average over unique trainable LoRA parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().float().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        assert set(sd.keys()) == set(self.shadow.keys()), "EMA state_dict key mismatch"
        for k, v in sd.items():
            self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=torch.float32))

    def export_lora_ckpt(
        self,
        model: nn.Module,
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Export checkpoint payload with metadata, raw LoRA weights, and EMA weights."""
        payload = extract_lora_state_dict(model, meta=dict(meta) if meta is not None else {})
        payload["ema_state_dict"] = self.state_dict()
        return payload


def install_holo_template_patches(use_mc_coupling: bool = True) -> None:
    """In-memory Protenix patches for local protein-only pre-cutoff holo templates."""
    from protenix.data.template import template_parser, template_utils
    from protenix.model.modules.pairformer import TemplateEmbedder

    template_utils.TemplateHitFilter.prefilter = (
        lambda self, q, h, d: template_utils.PrefilterResult(True)
    )

    def _flex_pdb_id_and_chain(hit: Any) -> tuple[str, str]:
        m = re.match(r"([a-zA-Z\d]{4,16})_([a-zA-Z0-9.]+)", hit.name)
        if not m:
            raise ValueError(f"Invalid hit name format: {hit.name}")
        return m.group(1).lower(), m.group(2)

    template_parser.get_pdb_id_and_chain = _flex_pdb_id_and_chain
    template_utils.get_pdb_id_and_chain = _flex_pdb_id_and_chain

    if not hasattr(TemplateEmbedder, "_orig_forward_ptx_lora"):
        TemplateEmbedder._orig_forward_ptx_lora = TemplateEmbedder.forward

    if use_mc_coupling:
        def _patched_forward(
            self: Any,
            input_feature_dict: dict[str, Any],
            z: torch.Tensor,
            pair_mask: torch.Tensor | None = None,
            triangle_attention: str = "torch",
            triangle_multiplicative: str = "torch",
            inplace_safe: bool = False,
            chunk_size: Optional[int] = None,
        ) -> torch.Tensor:
            if "template_aatype" not in input_feature_dict or self.n_blocks < 1:
                return 0
            num_residues = z.shape[0]
            multichain_mask = z.new_ones((num_residues, num_residues))
            num_templates = input_feature_dict["template_aatype"].shape[0]
            query_num_channels = z.shape[-1]

            if pair_mask is None:
                pair_mask = z.new_ones(z.shape[:-1])

            z = self.layernorm_z(z)
            u = 0
            for template_id in range(num_templates):
                u = u + self.single_template_forward(
                    template_id=template_id,
                    input_feature_dict=input_feature_dict,
                    z=z,
                    pair_mask=pair_mask,
                    multichain_mask=multichain_mask,
                    triangle_attention=triangle_attention,
                    triangle_multiplicative=triangle_multiplicative,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
            u = u / (1e-7 + num_templates)
            u = self.linear_no_bias_u(self.relu(u))
            assert u.shape == (num_residues, num_residues, query_num_channels)
            return u

        TemplateEmbedder.forward = _patched_forward
    else:
        TemplateEmbedder.forward = TemplateEmbedder._orig_forward_ptx_lora


def configure_template_dataloader(
    dataloader: Any,
    max_template_date: str = "2025-06-30",
    zero_center_positions: bool = False,
) -> None:
    """Configure Protenix dataloader template cutoff date and inter-chain frame preservation."""
    ds = getattr(dataloader, "dataset", dataloader)
    otf = getattr(ds, "online_template_featurizer", None)
    if otf is None:
        return
    dt = datetime.datetime.strptime(max_template_date, "%Y-%m-%d")
    if hasattr(otf, "_max_template_date"):
        otf._max_template_date = dt
    if hasattr(otf, "max_template_date"):
        otf.max_template_date = max_template_date
    if hasattr(otf, "_zero_center_positions"):
        otf._zero_center_positions = bool(zero_center_positions)
    if hasattr(otf, "_hit_processor") and otf._hit_processor is not None:
        otf._hit_processor._zero_center_positions = bool(zero_center_positions)
