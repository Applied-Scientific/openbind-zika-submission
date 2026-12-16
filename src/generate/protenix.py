#!/usr/bin/env python3
"""Protenix co-folding generator supporting:
  1. Multi-seed closed-conformation template co-folding with cross-chain template coupling.
  2. K=4 analog-matched multi-crystal closed-conformation conditioning with PDB-chain
     deduplication (preventing identical-sequence collapse across Zika crystal templates).
  3. Optional 3D crystal-ligand MCS coordinate guidance (x0_pull or RePaint) with batched
     float64 Kabsch alignment on active-site NS3 CA anchors and release below sigma_release.
  4. Optional LoRA checkpoint merging and patched ProtenixProjector2610 chirality/ring polish.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import os
import re
import shutil
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Optional

import gemmi
import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.common.lora import get_lora_scaling_for_module
from src.common.proj2610 import Proj2610Config, ProtenixProjector2610

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DEFAULT_MODEL_NAME = "protenix_base_20250630_v1.0.0"
_PT = Chem.GetPeriodicTable()

ARM_SPECS: dict[str, dict[str, Any]] = {
    "unguided_denovo": {"guide_type": "none", "w": 0.0, "sigma_hi": 0.0, "sigma_release": 0.0},
    "mcs_x0pull_w05_r20": {"guide_type": "x0_pull", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0},
    "mcs_x0pull_w07_r10": {"guide_type": "x0_pull", "w": 0.70, "sigma_hi": 40.0, "sigma_release": 1.0},
    "mcs_x0pull_w03_r30": {"guide_type": "x0_pull", "w": 0.35, "sigma_hi": 40.0, "sigma_release": 3.0},
    "mcs_repaint_a05_r20": {"guide_type": "repaint", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0},
}


# ---------------------------------------------------------------------------
# In-memory Protenix template & K=4 deduplication patches (zero upstream edits)
# ---------------------------------------------------------------------------

def install_multichain_template_patches(use_mc_coupling: bool = True) -> None:
    """Install in-memory patches for local pre-cutoff closed-conformation templates."""
    from protenix.data.template import template_parser, template_utils
    from protenix.model.modules.pairformer import TemplateEmbedder

    template_utils.TemplateHitFilter.prefilter = (
        lambda self, q, h, d: template_utils.PrefilterResult(True)
    )

    def _flex_pdb_id_and_chain(hit: Any) -> tuple[str, str]:
        m = re.match(r"([a-zA-Z\d]{4,16})_([a-zA-Z0-9.]+)", hit.name)
        if not m:
            raise ValueError(f"Invalid template hit name: {hit.name}")
        return m.group(1).lower(), m.group(2)

    template_parser.get_pdb_id_and_chain = _flex_pdb_id_and_chain
    template_utils.get_pdb_id_and_chain = _flex_pdb_id_and_chain

    if not hasattr(TemplateEmbedder, "_orig_forward_clean"):
        TemplateEmbedder._orig_forward_clean = TemplateEmbedder.forward

    if use_mc_coupling:
        def _patched_forward(
            self: Any,
            input_feature_dict: dict[str, Any],
            z: torch.Tensor,
            pair_mask: torch.Tensor = None,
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
        TemplateEmbedder.forward = TemplateEmbedder._orig_forward_clean


def install_k4_distinct_pdb_patch() -> None:
    """Deduplicate template hits by PDB_chain rather than identical amino-acid sequence
    so K=4 distinct closed-conformation Zika crystals populate all 4 template slots."""
    from protenix.data.template import template_utils

    def _get_templates_by_pdb(
        self: Any, sequence_uid: Any, query_sequence: str, hits: list[Any], max_template_date: Any = None
    ) -> tuple[Any, dict[str, Any]]:
        cutoff = self._max_template_date
        if max_template_date:
            cutoff = (
                dt.datetime.strptime(max_template_date, "%Y-%m-%d")
                if isinstance(max_template_date, str)
                else max_template_date
            )
        valid_hits, errors, warnings_l = [], [], []
        for hit in hits:
            res = self._hit_filter.prefilter(query_sequence, hit, cutoff)
            if res.valid:
                valid_hits.append(hit)
            if res.error:
                errors.append(res.error)
            if res.warning:
                warnings_l.append(res.warning)
        deduped, seen_name = [], set()
        for hit in valid_hits:
            key = hit.name.split()[0].lower()
            if key not in seen_name:
                deduped.append(hit)
                seen_name.add(key)
        max_to_collect = self._max_hits if self._max_hits is not None else min(4, len(deduped))
        features, final_hits, last_track = [], [], {}
        for hit in deduped:
            if len(features) >= max_to_collect:
                break
            res, track = self._hit_processor.process(
                query_sequence,
                hit,
                cutoff,
                self._release_dates,
                self._obsolete_pdbs,
                self._strict_error_check,
            )
            last_track = track
            if res.error:
                errors.append(res.error)
            if res.warning:
                warnings_l.append(res.warning)
            if res.features:
                features.append(res.features)
                final_hits.append(res.hit)
        return template_utils.TemplateSearchResult(features, final_hits, errors, warnings_l), last_track

    template_utils.TemplateHitFeaturizer.get_templates = _get_templates_by_pdb


def configure_template_dataloader(
    dataloader: Any,
    max_template_date: str = "2025-06-30",
    zero_center_positions: bool = False,
) -> None:
    """Configure Protenix online template featurizer date cutoff and frame preservation."""
    ds = getattr(dataloader, "dataset", dataloader)
    otf = getattr(ds, "online_template_featurizer", None)
    if otf is None:
        return
    parsed_dt = dt.datetime.strptime(max_template_date, "%Y-%m-%d")
    if hasattr(otf, "_max_template_date"):
        otf._max_template_date = parsed_dt
    if hasattr(otf, "max_template_date"):
        otf.max_template_date = max_template_date
    if hasattr(otf, "_zero_center_positions"):
        otf._zero_center_positions = bool(zero_center_positions)
    if hasattr(otf, "_hit_processor") and otf._hit_processor is not None:
        otf._hit_processor._zero_center_positions = bool(zero_center_positions)


def verify_interchain_template_features(pid: str, feat: dict[str, Any]) -> dict[str, Any]:
    """Audit that NS2B-NS3 cross-chain template distograms are populated without chain collapse."""
    asym = feat["asym_id"].detach().cpu().numpy()
    pb2d = feat["template_pseudo_beta_mask"][0].detach().cpu().numpy()
    dgram = feat["template_distogram"][0].detach().cpu().numpy()
    has_tpl = np.diag(pb2d) > 0.5
    tpl_chains = np.unique(asym[has_tpl])
    cross_mask = (asym[:, None] != asym[None, :]) & has_tpl[:, None] & has_tpl[None, :]
    n_cross = int(cross_mask.sum())
    if n_cross == 0:
        return {
            "pid": pid,
            "n_tpl_chains": int(len(tpl_chains)),
            "n_cross_pairs": 0,
            "frac_cross_nonzero_dgram": 0.0,
            "frac_cross_bin0": 0.0,
        }
    cross_dgram_sum = dgram[cross_mask].sum(axis=-1)
    frac_nz = float((cross_dgram_sum > 0.5).mean())
    frac_bin0 = float((dgram[cross_mask, 0] > 0.5).mean())
    return {
        "pid": pid,
        "n_tpl_chains": int(len(tpl_chains)),
        "n_cross_pairs": n_cross,
        "frac_cross_nonzero_dgram": round(frac_nz, 4),
        "frac_cross_bin0": round(frac_bin0, 5),
    }


def verify_k4_templates_loaded(tid: str, feat_cpu: dict[str, Any], expected_k: int = 4) -> dict[str, Any]:
    """Assert that K distinct closed-conformation templates are loaded with non-duplicate distograms."""
    n_t = int(feat_cpu["template_aatype"].shape[0])
    if n_t != expected_k:
        raise RuntimeError(f"{tid}: expected K={expected_k} templates loaded, got {n_t}")
    dg = feat_cpu["template_distogram"].detach().cpu().numpy()
    pb = feat_cpu["template_pseudo_beta_mask"].detach().cpu().numpy()
    asym = feat_cpu["asym_id"].detach().cpu().numpy()
    diag_counts = [int((np.diag(pb[i]) > 0.5).sum()) for i in range(n_t)]
    a_counts = [int(((np.diag(pb[i]) > 0.5) & (asym == 0)).sum()) for i in range(n_t)]
    b_counts = [int(((np.diag(pb[i]) > 0.5) & (asym == 1)).sum()) for i in range(n_t)]
    if not all(c >= 25 for c in a_counts) or not all(c >= 100 for c in b_counts):
        raise RuntimeError(f"{tid}: incomplete K={expected_k} template coverage A={a_counts} B={b_counts}")
    pw_diffs = [
        float(np.abs(dg[i] - dg[j]).mean())
        for i in range(n_t)
        for j in range(i + 1, n_t)
    ]
    if pw_diffs and min(pw_diffs) <= 1e-5:
        raise RuntimeError(f"{tid}: duplicate template distograms detected: {pw_diffs}")
    return {
        "n_templates": n_t,
        "diag_counts": diag_counts,
        "min_pw_dgram_l1": round(min(pw_diffs), 6) if pw_diffs else 0.0,
        "max_pw_dgram_l1": round(max(pw_diffs), 6) if pw_diffs else 0.0,
    }


@torch.no_grad()
def merge_lora_checkpoint_into_model(model: nn.Module, ckpt_path: Path) -> int:
    """Merge an EMA LoRA checkpoint in-place into base nn.Linear weights."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema_state_dict", ck.get("lora_state_dict", ck))
    lcfg = ck.get("lora_cfg", {"r": 16, "alpha": 32.0})
    mod_names = sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith(".lora_A")})
    n_merged = 0
    for full_name in mod_names:
        mod = model.get_submodule(full_name)
        if not isinstance(mod, nn.Linear):
            continue
        sc = get_lora_scaling_for_module(full_name, lcfg)
        delta = (sd[f"{full_name}.lora_B"].float() @ sd[f"{full_name}.lora_A"].float()) * sc
        mod.weight.data.add_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
        n_merged += 1
    return n_merged


# ---------------------------------------------------------------------------
# Geometry, Kabsch alignment, diffusion sampling, and confidence scoring
# ---------------------------------------------------------------------------

def kabsch_np(p_src: np.ndarray, q_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p64 = np.asarray(p_src, dtype=np.float64)
    q64 = np.asarray(q_dst, dtype=np.float64)
    pm, qm = p64.mean(0), q64.mean(0)
    h = (p64 - pm).T @ (q64 - qm)
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T
    return rot, qm - pm @ rot.T


@torch.no_grad()
def kabsch_batch_torch(
    p_ref: torch.Tensor,
    q_batch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched float64 Kabsch aligning p_ref (M, 3) onto q_batch (K, M, 3)."""
    k_batch = q_batch.shape[0]
    pm = p_ref.mean(dim=0, keepdim=True)
    pc = (p_ref - pm).unsqueeze(0).expand(k_batch, -1, -1)
    qm = q_batch.mean(dim=1, keepdim=True)
    qc = q_batch - qm
    h = torch.matmul(pc.transpose(-1, -2), qc)
    u, _, vh = torch.linalg.svd(h)
    vt = vh.transpose(-1, -2)
    ut = u.transpose(-1, -2)
    det = torch.linalg.det(torch.matmul(vt, ut))
    signs = torch.where(det >= 0.0, torch.ones_like(det), -torch.ones_like(det))
    diag_mat = torch.eye(3, device=p_ref.device, dtype=torch.float64).unsqueeze(0).repeat(k_batch, 1, 1)
    diag_mat[:, 2, 2] = signs
    rot = torch.matmul(torch.matmul(vt, diag_mat), ut)
    trans = qm.squeeze(1) - torch.matmul(pm.expand(k_batch, -1).unsqueeze(1), rot.transpose(-1, -2)).squeeze(1)
    p_al = torch.matmul(p_ref.unsqueeze(0).expand(k_batch, -1, -1), rot.transpose(-1, -2)) + trans.unsqueeze(1)
    ca_rmsd = torch.sqrt(torch.mean(torch.sum((p_al - q_batch) ** 2, dim=-1), dim=-1) + 1e-12)
    return rot, trans, ca_rmsd


def compute_target_seed(tag: str, tid: str, seed_base: int = 101) -> int:
    digest = hashlib.sha256(f"protenix|{tag}|{tid}|{seed_base}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


@torch.no_grad()
def sample_diffusion_batched(
    model: Any,
    input_feature_dict: dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: Optional[torch.Tensor],
    pair_z: Optional[torch.Tensor],
    p_lm: Optional[torch.Tensor],
    c_l: Optional[torch.Tensor],
    noise_schedule: torch.Tensor,
    eta_list: list[float],
    projector: Optional[ProtenixProjector2610] = None,
    seed: int = 101,
    *,
    guide_type: str = "none",
    w_guide: float = 0.0,
    sigma_hi: float = 40.0,
    sigma_release: float = 2.0,
    pocket_ca_gidx: Optional[np.ndarray] = None,
    ref_pocket_ca_8a15: Optional[np.ndarray] = None,
    mcs_gidx: Optional[np.ndarray] = None,
    mcs_xyz_8a15: Optional[np.ndarray] = None,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    ca_rmsd_gate: float = 3.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Alg. 18 batched diffusion sampler with per-sample eta vector, optional 3D MCS
    coordinate guidance (x0_pull or RePaint), and ProtenixProjector2610 projection."""
    from protenix.model.utils import centre_random_augmentation
    from protenix.utils.seed import seed_everything

    seed_everything(int(seed), deterministic=False)
    k_batch = len(eta_list)
    n_atom = int(input_feature_dict["atom_to_token_idx"].size(-1))
    device = s_inputs.device
    dtype = s_inputs.dtype
    denoise_net = model.diffusion_module
    enable_fusion = model.enable_efficient_fusion
    attn_chunk_size = model.configs.infer_setting.chunk_size

    eta_t = torch.tensor(eta_list, device=device, dtype=torch.float32).reshape(k_batch, 1, 1)
    use_mcs = (
        guide_type != "none"
        and w_guide > 0.0
        and pocket_ca_gidx is not None
        and ref_pocket_ca_8a15 is not None
        and mcs_gidx is not None
        and mcs_xyz_8a15 is not None
        and len(mcs_gidx) > 0
    )
    if use_mcs:
        ca_idx_t = torch.tensor(pocket_ca_gidx, device=device, dtype=torch.long)
        mcs_idx_t = torch.tensor(mcs_gidx, device=device, dtype=torch.long)
        p_ref_t = torch.tensor(ref_pocket_ca_8a15, device=device, dtype=torch.float64)
        x_mcs_t = torch.tensor(mcs_xyz_8a15, device=device, dtype=torch.float64)
    else:
        ca_idx_t = mcs_idx_t = p_ref_t = x_mcs_t = None

    x_l = noise_schedule[0].float() * torch.randn((k_batch, n_atom, 3), device=device, dtype=torch.float32)
    diag_ca_rmsds: list[float] = []
    steps_guided = 0
    steps_gated = 0

    for c_tau_last, c_tau in zip(noise_schedule[:-1], noise_schedule[1:]):
        x_l = centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).float()
        gamma = float(gamma0) if float(c_tau) > gamma_min else 0.0
        t_hat = c_tau_last.float() * (gamma + 1.0)
        delta_noise = torch.sqrt((t_hat**2 - c_tau_last.float() ** 2).clamp(min=0.0))
        x_noisy = x_l + noise_scale_lambda * delta_noise * torch.randn(
            x_l.shape, device=device, dtype=torch.float32
        )
        t_hat_t = t_hat.reshape(1).expand(k_batch)

        x_denoised = denoise_net(
            x_noisy=x_noisy.to(dtype),
            t_hat_noise_level=t_hat_t.to(dtype),
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_z=pair_z,
            p_lm=p_lm,
            c_l=c_l,
            chunk_size=attn_chunk_size,
            inplace_safe=True,
            enable_efficient_fusion=enable_fusion,
        ).float()

        sig_last_f = float(c_tau_last)
        ct = float(c_tau)
        in_window = use_mcs and (sigma_release <= sig_last_f <= sigma_hi)
        x_mcs_al: Optional[torch.Tensor] = None
        valid_mask: Optional[torch.Tensor] = None
        if in_window:
            q_ca = x_denoised[:, ca_idx_t, :].double()
            rot_b, trans_b, ca_rmsd = kabsch_batch_torch(p_ref_t, q_ca)
            valid_mask = ca_rmsd < ca_rmsd_gate
            diag_ca_rmsds.append(float(ca_rmsd.mean().item()))
            if valid_mask.any():
                steps_guided += 1
                x_mcs_al = (
                    torch.matmul(x_mcs_t.unsqueeze(0).expand(k_batch, -1, -1), rot_b.transpose(-1, -2))
                    + trans_b.unsqueeze(1)
                ).float()
            else:
                steps_gated += 1

        if in_window and guide_type == "x0_pull" and x_mcs_al is not None and valid_mask is not None:
            w_eff = float(w_guide) * valid_mask.float().view(k_batch, 1, 1)
            x_denoised[:, mcs_idx_t, :] = (1.0 - w_eff) * x_denoised[:, mcs_idx_t, :] + w_eff * x_mcs_al

        if projector is not None and ct <= projector.cfg.t_thresh:
            x_denoised = projector.project(x_denoised, final_step=False)

        delta = (x_noisy - x_denoised) / t_hat_t[..., None, None]
        dt_step = c_tau.float() - t_hat_t
        x_l = x_noisy + eta_t * dt_step[..., None, None] * delta

        if in_window and guide_type == "repaint" and x_mcs_al is not None and valid_mask is not None:
            a_eff = float(w_guide) * valid_mask.float().view(k_batch, 1, 1)
            x_xtal_noisy = x_mcs_al + c_tau.float() * torch.randn_like(x_mcs_al)
            x_l[:, mcs_idx_t, :] = (1.0 - a_eff) * x_l[:, mcs_idx_t, :] + a_eff * x_xtal_noisy

    if projector is not None:
        x_l = projector.project(x_l, final_step=True)

    diag = {
        "n_steps_guided": steps_guided,
        "n_steps_gated_out": steps_gated,
        "mean_guide_ca_rmsd": round(float(np.mean(diag_ca_rmsds)), 4) if diag_ca_rmsds else None,
    }
    return x_l, diag


@torch.no_grad()
def score_confidence(
    model: Any,
    configs: Any,
    feat: dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: torch.Tensor,
    coords_t: torch.Tensor,
    lig_gidx: np.ndarray,
    chunk_size: int,
    n_cycle: int = 10,
) -> list[dict[str, float]]:
    """Score poses with the native Protenix confidence head."""
    from protenix.model import sample_confidence
    from protenix.utils.torch_utils import autocasting_disable_decorator

    contact_probs = autocasting_disable_decorator(True)(sample_confidence.compute_contact_prob)(
        distogram_logits=model.distogram_head(z_trunk),
        **sample_confidence.get_bin_params(configs.loss.distogram),
    )
    lig_idx_t = torch.as_tensor(lig_gidx, device=coords_t.device, dtype=torch.long)
    lig_asym = int(torch.unique(feat["asym_id"][feat["atom_to_token_idx"][lig_idx_t].long()])[0].item())
    out: list[dict[str, float]] = []
    for s0 in range(0, int(coords_t.shape[0]), 2):
        c_sub = coords_t[s0 : s0 + 2]
        plddt_l, pae_l, pde_l, _ = model.run_confidence_head(
            input_feature_dict=feat,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_mask=None,
            x_pred_coords=c_sub,
            triangle_multiplicative=configs.triangle_multiplicative,
            triangle_attention=configs.triangle_attention,
            inplace_safe=False,
            chunk_size=chunk_size,
        )
        summary_list, _ = autocasting_disable_decorator(True)(
            sample_confidence.compute_full_data_and_summary
        )(
            configs=configs,
            pae_logits=pae_l,
            plddt_logits=plddt_l,
            pde_logits=pde_l,
            contact_probs=contact_probs,
            token_asym_id=feat["asym_id"],
            token_has_frame=feat["has_frame"],
            atom_coordinate=c_sub,
            atom_to_token_idx=feat["atom_to_token_idx"],
            atom_is_polymer=1 - feat["is_ligand"],
            N_recycle=n_cycle,
            interested_atom_mask=None,
            return_full_data=False,
        )
        atom_plddt = autocasting_disable_decorator(True)(sample_confidence.logits_to_score)(
            plddt_l, **sample_confidence.get_bin_params(configs.loss.plddt)
        )
        lig_plddt_v = atom_plddt[:, lig_idx_t].mean(dim=-1).float().cpu().numpy()
        for si, sc in enumerate(summary_list):
            cp_iptm = sc["chain_pair_iptm"].detach().cpu().float().numpy()
            out.append(
                {
                    "lig_plddt": round(float(lig_plddt_v[si]), 5),
                    "iptm_BL": round(
                        float(cp_iptm[lig_asym, 1]) if cp_iptm.shape[0] > 2 else float(sc["iptm"].item()),
                        5,
                    ),
                    "iptm_AL": round(
                        float(cp_iptm[lig_asym, 0]) if cp_iptm.shape[0] > 2 else float(sc["iptm"].item()),
                        5,
                    ),
                    "iptm": round(float(sc["iptm"].item()), 5),
                    "gpde": round(float(sc["gpde"].item()), 5),
                    "ranking_score": round(float(sc["ranking_score"].item()), 5),
                    "has_clash": float(sc["has_clash"].item()),
                }
            )
    return out


def compute_medoid_and_l1avg(
    x_k_np: np.ndarray,
    ca_gidx: np.ndarray,
    lig_gidx: np.ndarray,
    ref_mol: Chem.Mol,
    projector: Optional[ProtenixProjector2610],
    device: torch.device,
) -> dict[str, Any]:
    """Compute symmetry-aware pairwise ligand RMSD medoid and L1-cluster average pose."""
    k_total = x_k_np.shape[0]
    n_lig = ref_mol.GetNumAtoms()
    ref_ca = x_k_np[0, ca_gidx].astype(np.float64)
    ref_lig = x_k_np[0, lig_gidx].astype(np.float64)
    pmask = np.linalg.norm(ref_ca - ref_lig.mean(0), axis=1) <= 10.0
    if int(pmask.sum()) < 20:
        pmask = np.ones(len(ref_ca), dtype=bool)

    mols = []
    for k in range(k_total):
        rot, trans = kabsch_np(x_k_np[k, ca_gidx][pmask], ref_ca[pmask])
        al = x_k_np[k, lig_gidx].astype(np.float64) @ rot.T + trans
        m = Chem.Mol(ref_mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(n_lig)
        for i in range(n_lig):
            conf.SetAtomPosition(i, Point3D(float(al[i, 0]), float(al[i, 1]), float(al[i, 2])))
        m.AddConformer(conf, assignId=True)
        mols.append(m)

    dmat = np.zeros((k_total, k_total), dtype=np.float64)
    for i in range(k_total):
        for j in range(i + 1, k_total):
            dmat[i, j] = dmat[j, i] = float(rdMolAlign.CalcRMS(mols[i], mols[j]))

    med_k = int(np.argmin(dmat.mean(axis=1)))
    mems = [k for k in range(k_total) if dmat[med_k, k] <= 2.50] or [med_k]
    if len(mems) == 1:
        x_l1 = x_k_np[med_k].copy().astype(np.float32)
    else:
        anc_ca = x_k_np[med_k, ca_gidx].astype(np.float64)
        anc_lig = x_k_np[med_k, lig_gidx].astype(np.float64)
        pm = np.linalg.norm(anc_ca - anc_lig.mean(0), axis=1) <= 10.0
        if int(pm.sum()) < 20:
            pm = np.ones(len(anc_ca), dtype=bool)
        syms = [
            list(s)
            for s in ref_mol.GetSubstructMatches(ref_mol, uniquify=False, maxMatches=256)
            if len(s) == n_lig
        ] or [list(range(n_lig))]
        aligned = []
        for k in mems:
            rot, trans = kabsch_np(x_k_np[k, ca_gidx][pm], anc_ca[pm])
            lk = x_k_np[k, lig_gidx].astype(np.float64) @ rot.T + trans
            best_lk, best_dd = lk, 1e9
            for perm in syms:
                cand = lk[perm]
                dd = float(np.sqrt(np.mean(np.sum((cand - anc_lig) ** 2, axis=-1))))
                if dd < best_dd:
                    best_dd, best_lk = dd, cand
            aligned.append(best_lk)
        x_l1 = x_k_np[med_k].copy().astype(np.float32)
        x_l1[lig_gidx] = np.mean(aligned, axis=0).astype(np.float32)
        if projector is not None:
            with torch.no_grad():
                xt = torch.from_numpy(x_l1).unsqueeze(0).to(device=device, dtype=torch.float32)
                x_l1 = projector.project(xt, final_step=True)[0].cpu().numpy().astype(np.float32)

    iu = np.triu_indices(k_total, 1)
    return {
        "med_k": med_k,
        "x_l1_np": x_l1,
        "l1_members": mems,
        "mean_pwrmsd": round(float(dmat[iu].mean()), 4) if len(iu[0]) > 0 else 0.0,
        "frac_within_1p5": round(float((dmat[med_k] <= 1.50).mean()), 4),
    }


def write_sdf_from_coords(
    smi: str,
    lig_coords: np.ndarray,
    lig_elems: np.ndarray,
    out_sdf: Path,
    pose_id: str,
) -> tuple[float, float]:
    """Write heavy-atom ligand SDF verifying exact atom count and element order."""
    tpl = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
    assert tpl is not None and tpl.GetNumAtoms() == len(lig_coords)
    tpl_elems = np.array([a.GetAtomicNum() for a in tpl.GetAtoms()], dtype=np.int64)
    assert np.array_equal(tpl_elems, lig_elems), f"Element order mismatch for {pose_id}"
    mol = Chem.Mol(tpl)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(lig_coords):
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    mol.SetProp("_Name", pose_id)

    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_sdf.with_suffix(".sdf.tmp")
    w = Chem.SDWriter(str(tmp))
    w.write(mol)
    w.close()
    os.replace(tmp, out_sdf)

    lengths = [
        float(np.linalg.norm(lig_coords[b.GetBeginAtomIdx()] - lig_coords[b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
    ]
    return (min(lengths) if lengths else 0.0), (max(lengths) if lengths else 0.0)


def write_protein_only_pdb(cif_path: Path, out_pdb: Path, lig_resname: str) -> int:
    """Write a protein-only PDB receptor stripped of the ligand residue."""
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    for model in st:
        for chain in model:
            drop = [i for i, res in enumerate(chain) if res.name == lig_resname]
            for i in reversed(drop):
                del chain[i]
    st.remove_empty_chains()
    n_atoms = sum(len(r) for m in st for c in m for r in c)
    assert n_atoms > 0, f"Empty receptor for {cif_path}"
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pdb.with_suffix(".pdb.tmp")
    st.write_pdb(str(tmp))
    os.replace(tmp, out_pdb)
    return n_atoms


def build_input_json(
    records: list[dict[str, Any]],
    protein_chains: list[dict[str, Any]],
    out_json: Path,
) -> Path:
    """Build Protenix inference JSON referencing per-target template A3Ms and blind SDF."""
    entries = []
    for rec in records:
        tid = rec.get("target_id", rec["name"])
        seqs = []
        for ci, pc in enumerate(protein_chains):
            seqs.append(
                {
                    "proteinChain": {
                        "sequence": pc["sequence"],
                        "count": 1,
                        "unpairedMsaPath": pc["unpairedMsaPath"],
                        "pairedMsaPath": pc["pairedMsaPath"],
                        "templatesPath": rec["ns2b_a3m"] if ci == 0 else rec["ns3_a3m"],
                    }
                }
            )
        seqs.append({"ligand": {"ligand": f"FILE_{rec['blind_sdf']}", "count": 1}})
        entries.append({"name": tid, "covalent_bonds": [], "sequences": seqs})

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n")
    os.replace(tmp, out_json)
    return out_json


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Protenix closed-template / K=4 analog-conditioned / MCS-guided co-folding."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared inputs manifest JSON.")
    ap.add_argument("--mcs-manifest", type=Path, default=None, help="Optional MCS conditioning manifest JSON.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    ap.add_argument("--mode", choices=["clean", "k4_analog"], default="clean")
    ap.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    ap.add_argument("--lora-ckpt", type=Path, default=None, help="Optional LoRA checkpoint to merge.")
    ap.add_argument("--seeds", type=str, default="101,102,103,104,105")
    ap.add_argument("--etas", type=str, default="1.5,1.5,1.5,1.1,1.1")
    ap.add_argument("--arms", type=str, default="unguided_denovo")
    ap.add_argument("--n-cycle", type=int, default=10)
    ap.add_argument("--n-step", type=int, default=200)
    ap.add_argument("--max-template-date", type=str, default="2025-06-30")
    ap.add_argument("--vdw-scale", type=float, default=0.80)
    ap.add_argument("--score-conf", action="store_true", help="Run native Protenix confidence head.")
    ap.add_argument("--only-targets", type=str, default=None, help="Comma-separated target IDs.")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--kalign-bin", type=str, default=None)
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    manifest_path = args.manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    tpl_cfg = manifest.get("template_info", manifest.get("template_8a15", {}))
    records_all = manifest.get("targets", manifest.get("blind_400", []))
    rec_by_id = {r.get("target_id", r["name"]): r for r in records_all}

    mcs_meta: dict[str, Any] = {}
    mcs_by_id: dict[str, dict[str, Any]] = {}
    if args.mcs_manifest and args.mcs_manifest.is_file():
        mcs_raw = json.loads(args.mcs_manifest.read_text())
        mcs_meta = mcs_raw.get("meta", {})
        for entry in mcs_raw.get("targets", mcs_raw.get("drugs", [])):
            mcs_by_id[entry["target_id"]] = entry

    trunk_seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    eta_list = [float(x.strip()) for x in args.etas.split(",") if x.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown diffusion arm: {a}")

    if args.only_targets:
        wanted = [t.strip() for t in args.only_targets.split(",") if t.strip()]
        records = [rec_by_id[t] for t in wanted if t in rec_by_id]
    else:
        records = [r for i, r in enumerate(records_all) if i % args.num_shards == args.shard_idx]

    out_dir = args.out_dir
    for sub in ("cifs", "poses", "receptors", "manifests"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    todo = []
    for rec in records:
        tid = rec.get("target_id", rec["name"])
        man_p = out_dir / "manifests" / f"{tid}.json"
        if not args.overwrite and man_p.is_file():
            continue
        todo.append(rec)

    print(
        f"[Protenix] mode={args.mode} shard={args.shard_idx}/{args.num_shards} "
        f"seeds={trunk_seeds} etas={eta_list} arms={arms} total={len(records)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[Protenix] All targets already complete.", flush=True)
        return

    from protenix.data.inference.infer_dataloader import get_inference_dataloader
    from protenix.data.utils import save_structure_cif
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import autocasting_disable_decorator, to_device
    from runner.batch_inference import get_default_runner

    install_multichain_template_patches(use_mc_coupling=True)
    if args.mode == "k4_analog":
        install_k4_distinct_pdb_patch()

    kalign_bin = (
        args.kalign_bin
        or (cfg.get("tools", {}).get("kalign_bin") if isinstance(cfg.get("tools"), dict) else None)
        or os.environ.get("KALIGN_BIN")
        or shutil.which("kalign")
        or "kalign"
    )

    in_json = build_input_json(
        todo,
        manifest["protein_chains"],
        out_dir / f"protenix_input_s{args.shard_idx}.json",
    )

    runner = get_default_runner(
        seeds=[trunk_seeds[0]],
        n_cycle=args.n_cycle,
        n_step=args.n_step,
        n_sample=len(eta_list),
        dtype="bf16",
        model_name=args.model_name,
        use_msa=True,
        trimul_kernel="cuequivariance",
        triatt_kernel="cuequivariance",
        enable_cache=True,
        enable_fusion=True,
        enable_tf32=True,
        use_template=True,
        use_rna_msa=False,
        need_atom_confidence=False,
        kalign_binary_path=str(kalign_bin),
        use_tfg_guidance=False,
    )
    if args.lora_ckpt is not None:
        n_merged = merge_lora_checkpoint_into_model(runner.model, args.lora_ckpt)
        print(f"[Protenix] Merged {n_merged} LoRA linears from {args.lora_ckpt}", flush=True)

    configs = runner.configs
    configs.input_json_path = str(in_json)
    configs.dump_dir = str(out_dir / f"raw_dump_s{args.shard_idx}")
    configs.num_workers = 0
    configs.data.template.prot_template_mmcif_dir = tpl_cfg["mmcif_dir"]
    configs.data.template.prot_template_cache_dir = None
    configs.data.template.release_dates_path = tpl_cfg["release_date_cache"]
    configs.data.template.fetch_remote = False

    dataloader = get_inference_dataloader(configs=configs)
    configure_template_dataloader(
        dataloader, max_template_date=args.max_template_date, zero_center_positions=False
    )

    model = runner.model
    device = runner.device
    eval_dtype = torch.bfloat16 if configs.dtype == "bf16" else torch.float32
    proj_cfg = Proj2610Config(vdw_scale=args.vdw_scale)
    ns3_pocket_ri0 = [int(x) for x in mcs_meta.get("ns3_pocket_ri0", [])]
    ref_pocket_ca = (
        np.asarray(mcs_meta["ns3_pocket_ca_xyz_8a15"], dtype=np.float64)
        if "ns3_pocket_ca_xyz_8a15" in mcs_meta
        else None
    )

    for batch_idx, batch in enumerate(dataloader, 1):
        data, atom_array, err = batch[0]
        tid = data["sample_name"]
        rec = rec_by_id[tid]
        if err:
            print(f"  [{batch_idx}/{len(todo)}] {tid} DATALOADER_FAIL: {err}", flush=True)
            continue

        t0 = time.perf_counter()
        try:
            torch.cuda.reset_peak_memory_stats(device)
            feat_cpu = data["input_feature_dict"]
            k4_audit = verify_k4_templates_loaded(tid, feat_cpu, expected_k=4) if args.mode == "k4_analog" else None
            feat = to_device(feat_cpu, device)

            tpl_audit = verify_interchain_template_features(tid, feat)
            assert tpl_audit["n_tpl_chains"] == 2 and tpl_audit["n_cross_pairs"] > 0
            assert tpl_audit["frac_cross_nonzero_dgram"] > 0.99 and tpl_audit["frac_cross_bin0"] < 0.01

            is_lig = feat["is_ligand"].detach().cpu().numpy() > 0.5
            lig_gidx = np.where(is_lig)[0]
            prot_gidx = np.where(~is_lig)[0]
            ca_gidx = np.where((atom_array.atom_name == "CA") & (~is_lig))[0]
            all_elems = np.array(
                [_PT.GetAtomicNumber(str(e).capitalize()) for e in atom_array.element], dtype=np.int64
            )
            lig_resnames = sorted({str(x) for x in atom_array.res_name[lig_gidx]})
            assert len(lig_resnames) == 1
            lig_resname = lig_resnames[0]

            lig_mol = Chem.RemoveAllHs(Chem.SDMolSupplier(rec["blind_sdf"], removeHs=True, sanitize=True)[0])
            rd_elems = np.array([a.GetAtomicNum() for a in lig_mol.GetAtoms()], dtype=np.int64)
            assert len(lig_gidx) == len(rd_elems) and np.array_equal(all_elems[lig_gidx], rd_elems)

            projector = ProtenixProjector2610(
                lig_mol_hfree=lig_mol,
                lig_gidx=lig_gidx,
                prot_gidx=prot_gidx,
                all_atomic_nums=all_elems,
                device=device,
                cfg=proj_cfg,
            )

            # Optional MCS anchor mapping
            pocket_ca_gidx = None
            mcs_gidx = None
            mcs_xyz = None
            if ns3_pocket_ri0 and ref_pocket_ca is not None and tid in mcs_by_id:
                a2t = feat_cpu["atom_to_token_idx"].numpy()
                asym_tok = feat_cpu["asym_id"].numpy()
                res_tok = feat_cpu["residue_index"].numpy()
                ns3_aid = [a for a in sorted(set(asym_tok.tolist())) if int((asym_tok == a).sum()) == 168][0]
                ns3_ri_base = int(res_tok[asym_tok == ns3_aid].min())
                ri0_to_ca = {
                    int(res_tok[int(a2t[ai])]) - ns3_ri_base: int(ai)
                    for ai in ca_gidx
                    if int(asym_tok[int(a2t[ai])]) == ns3_aid
                }
                pocket_ca_gidx = np.array([ri0_to_ca[ri0] for ri0 in ns3_pocket_ri0], dtype=np.int64)
                mcs_entry = mcs_by_id[tid]
                if len(mcs_entry.get("mcs_ref_idx", [])) >= 6:
                    mcs_ref_idx = np.asarray(mcs_entry["mcs_ref_idx"], dtype=np.int64)
                    mcs_gidx = lig_gidx[mcs_ref_idx]
                    mcs_xyz = np.asarray(mcs_entry["mcs_xyz_8a15"], dtype=np.float64)

            n_token = int(feat["residue_index"].shape[-1])
            chunk_size = (
                model._get_dynamic_chunk_size(n_token) if hasattr(model, "_get_dynamic_chunk_size") else 4
            )

            arm_outputs: dict[str, Any] = {}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=eval_dtype):
                feat = model.relative_position_encoding.generate_relp(feat)
                feat = update_input_feature_dict(feat)
                noise_schedule = model.inference_noise_scheduler(
                    N_step=args.n_step, device=device, dtype=eval_dtype
                )

                for arm_name in arms:
                    spec = ARM_SPECS[arm_name]
                    arm_coords: list[np.ndarray] = []
                    arm_confs: list[dict[str, float]] = []
                    pose_tags: list[tuple[int, int, float]] = []
                    gdiag_last: dict[str, Any] = {}

                    for seed in trunk_seeds:
                        seed_everything(seed, deterministic=False)
                        s_inputs, s_trunk, z_trunk = model.get_pairformer_output(
                            input_feature_dict=feat,
                            N_cycle=args.n_cycle,
                            inplace_safe=True,
                            chunk_size=chunk_size,
                            mc_dropout=False,
                        )
                        if model.enable_diffusion_shared_vars_cache:
                            pair_z = autocasting_disable_decorator(configs.skip_amp.sample_diffusion)(
                                model.diffusion_module.diffusion_conditioning.prepare_cache
                            )(feat["relp"], z_trunk, False)
                            p_lm, c_l = autocasting_disable_decorator(configs.skip_amp.sample_diffusion)(
                                model.diffusion_module.atom_attention_encoder.prepare_cache
                            )(
                                ref_pos=feat["ref_pos"],
                                ref_charge=feat["ref_charge"],
                                ref_mask=feat["ref_mask"],
                                ref_element=feat["ref_element"],
                                ref_atom_name_chars=feat["ref_atom_name_chars"],
                                atom_to_token_idx=feat["atom_to_token_idx"],
                                d_lm=feat["d_lm"],
                                v_lm=feat["v_lm"],
                                pad_info=feat["pad_info"],
                                r_l=True,
                                z=pair_z,
                                inplace_safe=False,
                            )
                            z_for_diff = None
                        else:
                            pair_z, p_lm, c_l = None, None, None
                            z_for_diff = z_trunk

                        dseed = compute_target_seed(f"{args.mode}_{arm_name}", tid, seed_base=seed)
                        coords_t, gdiag_last = sample_diffusion_batched(
                            model=model,
                            input_feature_dict=feat,
                            s_inputs=s_inputs,
                            s_trunk=s_trunk,
                            z_trunk=z_for_diff,
                            pair_z=pair_z,
                            p_lm=p_lm,
                            c_l=c_l,
                            noise_schedule=noise_schedule.to(s_inputs.dtype),
                            eta_list=eta_list,
                            projector=projector,
                            seed=dseed,
                            guide_type=spec["guide_type"],
                            w_guide=spec["w"],
                            sigma_hi=spec["sigma_hi"],
                            sigma_release=spec["sigma_release"],
                            pocket_ca_gidx=pocket_ca_gidx,
                            ref_pocket_ca_8a15=ref_pocket_ca,
                            mcs_gidx=mcs_gidx,
                            mcs_xyz_8a15=mcs_xyz,
                        )
                        if args.score_conf:
                            arm_confs.extend(
                                score_confidence(
                                    model,
                                    configs,
                                    feat,
                                    s_inputs,
                                    s_trunk,
                                    z_trunk,
                                    coords_t.float(),
                                    lig_gidx,
                                    chunk_size,
                                    args.n_cycle,
                                )
                            )
                        arr = coords_t.reshape(-1, len(all_elems), 3).float().cpu().numpy()
                        arm_coords.append(arr)
                        for si, eta_val in enumerate(eta_list):
                            pose_tags.append((seed, si, eta_val))
                        del s_inputs, s_trunk, z_trunk, pair_z, p_lm, c_l, coords_t

                    coords_all = np.concatenate(arm_coords, axis=0)
                    sel = compute_medoid_and_l1avg(
                        coords_all, ca_gidx, lig_gidx, lig_mol, projector, device
                    )

                    lig_cif_dir = out_dir / "cifs" / tid / arm_name
                    lig_cif_dir.mkdir(parents=True, exist_ok=True)
                    pose_records: list[dict[str, Any]] = []
                    for idx_p, (seed, si, eta_val) in enumerate(pose_tags):
                        eta_tag = f"e{int(round(eta_val * 10))}"
                        pose_id = f"{tid}__{arm_name}__seed{seed}_{eta_tag}_s{si}"
                        cif_p = lig_cif_dir / f"{pose_id}.cif"
                        tmp_cif = lig_cif_dir / f".{pose_id}.tmp.cif"
                        save_structure_cif(
                            atom_array=atom_array,
                            pred_coordinate=torch.from_numpy(coords_all[idx_p]),
                            output_fpath=str(tmp_cif),
                            entity_poly_type=data["entity_poly_type"],
                            pdb_id=tid,
                            save_wo_unresolved=False,
                        )
                        os.replace(tmp_cif, cif_p)
                        sdf_p = out_dir / "poses" / f"{pose_id}.sdf"
                        bmin, bmax = write_sdf_from_coords(
                            rec["smiles"], coords_all[idx_p][lig_gidx], all_elems[lig_gidx], sdf_p, pose_id
                        )
                        rec_p = out_dir / "receptors" / f"{pose_id}.pdb"
                        n_rec = write_protein_only_pdb(cif_p, rec_p, lig_resname)
                        p_entry = {
                            "pose_id": pose_id,
                            "ligand": tid,
                            "arm": arm_name,
                            "seed": seed,
                            "eta": eta_val,
                            "sample_idx": si,
                            "is_medoid": idx_p == int(sel["med_k"]),
                            "cif": str(cif_p),
                            "sdf_heavy": str(sdf_p),
                            "receptor_pdb": str(rec_p),
                            "receptor_atoms": n_rec,
                            "min_bond_length": round(bmin, 4),
                            "max_bond_length": round(bmax, 4),
                        }
                        if arm_confs:
                            p_entry.update(arm_confs[idx_p])
                        pose_records.append(p_entry)

                    # Also emit L1-averaged consensus pose
                    l1_id = f"{tid}__{arm_name}__l1avg"
                    l1_cif = lig_cif_dir / f"{l1_id}.cif"
                    tmp_l1 = lig_cif_dir / f".{l1_id}.tmp.cif"
                    save_structure_cif(
                        atom_array=atom_array,
                        pred_coordinate=torch.from_numpy(sel["x_l1_np"]),
                        output_fpath=str(tmp_l1),
                        entity_poly_type=data["entity_poly_type"],
                        pdb_id=tid,
                        save_wo_unresolved=False,
                    )
                    os.replace(tmp_l1, l1_cif)
                    l1_sdf = out_dir / "poses" / f"{l1_id}.sdf"
                    write_sdf_from_coords(
                        rec["smiles"], sel["x_l1_np"][lig_gidx], all_elems[lig_gidx], l1_sdf, l1_id
                    )
                    l1_rec = out_dir / "receptors" / f"{l1_id}.pdb"
                    write_protein_only_pdb(l1_cif, l1_rec, lig_resname)
                    pose_records.append(
                        {
                            "pose_id": l1_id,
                            "ligand": tid,
                            "arm": arm_name,
                            "kind": "l1avg",
                            "cif": str(l1_cif),
                            "sdf_heavy": str(l1_sdf),
                            "receptor_pdb": str(l1_rec),
                        }
                    )

                    arm_outputs[arm_name] = {
                        "med_k": sel["med_k"],
                        "mean_pwrmsd": sel["mean_pwrmsd"],
                        "frac_within_1p5": sel["frac_within_1p5"],
                        "guide_diag": gdiag_last,
                        "poses": pose_records,
                    }

            peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            wall_s = round(time.perf_counter() - t0, 2)
            payload = {
                "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ligand": tid,
                "input_smiles": rec["smiles"],
                "mode": args.mode,
                "model_name": args.model_name,
                "trunk_seeds": trunk_seeds,
                "eta_list": eta_list,
                "tpl_audit": tpl_audit,
                "k4_audit": k4_audit,
                "proj_summary": projector.summary,
                "wall_s": wall_s,
                "peak_vram_gb": peak_gb,
                "arms": arm_outputs,
            }
            man_dst = out_dir / "manifests" / f"{tid}.json"
            tmp_man = man_dst.with_suffix(".json.tmp")
            tmp_man.write_text(json.dumps(payload, indent=2) + "\n")
            os.replace(tmp_man, man_dst)
            print(
                f"  [s{args.shard_idx} {batch_idx:3d}/{len(todo):3d}] {tid:20s} OK {wall_s:5.1f}s "
                f"vram={peak_gb:.1f}G arms={list(arm_outputs.keys())}",
                flush=True,
            )
            del feat
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as exc:
            print(
                f"  [s{args.shard_idx} {batch_idx}/{len(todo)}] {tid} FAIL: {exc}\n"
                f"{traceback.format_exc()}",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
