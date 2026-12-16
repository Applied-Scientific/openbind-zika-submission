#!/usr/bin/env python3
"""Boltz-2 co-folding generator supporting:
  1. Zero-shot closed-conformation template co-folding.
  2. Optional LoRA fine-tuned inference (single checkpoint, fast 5-fold weight-swap
     ensemble sharing one frozen Pairformer trunk, or lossless 5-fold weight-space soup).
  3. K=4 analog-matched closed-conformation template conditioning with strict single-chain
     visibility masking (zero inter-chain/ligand template leakage).
  4. Fused 2-regime diffusion (E15 exploitation + optional hot10 CADS TCP/TBP exploration),
     optional 3D crystal-ligand MCS coordinate guidance (x0_pull / RePaint), and patched
     ProtenixProjector2610 chirality/ring-pucker polish.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
import os
import pickle
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional

import gemmi
import numpy as np
import torch
import torch.nn as nn
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign
from rdkit.Geometry import Point3D

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.common.lora import get_lora_scaling_for_module
from src.common.proj2610 import Proj2610Config, ProtenixProjector2610

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", ".*Tensor Cores.*")

LIG_CHAIN = "C"
LIG_KEY = "LIG1"

ARM_SPECS: dict[str, dict[str, Any]] = {
    "unguided_denovo": {"guide_type": "none", "w": 0.0, "sigma_hi": 0.0, "sigma_release": 0.0},
    "mcs_x0pull_w05_r20": {"guide_type": "x0_pull", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0},
    "mcs_x0pull_w07_r10": {"guide_type": "x0_pull", "w": 0.70, "sigma_hi": 40.0, "sigma_release": 1.0},
    "mcs_x0pull_w03_r30": {"guide_type": "x0_pull", "w": 0.35, "sigma_hi": 40.0, "sigma_release": 3.0},
    "mcs_repaint_a05_r20": {"guide_type": "repaint", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0},
}


# ---------------------------------------------------------------------------
# Perturbation controller, Kabsch alignment, and single-chain K=4 masking
# ---------------------------------------------------------------------------

def deterministic_seed(base_seed: int, lig: str, tag: str) -> int:
    h = int(hashlib.sha1(f"{lig}:{tag}".encode("utf-8")).hexdigest()[:8], 16)
    return base_seed + (h % 100_000)


def _cads_perturb_slice(
    y: torch.Tensor,
    gamma: float,
    psi: float,
    eps: torch.Tensor,
    reduce_dims: tuple[int, ...],
) -> torch.Tensor:
    """Variance-preserving CADS conditioning perturbation."""
    y_f = y.float()
    y_mean = y_f.mean(dim=reduce_dims, keepdim=True)
    y_std = y_f.std(dim=reduce_dims, keepdim=True).clamp(min=1e-6)
    y_noisy = math.sqrt(max(1.0 - gamma, 0.0)) * y_f + math.sqrt(max(gamma, 0.0)) * eps
    n_mean = y_noisy.mean(dim=reduce_dims, keepdim=True)
    n_std = y_noisy.std(dim=reduce_dims, keepdim=True).clamp(min=1e-6)
    y_rescaled = (y_noisy - n_mean) / n_std * y_std + y_mean
    return (psi * y_rescaled + (1.0 - psi) * y_noisy).to(y.dtype)


class Fused2RegimePerturbController:
    """Wraps Boltz-2 score_model in BF16 and optionally applies CADS TCP+TBP
    perturbation strictly to the exploration slice [k_e15 : k_e15 + k_hot]."""

    def __init__(
        self,
        score_model: Any,
        feats: dict[str, torch.Tensor],
        k_e15: int,
        k_hot: int,
        device: torch.device,
        sigma_max: float = 0.40,
        psi: float = 0.7,
        t_lo: float = 0.2,
        t_hi: float = 0.6,
    ) -> None:
        from boltz.data import const

        self.score_model = score_model
        self.k_e15 = int(k_e15)
        self.k_hot = int(k_hot)
        self.sigma_max = sigma_max
        self.psi = psi
        self.t_lo = t_lo
        self.t_hi = t_hi
        self.current_weight = 0.0

        self.has_cross = False
        self.lig_idx = torch.empty(0, dtype=torch.long, device=device)
        self.prot_idx = torch.empty(0, dtype=torch.long, device=device)
        self._tcp_eps: Optional[torch.Tensor] = None
        self._tbp_group_size = 6
        self._tbp_lp_eps: dict[int, torch.Tensor] = {}
        self._tbp_pl_eps: dict[int, torch.Tensor] = {}

        if self.k_hot > 0:
            tok_mask = feats["token_pad_mask"][0].bool()
            mol_type = feats["mol_type"][0]
            lig_mask = (mol_type == const.chain_type_ids["NONPOLYMER"]) & tok_mask
            prot_mask = (mol_type == const.chain_type_ids["PROTEIN"]) & tok_mask
            self.lig_idx = torch.where(lig_mask)[0]
            self.prot_idx = torch.where(prot_mask)[0]
            self.has_cross = (self.lig_idx.numel() > 0) and (self.prot_idx.numel() > 0)

            s_out_dim = score_model.s_to_a_linear[0].normalized_shape[0]
            self._tcp_eps = torch.randn(
                (self.k_hot, self.lig_idx.numel(), s_out_dim), device=device, dtype=torch.float32
            )
            if self.has_cross:
                n_layers = len(score_model.token_transformer.layers)
                n_heads = score_model.token_transformer.layers[0].pair_bias_attn.num_heads
                n_groups = (n_layers + self._tbp_group_size - 1) // self._tbp_group_size
                for g in range(n_groups):
                    self._tbp_lp_eps[g] = torch.randn(
                        (self.k_hot, n_heads, self.lig_idx.numel(), self.prot_idx.numel()),
                        device=device,
                        dtype=torch.float32,
                    )
                    self._tbp_pl_eps[g] = torch.randn(
                        (self.k_hot, n_heads, self.prot_idx.numel(), self.lig_idx.numel()),
                        device=device,
                        dtype=torch.float32,
                    )

    def set_step(self, t_frac: float) -> None:
        if self.k_hot > 0 and self.t_lo <= t_frac <= self.t_hi:
            self.current_weight = float((t_frac - self.t_lo) / max(self.t_hi - self.t_lo, 1e-6))
        else:
            self.current_weight = 0.0

    @contextlib.contextmanager
    def active(self):
        ctrl = self
        score_mod = self.score_model
        orig_score_fwd = score_mod.forward
        s0 = self.k_e15

        def wrapped_score_fwd(*args: Any, **kwargs: Any) -> torch.Tensor:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = orig_score_fwd(*args, **kwargs)
            return out.float()

        sc_mod = score_mod.single_conditioner
        orig_sc_fwd = sc_mod.forward

        def wrapped_sc_fwd(*args: Any, **kwargs: Any):
            s, normed_fourier = orig_sc_fwd(*args, **kwargs)
            w = ctrl.current_weight
            if ctrl.k_hot > 0 and w > 0.0 and ctrl.lig_idx.numel() > 0:
                gamma = ctrl.sigma_max * w
                s = s.clone()
                y_hot = s[s0:, ctrl.lig_idx, :]
                s[s0:, ctrl.lig_idx, :] = _cads_perturb_slice(
                    y_hot, gamma, ctrl.psi, ctrl._tcp_eps, reduce_dims=(1, 2)
                )
            return s, normed_fourier

        li_g = pi_g = pi_g2 = li_g2 = None
        if self.k_hot > 0 and self.has_cross:
            li_g, pi_g = torch.meshgrid(self.lig_idx, self.prot_idx, indexing="ij")
            pi_g2, li_g2 = torch.meshgrid(self.prot_idx, self.lig_idx, indexing="ij")

        orig_attn_fwds = []
        for layer_idx, layer in enumerate(score_mod.token_transformer.layers):
            apb = layer.pair_bias_attn
            orig_fwd = apb.forward
            orig_attn_fwds.append((apb, orig_fwd))

            def _make_wrapped(apb_ref: Any, l_idx: int):
                inv_sqrt_d = 1.0 / math.sqrt(apb_ref.head_dim)

                def fast_apb_fwd(s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor, k_in: torch.Tensor, multiplicity: int = 1):
                    bsz = s.shape[0]
                    q = apb_ref.proj_q(s).view(bsz, -1, apb_ref.num_heads, apb_ref.head_dim).transpose(1, 2)
                    k = apb_ref.proj_k(k_in).view(bsz, -1, apb_ref.num_heads, apb_ref.head_dim).transpose(1, 2)
                    v = apb_ref.proj_v(k_in).view(bsz, -1, apb_ref.num_heads, apb_ref.head_dim).transpose(1, 2)
                    bias = apb_ref.proj_z(z)
                    attn = torch.matmul(q, k.transpose(-2, -1)).float() * inv_sqrt_d + bias.float()

                    w = ctrl.current_weight
                    if ctrl.k_hot > 0 and w > 0.0 and ctrl.has_cross:
                        gamma = ctrl.sigma_max * w
                        g = l_idx // ctrl._tbp_group_size
                        b_lp = bias[:, :, li_g, pi_g].expand(ctrl.k_hot, -1, -1, -1)
                        b_pl = bias[:, :, pi_g2, li_g2].expand(ctrl.k_hot, -1, -1, -1)
                        d_lp = _cads_perturb_slice(b_lp, gamma, ctrl.psi, ctrl._tbp_lp_eps[g], (1, 2, 3)) - b_lp
                        d_pl = _cads_perturb_slice(b_pl, gamma, ctrl.psi, ctrl._tbp_pl_eps[g], (1, 2, 3)) - b_pl
                        attn[s0:, :, li_g, pi_g] += d_lp.float()
                        attn[s0:, :, pi_g2, li_g2] += d_pl.float()

                    attn = attn + (1.0 - mask[:, None, None].float()) * (-apb_ref.inf)
                    attn = attn.softmax(dim=-1).to(v.dtype)
                    o = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, -1, apb_ref.c_s)
                    return apb_ref.proj_o(apb_ref.proj_g(s).sigmoid() * o)

                return fast_apb_fwd

            apb.forward = _make_wrapped(apb, layer_idx)

        score_mod.forward = wrapped_score_fwd
        sc_mod.forward = wrapped_sc_fwd
        try:
            yield
        finally:
            score_mod.forward = orig_score_fwd
            sc_mod.forward = orig_sc_fwd
            for apb, orig_fwd in orig_attn_fwds:
                apb.forward = orig_fwd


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
    p_ref: torch.Tensor, q_batch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


def apply_single_chain_k4_mask(feats: dict[str, Any], tid: str, expected_t: int = 4) -> dict[str, int]:
    """Enforce single-chain template visibility across T templates with zero inter-chain leakage."""
    tok_mask = feats["token_pad_mask"][0].bool()
    asym = feats["asym_id"][0]
    is_a = (asym == 0) & tok_mask
    is_b = (asym == 1) & tok_mask
    is_l = (asym == 2) & tok_mask

    vis = feats["visibility_ids"].clone()
    n_t = int(vis.shape[1])
    assert n_t == expected_t, f"{tid}: expected T={expected_t} templates, got {n_t}"
    is_b_bt = ((feats["asym_id"] == 1) & feats["token_pad_mask"].bool())[:, None, :]
    feats["visibility_ids"] = torch.where(is_b_bt, vis + 100, vis)

    v0 = feats["visibility_ids"][0]
    tmlp_pair = (v0[:, :, None] == v0[:, None, :]).float()
    cb_m = feats["template_mask_cb"][0].float()
    eff_cb = (cb_m[:, :, None] * cb_m[:, None, :]) * tmlp_pair

    inter_ab = int(eff_cb[:, is_a, :][:, :, is_b].sum().item())
    inter_al = int(eff_cb[:, is_a, :][:, :, is_l].sum().item())
    inter_bl = int(eff_cb[:, is_b, :][:, :, is_l].sum().item())
    intra_a = int(eff_cb[:, is_a, :][:, :, is_a].sum().item())
    intra_b = int(eff_cb[:, is_b, :][:, :, is_b].sum().item())
    assert inter_ab == 0 and inter_al == 0 and inter_bl == 0, f"{tid}: inter-chain/ligand template leak"
    assert intra_a > 0 and intra_b > 0, f"{tid}: empty intra-chain template mask"
    return {"n_templates": n_t, "intraA_cb": intra_a, "intraB_cb": intra_b, "interAB_cb": inter_ab}


def prepare_k4_inputs(
    items: list[dict[str, Any]],
    work_dir: Path,
    seq_a: str,
    seq_b: str,
    msa_a: str,
    msa_b: str,
    cache_dir: Path,
) -> Path:
    """Generate Boltz-2 K=4 template YAMLs and preprocess them with boltz.main.process_inputs."""
    from boltz.data.types import Manifest
    from boltz.main import process_inputs

    yaml_dir = work_dir / "yamls"
    boltz_dir = work_dir / "boltz_inputs"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    boltz_dir.mkdir(parents=True, exist_ok=True)

    yaml_paths = []
    for it in items:
        tid = it.get("target_id", it["name"])
        cifs = it["template_cifs"]
        y = {
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": seq_a, "msa": msa_a}},
                {"protein": {"id": "B", "sequence": seq_b, "msa": msa_b}},
                {"ligand": {"id": LIG_CHAIN, "smiles": it["smiles"]}},
            ],
            "templates": [
                {"cif": str(c), "chain_id": ["A", "B"], "template_id": ["A", "B"]} for c in cifs
            ],
        }
        yp = yaml_dir / f"{tid}.yaml"
        yp.write_text(yaml.safe_dump(y, sort_keys=False))
        yaml_paths.append(yp)

    man_p = boltz_dir / "processed" / "manifest.json"
    need_proc = True
    if man_p.is_file():
        try:
            done_ids = {r.id for r in Manifest.load(man_p).records}
            if {it.get("target_id", it["name"]) for it in items}.issubset(done_ids):
                need_proc = False
        except Exception:
            need_proc = True
    if need_proc:
        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
        process_inputs(
            data=yaml_paths,
            out_dir=boltz_dir,
            ccd_path=cache_dir / "ccd.pkl",
            mol_dir=cache_dir / "mols",
            msa_server_url="",
            msa_pairing_strategy="greedy",
            use_msa_server=False,
            boltz2=True,
            preprocessing_threads=4,
            max_msa_seqs=8192,
        )
    return boltz_dir / "processed"


# ---------------------------------------------------------------------------
# Boltz-2 model wrapper (zero-shot / LoRA single / 5-fold swap / 5-fold soup)
# ---------------------------------------------------------------------------

class Boltz2Engine:
    """Manages one Boltz-2 instance on GPU with fast LoRA weight swapping or soup merging."""

    def __init__(
        self,
        device: torch.device,
        cache_dir: Path,
        ckpt_mode: str = "zero_shot",
        lora_ckpts: Optional[list[Path]] = None,
    ) -> None:
        from boltz.main import (
            Boltz2DiffusionParams,
            BoltzSteeringParams,
            MSAModuleArgs,
            PairformerArgsV2,
        )
        from boltz.model.models.boltz2 import Boltz2

        self.device = device
        self.ckpt_mode = ckpt_mode
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

        diffusion_params = Boltz2DiffusionParams()
        diffusion_params.step_scale = 1.5
        pairformer_args = PairformerArgsV2()
        msa_args = MSAModuleArgs(subsample_msa=True, num_subsampled_msa=1024, use_paired_feature=True)
        steering_args = BoltzSteeringParams()
        predict_args = {
            "recycling_steps": 3,
            "sampling_steps": 200,
            "diffusion_samples": 4,
            "max_parallel_samples": 4,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        }
        model = Boltz2.load_from_checkpoint(
            str(cache_dir / "boltz2_conf.ckpt"),
            strict=True,
            predict_args=predict_args,
            map_location="cpu",
            diffusion_process_args=asdict(diffusion_params),
            ema=False,
            use_kernels=True,
            pairformer_args=asdict(pairformer_args),
            msa_args=asdict(msa_args),
            steering_args=asdict(steering_args),
        )
        model.eval()
        model.to(device)
        model.setup("predict")
        self.model = model

        self.target_linears: dict[str, nn.Linear] = {}
        self.base_weights: dict[str, torch.Tensor] = {}
        self.fold_merged_weights: dict[int, dict[str, torch.Tensor]] = {}

        if ckpt_mode != "zero_shot" and lora_ckpts:
            ck0 = torch.load(lora_ckpts[0], map_location="cpu", weights_only=False)
            sd0 = ck0["ema_state_dict"]
            mod_names = sorted({k.rsplit(".", 1)[0] for k in sd0 if k.endswith(".lora_A")})
            for full_name in mod_names:
                mod = model.get_submodule(full_name)
                assert isinstance(mod, nn.Linear)
                self.target_linears[full_name] = mod
                self.base_weights[full_name] = mod.weight.data.detach().clone().cpu()

            if ckpt_mode == "soup5":
                delta_sum = {k: torch.zeros_like(w, dtype=torch.float32) for k, w in self.base_weights.items()}
                for p in lora_ckpts:
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    sd = ck["ema_state_dict"]
                    lcfg = ck["lora_cfg"]
                    for full_name in self.base_weights:
                        sc = get_lora_scaling_for_module(full_name, lcfg)
                        delta_sum[full_name] += (sd[f"{full_name}.lora_B"].float() @ sd[f"{full_name}.lora_A"].float()) * sc
                n_ck = float(len(lora_ckpts))
                merged = {
                    k: (w.float() + delta_sum[k] / n_ck).to(dtype=w.dtype)
                    for k, w in self.base_weights.items()
                }
                self.fold_merged_weights[0] = merged
                self.apply_fold(0)
            else:
                for fid, p in enumerate(lora_ckpts):
                    ck = ck0 if fid == 0 else torch.load(p, map_location="cpu", weights_only=False)
                    sd = ck["ema_state_dict"]
                    lcfg = ck["lora_cfg"]
                    merged = {}
                    for full_name, base_w in self.base_weights.items():
                        sc = get_lora_scaling_for_module(full_name, lcfg)
                        delta = (sd[f"{full_name}.lora_B"].float() @ sd[f"{full_name}.lora_A"].float()) * sc
                        merged[full_name] = (base_w.float() + delta).to(dtype=base_w.dtype)
                    self.fold_merged_weights[fid] = merged
                if ckpt_mode == "single_lora":
                    self.apply_fold(0)

    @torch.no_grad()
    def apply_fold(self, fold_id: int) -> None:
        mw = self.fold_merged_weights[fold_id]
        for full_name, mod in self.target_linears.items():
            mod.weight.data.copy_(mw[full_name], non_blocking=True)

    @torch.no_grad()
    def compute_trunk(self, feats: dict[str, torch.Tensor], recycling_steps: int = 3) -> dict[str, torch.Tensor]:
        model = self.model
        with torch.autocast("cuda", dtype=torch.bfloat16):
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
                s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=model.use_kernels)
        return {"s_trunk": s, "z_trunk": z, "s_inputs": s_inputs, "rel_pos": rel_pos}

    @torch.no_grad()
    def build_diffusion_conditioning(
        self, trunk: dict[str, torch.Tensor], feats: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            q, c, to_keys, aeb, adb, ttb = self.model.diffusion_conditioning(
                s_trunk=trunk["s_trunk"],
                z_trunk=trunk["z_trunk"],
                relative_position_encoding=trunk["rel_pos"],
                feats=feats,
            )
        return {
            "s_trunk": trunk["s_trunk"].float(),
            "s_inputs": trunk["s_inputs"].float(),
            "diffusion_conditioning": {
                "q": q,
                "c": c,
                "to_keys": to_keys,
                "atom_enc_bias": aeb,
                "atom_dec_bias": adb,
                "token_trans_bias": ttb,
            },
        }


@torch.no_grad()
def sample_boltz2_diffusion(
    model: Any,
    feats: dict[str, torch.Tensor],
    trunk_cache: dict[str, Any],
    seed: int,
    k_e15: int = 4,
    k_hot: int = 0,
    num_sampling_steps: int = 200,
    *,
    guide_type: str = "none",
    w_guide: float = 0.0,
    sigma_hi: float = 40.0,
    sigma_release: float = 2.0,
    pocket_ca_pad: Optional[np.ndarray] = None,
    ref_pocket_ca_8a15: Optional[np.ndarray] = None,
    mcs_pad: Optional[np.ndarray] = None,
    mcs_xyz_8a15: Optional[np.ndarray] = None,
    ca_rmsd_gate: float = 3.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Boltz-2 diffusion sampler with fused E15+hot10 regimes and optional MCS guidance."""
    from boltz.model.loss.diffusionv2 import weighted_rigid_align
    from boltz.model.modules.utils import compute_random_augmentation

    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))

    diff = model.structure_module
    device = diff.device
    mult = int(k_e15 + k_hot)
    atom_mask = feats["atom_pad_mask"].float().repeat_interleave(mult, 0)
    shape = (*atom_mask.shape, 3)

    sigmas = diff.sample_schedule(num_sampling_steps)
    gammas = torch.where(sigmas > diff.gamma_min, diff.gamma_0, 0.0)
    sigmas_and_gammas = list(zip(sigmas[:-1], sigmas[1:], gammas[1:]))
    atom_coords = sigmas[0] * torch.randn(shape, device=device)

    step_scales = torch.tensor([1.5] * k_e15 + [1.0] * k_hot, device=device, dtype=torch.float32).view(
        mult, 1, 1
    )
    use_mcs = (
        guide_type != "none"
        and w_guide > 0.0
        and pocket_ca_pad is not None
        and ref_pocket_ca_8a15 is not None
        and mcs_pad is not None
        and mcs_xyz_8a15 is not None
        and len(mcs_pad) > 0
    )
    if use_mcs:
        ca_idx_t = torch.tensor(pocket_ca_pad, device=device, dtype=torch.long)
        mcs_idx_t = torch.tensor(mcs_pad, device=device, dtype=torch.long)
        p_ref_t = torch.tensor(ref_pocket_ca_8a15, device=device, dtype=torch.float64)
        x_mcs_t = torch.tensor(mcs_xyz_8a15, device=device, dtype=torch.float64)
    else:
        ca_idx_t = mcs_idx_t = p_ref_t = x_mcs_t = None

    network_condition_kwargs = dict(
        s_trunk=trunk_cache["s_trunk"],
        s_inputs=trunk_cache["s_inputs"],
        feats=feats,
        diffusion_conditioning=trunk_cache["diffusion_conditioning"],
    )
    ctrl = Fused2RegimePerturbController(
        score_model=diff.score_model, feats=feats, k_e15=k_e15, k_hot=k_hot, device=device
    )

    steps_guided = 0
    diag_ca_rmsds: list[float] = []
    with torch.autocast("cuda", enabled=False), ctrl.active():
        for step_idx in range(num_sampling_steps):
            sigma_tm, sigma_t, gamma = sigmas_and_gammas[step_idx]
            random_r, random_tr = compute_random_augmentation(
                mult, device=atom_coords.device, dtype=atom_coords.dtype
            )
            atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
            atom_coords = torch.einsum("bmd,bds->bms", atom_coords, random_r) + random_tr

            sigma_tm_f, sigma_t_f, gamma_f = float(sigma_tm.item()), float(sigma_t.item()), float(gamma.item())
            t_hat = sigma_tm_f * (1.0 + gamma_f)
            steering_t = 1.0 - (step_idx / num_sampling_steps)
            noise_var = (diff.noise_scale**2) * (t_hat**2 - sigma_tm_f**2)
            eps = math.sqrt(max(noise_var, 0.0)) * torch.randn(shape, device=device)
            atom_coords_noisy = atom_coords + eps

            ctrl.set_step(steering_t)
            atom_coords_denoised = diff.preconditioned_network_forward(
                atom_coords_noisy,
                t_hat,
                network_condition_kwargs=dict(multiplicity=mult, **network_condition_kwargs),
            )

            in_window = use_mcs and (sigma_release <= sigma_tm_f <= sigma_hi)
            x_mcs_al: Optional[torch.Tensor] = None
            valid_mask: Optional[torch.Tensor] = None
            if in_window:
                q_ca = atom_coords_denoised[:, ca_idx_t, :].double()
                rot_b, trans_b, ca_rmsd = kabsch_batch_torch(p_ref_t, q_ca)
                valid_mask = ca_rmsd < ca_rmsd_gate
                diag_ca_rmsds.append(float(ca_rmsd.mean().item()))
                if valid_mask.any():
                    steps_guided += 1
                    x_mcs_al = (
                        torch.matmul(x_mcs_t.unsqueeze(0).expand(mult, -1, -1), rot_b.transpose(-1, -2))
                        + trans_b.unsqueeze(1)
                    ).float()

            if in_window and guide_type == "x0_pull" and x_mcs_al is not None and valid_mask is not None:
                w_eff = float(w_guide) * valid_mask.float().view(mult, 1, 1)
                atom_coords_denoised[:, mcs_idx_t, :] = (
                    (1.0 - w_eff) * atom_coords_denoised[:, mcs_idx_t, :] + w_eff * x_mcs_al
                )

            if diff.alignment_reverse_diff:
                atom_coords_noisy = weighted_rigid_align(
                    atom_coords_noisy.float(),
                    atom_coords_denoised.float(),
                    atom_mask.float(),
                    atom_mask.float(),
                ).to(atom_coords_denoised)

            denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
            atom_coords = atom_coords_noisy + step_scales * (sigma_t_f - t_hat) * denoised_over_sigma

            if in_window and guide_type == "repaint" and x_mcs_al is not None and valid_mask is not None:
                a_eff = float(w_guide) * valid_mask.float().view(mult, 1, 1)
                x_xtal_noisy = x_mcs_al + sigma_t_f * torch.randn_like(x_mcs_al)
                atom_coords[:, mcs_idx_t, :] = (
                    (1.0 - a_eff) * atom_coords[:, mcs_idx_t, :] + a_eff * x_xtal_noisy
                )

    if not torch.isfinite(atom_coords).all():
        raise RuntimeError("Non-finite coordinates produced by Boltz-2 diffusion")
    diag = {
        "n_steps_guided": steps_guided,
        "mean_guide_ca_rmsd": round(float(np.mean(diag_ca_rmsds)), 4) if diag_ca_rmsds else None,
    }
    return atom_coords, diag


def build_patched_projector(
    structure: Any,
    boltz_lig_mol: Chem.Mol,
    blind_sdf_path: Path,
    device: torch.device,
    vdw_scale: float = 0.80,
) -> ProtenixProjector2610:
    """Instantiate ProtenixProjector2610 aligned to Boltz-2 unpadded atom indices."""
    ch_c = [c for c in structure.chains if str(c["name"]) == LIG_CHAIN][0]
    lig_a0 = int(ch_c["atom_idx"])
    lig_na = int(ch_c["atom_num"])
    boltz_lig_names = [str(structure.atoms[lig_a0 + k]["name"]).strip() for k in range(lig_na)]
    name_to_st_off = {nm: idx for idx, nm in enumerate(boltz_lig_names)}

    bmol = Chem.RemoveAllHs(Chem.Mol(boltz_lig_mol))
    Chem.SanitizeMol(bmol)
    blind_mol = Chem.RemoveAllHs(Chem.MolFromMolFile(str(blind_sdf_path), removeHs=False, sanitize=True))
    Chem.AssignStereochemistryFrom3D(blind_mol, replaceExistingTags=True)
    Chem.AssignStereochemistry(blind_mol, cleanIt=True, force=True)

    matches = blind_mol.GetSubstructMatches(bmol, uniquify=False, useChirality=True)
    if not matches:
        matches = blind_mol.GetSubstructMatches(bmol, uniquify=False, useChirality=False)
    assert matches, f"Graph match failed between Boltz LIG1 and {blind_sdf_path}"
    m = matches[0]

    ref_mol = Chem.Mol(bmol)
    ref_mol.RemoveAllConformers()
    bconf = blind_mol.GetConformer(0)
    rconf = Chem.Conformer(lig_na)
    for bi in range(lig_na):
        p = bconf.GetAtomPosition(m[bi])
        rconf.SetAtomPosition(bi, Point3D(p.x, p.y, p.z))
    ref_mol.AddConformer(rconf, assignId=True)
    Chem.AssignStereochemistryFrom3D(ref_mol, replaceExistingTags=True)
    Chem.AssignStereochemistry(ref_mol, cleanIt=True, force=True)

    lig_gidx = np.array([lig_a0 + name_to_st_off[a.GetProp("name")] for a in ref_mol.GetAtoms()], dtype=np.int64)
    prot_gidx = np.arange(0, lig_a0, dtype=np.int64)
    all_z = np.full((len(structure.atoms),), 6, dtype=np.int64)
    elem_map = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15, "H": 1}
    for i in range(lig_a0):
        anm = str(structure.atoms[i]["name"]).strip()
        if anm:
            all_z[i] = elem_map.get(anm[0].upper(), 6)
    for bi, atom in enumerate(ref_mol.GetAtoms()):
        all_z[lig_gidx[bi]] = atom.GetAtomicNum()

    return ProtenixProjector2610(
        lig_mol_hfree=ref_mol,
        lig_gidx=lig_gidx,
        prot_gidx=prot_gidx,
        all_atomic_nums=all_z,
        device=device,
        cfg=Proj2610Config(vdw_scale=vdw_scale),
    )


def write_receptor_pdb_from_cif(cif_path: Path, dst_pdb: Path) -> None:
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    model = st[0]
    for ch_name in [c.name for c in model]:
        if ch_name not in ("A", "B"):
            model.remove_chain(ch_name)
    st.remove_hydrogens()
    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_pdb.with_suffix(".pdb.tmp")
    st.write_pdb(str(tmp))
    os.replace(tmp, dst_pdb)


def ligand_mol_from_cif(cif_path: Path, template: Chem.Mol) -> Chem.Mol:
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    coords: dict[str, tuple[float, float, float]] = {}
    for chain in st[0]:
        if chain.name != LIG_CHAIN:
            continue
        for res in chain:
            for atom in res:
                if atom.element == gemmi.Element("H"):
                    continue
                coords[atom.name] = (atom.pos.x, atom.pos.y, atom.pos.z)
    mol = Chem.Mol(template)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, atom in enumerate(mol.GetAtoms()):
        x, y, z = coords[atom.GetProp("name")]
        conf.SetAtomPosition(i, Point3D(x, y, z))
    mol.AddConformer(conf, assignId=True)
    return mol


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Boltz-2 zero-shot, LoRA, K=4 analog-conditioned, and MCS-guided co-folding."
    )
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared targets manifest JSON.")
    ap.add_argument("--processed-dir", type=Path, default=None, help="Preprocessed Boltz-2 inputs directory.")
    ap.add_argument("--boltz-cache", type=Path, default=None, help="Boltz-2 model/CCD cache directory.")
    ap.add_argument("--ckpt-mode", choices=["zero_shot", "single_lora", "ensemble5", "soup5"], default="zero_shot")
    ap.add_argument("--lora-ckpt", type=Path, default=None, help="Single LoRA checkpoint path.")
    ap.add_argument("--lora-dir", type=Path, default=None, help="Directory with fold_0..fold_4 LoRA checkpoints.")
    ap.add_argument("--lora-filename", type=str, default="lora_last_ema.pt")
    ap.add_argument("--k4-templates", action="store_true", help="Build & enforce K=4 single-chain analog templates.")
    ap.add_argument("--arms", type=str, default="unguided_denovo")
    ap.add_argument("--k-e15", type=int, default=4, help="Exploitation (step_scale=1.5) samples per fold.")
    ap.add_argument("--k-hot", type=int, default=0, help="Exploration (step_scale=1.0, CADS) samples per fold.")
    ap.add_argument("--recycling-steps", type=int, default=3)
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--vdw-scale", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-targets", type=str, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    cache_dir = args.boltz_cache or Path(
        os.environ.get("BOLTZ_CACHE") or resolve_path(cfg, "models", "boltz_cache", default="checkpoints/boltz")
    )
    os.environ["BOLTZ_CACHE"] = str(cache_dir)

    manifest_path = args.manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    items_all = manifest.get("targets", manifest.get("blind_400", []))
    allow = {x.strip() for x in args.only_targets.split(",") if x.strip()} if args.only_targets else None
    items = [r for r in items_all if allow is None or r.get("target_id", r["name"]) in allow]
    if args.num_shards > 1:
        items = [r for i, r in enumerate(items) if i % args.num_shards == args.shard_idx]

    out_dir = args.out_dir
    for sub in ("done", "cifs", "poses", "receptors"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    todo = [
        r
        for r in items
        if args.overwrite or not (out_dir / "done" / f"{r.get('target_id', r['name'])}.json").is_file()
    ]
    print(
        f"[Boltz-2] mode={args.ckpt_mode} k4={args.k4_templates} shard={args.shard_idx}/{args.num_shards} "
        f"todo={len(todo)}/{len(items)}",
        flush=True,
    )
    if not todo:
        return

    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Coords, Interface, Manifest, StructureV2
    from boltz.data.write.mmcif import to_mmcif

    if args.k4_templates:
        chains = manifest["protein_chains"]
        proc_dir = prepare_k4_inputs(
            todo,
            out_dir / "k4_prep",
            seq_a=chains[0]["sequence"],
            seq_b=chains[1]["sequence"],
            msa_a=chains[0].get("boltzMsaPath", chains[0]["pairedMsaPath"]),
            msa_b=chains[1].get("boltzMsaPath", chains[1]["pairedMsaPath"]),
            cache_dir=cache_dir,
        )
    else:
        proc_dir = args.processed_dir or resolve_path(
            cfg, "paths", "boltz_processed_dir", default=REPO_ROOT / "work" / "boltz_inputs" / "processed"
        )

    lora_ckpts: list[Path] = []
    if args.ckpt_mode == "single_lora":
        assert args.lora_ckpt is not None
        lora_ckpts = [args.lora_ckpt]
    elif args.ckpt_mode in ("ensemble5", "soup5"):
        assert args.lora_dir is not None
        lora_ckpts = [args.lora_dir / f"fold_{fid}" / args.lora_filename for fid in range(5)]

    device = torch.device("cuda:0")
    engine = Boltz2Engine(
        device=device, cache_dir=cache_dir, ckpt_mode=args.ckpt_mode, lora_ckpts=lora_ckpts
    )
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        assert a in ARM_SPECS, f"Unknown arm: {a}"

    proc_man = Manifest.load(proc_dir / "manifest.json")
    rec_by_id = {r.id: r for r in proc_man.records}
    it_by_id = {r.get("target_id", r["name"]): r for r in todo}
    sub_man = Manifest([rec_by_id[tid] for tid in it_by_id if tid in rec_by_id])
    dm = Boltz2InferenceDataModule(
        manifest=sub_man,
        target_dir=proc_dir / "structures",
        msa_dir=proc_dir / "msa",
        mol_dir=cache_dir / "mols",
        num_workers=2,
        constraints_dir=proc_dir / "constraints",
        template_dir=proc_dir / "templates",
        extra_mols_dir=proc_dir / "mols",
    )

    fold_ids = list(range(len(lora_ckpts))) if args.ckpt_mode == "ensemble5" else [0]
    for idx, batch in enumerate(dm.predict_dataloader(), 1):
        tid = batch["record"][0].id
        it = it_by_id[tid]
        t0 = time.perf_counter()
        feats = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        k4_audit = apply_single_chain_k4_mask(feats, tid, expected_t=4) if args.k4_templates else None

        structure = StructureV2.load(proc_dir / "structures" / f"{tid}.npz").remove_invalid_chains()
        with open(proc_dir / "mols" / f"{tid}.pkl", "rb") as fh:
            extra_mols = pickle.load(fh)
        lig_template = Chem.RemoveAllHs(Chem.Mol(extra_mols[LIG_KEY]))
        Chem.SanitizeMol(lig_template)

        trunk = engine.compute_trunk(feats, recycling_steps=args.recycling_steps)
        pad_mask = feats["atom_pad_mask"][0].bool().cpu().numpy()

        patched_proj = None
        if it.get("blind_sdf") and Path(it["blind_sdf"]).is_file():
            try:
                patched_proj = build_patched_projector(
                    structure, lig_template, Path(it["blind_sdf"]), device, vdw_scale=args.vdw_scale
                )
            except Exception as exc:
                print(f"  [WARN] {tid}: projector init skipped ({exc})", flush=True)

        arm_results: dict[str, Any] = {}
        lig_cif_dir = out_dir / "cifs" / tid
        lig_cif_dir.mkdir(parents=True, exist_ok=True)

        for arm_name in arms:
            spec = ARM_SPECS[arm_name]
            raw_coords_list = []
            pose_tags: list[tuple[int, str, int]] = []

            for fid in fold_ids:
                if args.ckpt_mode == "ensemble5":
                    engine.apply_fold(fid)
                trunk_cache = engine.build_diffusion_conditioning(trunk, feats)
                fseed = deterministic_seed(args.seed, tid, f"{arm_name}_f{fid}")
                coords_pad, _ = sample_boltz2_diffusion(
                    model=engine.model,
                    feats=feats,
                    trunk_cache=trunk_cache,
                    seed=fseed,
                    k_e15=args.k_e15,
                    k_hot=args.k_hot,
                    num_sampling_steps=args.n_steps,
                    guide_type=spec["guide_type"],
                    w_guide=spec["w"],
                    sigma_hi=spec["sigma_hi"],
                    sigma_release=spec["sigma_release"],
                )
                raw_coords_list.append(coords_pad[:, pad_mask, :].detach().float())
                pose_tags.extend([(fid, "E15", k) for k in range(args.k_e15)])
                pose_tags.extend([(fid, "hot10", k) for k in range(args.k_hot)])
                del trunk_cache

            all_coords = torch.cat(raw_coords_list, dim=0)
            if patched_proj is not None:
                all_coords = patched_proj.project(all_coords, final_step=True)
            coords_np = all_coords.detach().cpu().numpy()

            poses_meta = []
            for p_idx, (fid, reg, k) in enumerate(pose_tags):
                pose_id = f"{tid}__{arm_name}__f{fid}_{reg}_{k}"
                xyz = coords_np[p_idx]
                atoms_new = structure.atoms.copy()
                atoms_new["coords"] = xyz
                atoms_new["is_present"] = True
                residues_new = structure.residues.copy()
                residues_new["is_present"] = True
                coords_struct = np.array([(tuple(c),) for c in xyz], dtype=Coords)
                st_out = replace(
                    structure,
                    atoms=atoms_new,
                    residues=residues_new,
                    coords=coords_struct,
                    interfaces=np.array([], dtype=Interface),
                )
                cif_p = lig_cif_dir / f"{pose_id}.cif"
                tmp_c = cif_p.with_suffix(".cif.tmp")
                tmp_c.write_text(to_mmcif(st_out, boltz2=True))
                os.replace(tmp_c, cif_p)

                mol_k = ligand_mol_from_cif(cif_p, lig_template)
                mol_k.SetProp("_Name", pose_id)
                sdf_p = out_dir / "poses" / f"{pose_id}_heavy.sdf"
                tmp_s = sdf_p.with_suffix(".sdf.tmp")
                w = Chem.SDWriter(str(tmp_s))
                w.write(mol_k)
                w.close()
                os.replace(tmp_s, sdf_p)

                rec_p = out_dir / "receptors" / f"{pose_id}_receptor.pdb"
                write_receptor_pdb_from_cif(cif_p, rec_p)

                poses_meta.append(
                    {
                        "pose_id": pose_id,
                        "ligand": tid,
                        "arm": arm_name,
                        "fold": fid,
                        "regime": reg,
                        "sample": k,
                        "cif": str(cif_p),
                        "sdf_heavy": str(sdf_p),
                        "receptor_pdb": str(rec_p),
                    }
                )
            arm_results[arm_name] = {"n_poses": len(poses_meta), "poses": poses_meta}

        wall_s = round(time.perf_counter() - t0, 2)
        marker = out_dir / "done" / f"{tid}.json"
        tmp_j = marker.with_suffix(".json.tmp")
        tmp_j.write_text(
            json.dumps(
                {
                    "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "ligand": tid,
                    "ckpt_mode": args.ckpt_mode,
                    "k4_audit": k4_audit,
                    "wall_s": wall_s,
                    "arms": arm_results,
                },
                indent=2,
            )
            + "\n"
        )
        os.replace(tmp_j, marker)
        print(f"  [B2 {idx:3d}/{len(todo)}] {tid:20s} OK {wall_s:5.1f}s arms={list(arm_results.keys())}", flush=True)

        del trunk, feats
        if idx % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
