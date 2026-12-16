#!/usr/bin/env python3
"""OpenDDE co-folding generator supporting:
  1. Closed-conformation single-chain template base co-folding (OpenDDE v2 or v1 + LoRA).
  2. 3D crystal-consensus MCS coordinate guidance (x0_pull or RePaint) in fp32 diffusion
     with batched float64 Kabsch alignment on active-site NS3 CA anchors and release below
     sigma_release, followed by patched ProtenixProjector2610 chirality/ring projection.
  3. Native OpenDDE v2 trunk pair distance constraints (`distance_constraint: pair`)
     injected into `constraint_embedder` with exact CA-to-ligand satisfaction diagnostics.
  4. Zero-loss stage offloading (trunk -> CPU before fp32 diffusion + confidence head)
     for low peak VRAM execution, plus CPU-only `--dry-run` verification.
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
import tempfile
import time
import warnings
from collections import defaultdict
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

SCRIPT_VERSION = "opendde_generator_v1"
DIFF_CONF_MODULES = ("diffusion_module", "distogram_head", "confidence_head")

ARM_SPECS: dict[str, dict[str, Any]] = {
    "unguided_denovo": {"guide_type": "none", "w": 0.0, "sigma_hi": 0.0, "sigma_release": 0.0, "uses_donor": False},
    "mcs_x0pull_w05_r20": {"guide_type": "x0_pull", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0, "uses_donor": True},
    "mcs_x0pull_w07_r10": {"guide_type": "x0_pull", "w": 0.70, "sigma_hi": 40.0, "sigma_release": 1.0, "uses_donor": True},
    "mcs_x0pull_w03_r30": {"guide_type": "x0_pull", "w": 0.35, "sigma_hi": 40.0, "sigma_release": 3.0, "uses_donor": True},
    "mcs_repaint_a05_r20": {"guide_type": "repaint", "w": 0.50, "sigma_hi": 40.0, "sigma_release": 2.0, "uses_donor": True},
    "pair_trunk": {"guide_type": "pair_trunk", "w": 0.0, "sigma_hi": 0.0, "sigma_release": 0.0, "uses_donor": False},
}


# ---------------------------------------------------------------------------
# Template patches, model loading, and stage offloading
# ---------------------------------------------------------------------------

def get_trunk_module_names(model: nn.Module) -> tuple[str, ...]:
    dc = set(DIFF_CONF_MODULES)
    return tuple(name for name, _ in model.named_children() if name not in dc)


def _move_modules(model: nn.Module, names: tuple[str, ...], device: torch.device) -> None:
    for name in names:
        mod = getattr(model, name, None)
        if mod is not None:
            mod.to(device)


def target_seed(engine: str, tid: str, donor_rank: int = 1) -> int:
    digest = hashlib.sha256(f"opendde_gen_v1|{engine}|{tid}|d{donor_rank}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def compute_config_hash(cfg_obj: dict[str, Any]) -> str:
    blob = json.dumps(cfg_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def install_single_chain_template_patches() -> None:
    """Allow local pre-cutoff protein-only templates while preserving single-chain masking."""
    from opendde.data.template import template_parser, template_utils

    template_utils.TemplateHitFilter.prefilter = (
        lambda self, q, h, d: template_utils.PrefilterResult(True)
    )

    def _flex_pdb_id_and_chain(hit: Any) -> tuple[str, str]:
        m = re.match(r"([a-zA-Z\d]{4,16})_([a-zA-Z0-9.]+)", hit.name)
        if not m:
            raise ValueError(f"Invalid hit name: {hit.name}")
        return m.group(1).lower(), m.group(2)

    template_parser.get_pdb_id_and_chain = _flex_pdb_id_and_chain
    template_utils.get_pdb_id_and_chain = _flex_pdb_id_and_chain


def build_opendde_featurizer(
    configs: Any,
    mmcif_dir: Path,
    release_dates_path: Path,
    tpl_cache_dir: Path,
    kalign_bin: str,
    max_template_date: str = "2025-06-30",
) -> Any:
    """Construct OpenDDE InferenceFeaturizer with local templates and PDB-chain K=4 dedup."""
    from opendde.data.inference.featurizer import InferenceFeaturizer
    from opendde.data.template import template_utils

    tpl_cache_dir.mkdir(parents=True, exist_ok=True)
    configs.use_template = True
    configs.data.template.enable_prot_template = True
    configs.data.template.fetch_remote = False
    configs.data.template.prot_template_mmcif_dir = str(mmcif_dir)
    configs.data.template.prot_template_cache_dir = str(tpl_cache_dir)
    configs.data.template.kalign_binary_path = str(kalign_bin)
    configs.data.template.release_dates_path = str(release_dates_path)

    featurizer = InferenceFeaturizer(configs)
    otf = getattr(featurizer, "online_template_featurizer", None)
    if otf is not None:
        otf._max_template_date = dt.datetime.strptime(max_template_date, "%Y-%m-%d")
        otf._zero_center_positions = False
        if getattr(otf, "_hit_processor", None) is not None:
            otf._hit_processor._zero_center_positions = False

        # Allow K=4 same-sequence Zika templates by deduplicating on PDB_chain
        def _get_templates_by_pdb(sequence_uid: Any, query_sequence: str, hits: list[Any], max_template_date: Any = None):
            cutoff = otf._max_template_date
            valid_hits, errors, warnings_l = [], [], []
            for hit in hits:
                res = otf._hit_filter.prefilter(query_sequence, hit, cutoff)
                if res.valid:
                    valid_hits.append(hit)
            deduped, seen = [], set()
            for hit in valid_hits:
                key = hit.name.split()[0].lower()
                if key not in seen:
                    deduped.append(hit)
                    seen.add(key)
            max_hits = otf._max_hits if otf._max_hits is not None else min(4, len(deduped))
            features, final_hits, last_track = [], [], {}
            for hit in deduped:
                if len(features) >= max_hits:
                    break
                res, track = otf._hit_processor.process(
                    query_sequence, hit, cutoff, otf._release_dates, otf._obsolete_pdbs, otf._strict_error_check
                )
                last_track = track
                if res.features:
                    features.append(res.features)
                    final_hits.append(res.hit)
            return template_utils.TemplateSearchResult(features, final_hits, errors, warnings_l), last_track

        otf.get_templates = _get_templates_by_pdb
    return featurizer


def apply_template_slice_and_audit(
    tid: str,
    feat_dict: dict[str, Any],
    expected_templates: list[str],
    slice_k: int,
) -> dict[str, Any]:
    """Slice template tensors to slice_k (1 or 4) and assert zero inter-chain/ligand leakage."""
    from opendde.model.modules import pairformer as opendde_pairformer

    if slice_k == 1:
        for k in list(feat_dict.keys()):
            if k.startswith("template_") and isinstance(feat_dict[k], torch.Tensor) and feat_dict[k].ndim >= 2:
                feat_dict[k] = feat_dict[k][:1].contiguous()

    asym = feat_dict["asym_id"]
    m_a, m_b, m_l = (asym == 0), (asym == 1), (asym == 2)
    n_slots = int(feat_dict["template_aatype"].shape[0])
    assert n_slots == slice_k, f"{tid}: expected {slice_k} template slots, got {n_slots}"

    pb_a_slots, pb_b_slots = [], []
    for slot_id in range(n_slots):
        pb = feat_dict["template_pseudo_beta_mask"][slot_id]
        pb_a = int(pb.diagonal()[m_a].sum().item())
        pb_b = int(pb.diagonal()[m_b].sum().item())
        pb_l = int(pb.diagonal()[m_l].sum().item())
        assert pb_l == 0, f"{tid} slot {slot_id}: ligand template leak"
        gm = opendde_pairformer._get_template_geometry_mask(feat_dict, slot_id, torch.float32)
        inter_ab = int(gm[m_a][:, m_b].sum().item())
        inter_ba = int(gm[m_b][:, m_a].sum().item())
        assert inter_ab == 0 and inter_ba == 0, f"{tid} slot {slot_id}: inter-chain template leak"
        pb_a_slots.append(pb_a)
        pb_b_slots.append(pb_b)

    return {
        "templates": list(expected_templates),
        "slice_k": slice_k,
        "n_slots": n_slots,
        "pb_a_slots": pb_a_slots,
        "pb_b_slots": pb_b_slots,
        "inter_ab": 0,
    }


def load_opendde_model(
    model_name: str,
    ckpt_path: Path,
    n_cycle: int,
    n_step: int,
    lora_ckpt: Optional[Path] = None,
) -> tuple[nn.Module, Any]:
    """Load OpenDDE v1/v2 checkpoint on CPU and optionally merge a LoRA adapter."""
    from opendde.config.inference import apply_runtime_compatibility, build_inference_config
    from opendde.model.opendde import OpenDDE
    from opendde.model.triangular.layers import skip_weight_init
    from opendde.utils.checkpoint import load_checkpoint_file

    configs = build_inference_config(model_name=model_name, fill_required_with_null=True)
    configs.dtype = "bf16"
    configs.use_msa = True
    configs.use_template = True
    configs.use_rna_msa = False
    configs.model.N_cycle = int(n_cycle)
    configs.sample_diffusion.N_step = int(n_step)
    configs.triangle_multiplicative = "cuequivariance"
    configs.triangle_attention = "cuequivariance"
    configs.enable_efficient_fusion = True
    configs.enable_diffusion_shared_vars_cache = True
    apply_runtime_compatibility(configs)

    with skip_weight_init():
        model = OpenDDE(configs)
    state_dict = load_checkpoint_file(str(ckpt_path), map_location="cpu")
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict, strict=True)

    if lora_ckpt is not None:
        ck = torch.load(lora_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("ema_state_dict", ck.get("lora_state_dict", ck))
        lcfg = ck.get("lora_cfg", {"r": 16, "alpha": 32.0})
        mod_names = sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith(".lora_A")})
        with torch.no_grad():
            for full_name in mod_names:
                mod = model.get_submodule(full_name)
                if isinstance(mod, nn.Linear):
                    sc = get_lora_scaling_for_module(full_name, lcfg)
                    delta = (sd[f"{full_name}.lora_B"].float() @ sd[f"{full_name}.lora_A"].float()) * sc
                    mod.weight.data.add_(delta.to(dtype=mod.weight.dtype))
    model.eval()
    return model, configs


# ---------------------------------------------------------------------------
# Atom-order verification, pair constraints, and MCS-guided fp32 diffusion
# ---------------------------------------------------------------------------

def kabsch_np(p_src: np.ndarray, q_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p64 = np.asarray(p_src, dtype=np.float64)
    q64 = np.asarray(q_dst, dtype=np.float64)
    cp, cq = p64.mean(0), q64.mean(0)
    h = (p64 - cp).T @ (q64 - cq)
    u, _, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1
        rot = vt.T @ u.T
    return rot, cq - cp @ rot.T


@torch.no_grad()
def kabsch_batch_torch(
    p_ref: torch.Tensor,
    q_batch: torch.Tensor,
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


def verify_runtime_ligand_atom_order(
    tid: str, smi: str, fm_cpu: dict[str, torch.Tensor], lig_gidx: np.ndarray
) -> Chem.Mol:
    """Assert 1:1 element and ref_pos bond-length parity between OpenDDE and SMILES."""
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
    assert ref_mol is not None and len(lig_gidx) == ref_mol.GetNumAtoms()
    fm_elems = (fm_cpu["ref_element"][lig_gidx].argmax(-1).numpy() + 1).tolist()
    ref_elems = [a.GetAtomicNum() for a in ref_mol.GetAtoms()]
    assert fm_elems == ref_elems, f"{tid}: OpenDDE ref_element order != SMILES order"
    if "ref_pos" in fm_cpu:
        rp = fm_cpu["ref_pos"].numpy()[lig_gidx]
        for bond in ref_mol.GetBonds():
            bl = float(np.linalg.norm(rp[bond.GetBeginAtomIdx()] - rp[bond.GetEndAtomIdx()]))
            assert 0.85 <= bl <= 2.35, f"{tid}: unexpected ref_pos bond length {bl:.3f} A"
    return ref_mol


def build_pair_constraint_and_ca_map(
    fm_cpu: dict[str, torch.Tensor],
    n_tok: int,
    spec_pairs: list[dict[str, Any]],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Build native OpenDDE v2 `distance_constraint: pair` tensor from CA-to-ligand specs."""
    from opendde.data.constraint.distance_constraint import (
        build_distance_constraint_tensor,
        validate_distance_constraint_tensor,
    )

    prot_gidx = np.where(fm_cpu["is_protein"].numpy().astype(bool))[0]
    lig_gidx = np.where(fm_cpu["is_ligand"].numpy().astype(bool))[0]
    a2t = fm_cpu["atom_to_token_idx"].numpy()
    asym_tok = fm_cpu["asym_id"].numpy()
    res_idx_tok = fm_cpu["residue_index"].numpy()
    chars = fm_cpu["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]

    prot_res_to_tok: dict[tuple[str, int], int] = {}
    prot_res_to_ca_gidx: dict[tuple[str, int], int] = {}
    for ch, aid in (("A", 0), ("B", 1)):
        toks_ch = [int(t) for t in np.unique(a2t[prot_gidx]) if int(asym_tok[t]) == aid]
        rbase = min(int(res_idx_tok[t]) for t in toks_ch)
        for t in toks_ch:
            prot_res_to_tok[(ch, int(res_idx_tok[t]) - rbase)] = int(t)
        for ai in prot_gidx:
            if anames[ai] == "CA":
                t = int(a2t[ai])
                if int(asym_tok[t]) == aid:
                    prot_res_to_ca_gidx[(ch, int(res_idx_tok[t]) - rbase)] = int(ai)

    lig_atom_to_tok = [int(a2t[ai]) for ai in lig_gidx]
    pair_tuples = []
    resolved = []
    for p in spec_pairs:
        key = (p["prot_chain"], int(p["prot_res_idx0"]))
        ptok = prot_res_to_tok[key]
        ltok = lig_atom_to_tok[int(p["lig_atom_idx"])]
        pair_tuples.append(([ptok], [ltok], float(p["min_distance"]), float(p["max_distance"])))
        resolved.append(
            {
                **p,
                "prot_token_idx": int(ptok),
                "lig_token_idx": int(ltok),
                "prot_ca_gidx": int(prot_res_to_ca_gidx[key]),
                "lig_gidx": int(lig_gidx[int(p["lig_atom_idx"])]),
            }
        )
    dist_t = build_distance_constraint_tensor(int(n_tok), pair_constraints=pair_tuples, site_constraints=())
    validate_distance_constraint_tensor(dist_t, name="pair_trunk")
    return dist_t, resolved


def evaluate_pair_satisfaction(
    coords_np: np.ndarray, resolved_pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Measure CA-to-ligand-atom pair constraint satisfaction on a predicted complex."""
    viols, abs_errs = [], []
    within_exact = within_0p5 = within_1p0 = 0
    for p in resolved_pairs:
        dist = float(np.linalg.norm(coords_np[p["prot_ca_gidx"]] - coords_np[p["lig_gidx"]]))
        viol = max(0.0, float(p["min_distance"]) - dist, dist - float(p["max_distance"]))
        viols.append(viol)
        if "d_ref_A" in p:
            abs_errs.append(abs(dist - float(p["d_ref_A"])))
        if viol == 0.0:
            within_exact += 1
        if viol <= 0.5:
            within_0p5 += 1
        if viol <= 1.0:
            within_1p0 += 1
    n = max(1, len(resolved_pairs))
    return {
        "n_pairs": len(resolved_pairs),
        "frac_exact": round(within_exact / n, 4),
        "frac_within_0p5A": round(within_0p5 / n, 4),
        "frac_within_1p0A": round(within_1p0 / n, 4),
        "mean_viol_A": round(float(np.mean(viols)), 4) if viols else 0.0,
        "max_viol_A": round(float(np.max(viols)), 4) if viols else 0.0,
        "mean_abs_err_ref_A": round(float(np.mean(abs_errs)), 4) if abs_errs else 0.0,
    }


@torch.no_grad()
def run_diffusion_trajectories(
    model: Any,
    struct_feat: dict[str, Any],
    struct_s_inputs: torch.Tensor,
    struct_s: torch.Tensor,
    struct_z: Optional[torch.Tensor],
    diff_cache: dict[str, Any],
    n_atoms: int,
    n_sample: int,
    projector: Optional[ProtenixProjector2610],
    seed: int,
    *,
    guide_type: str = "none",
    w_guide: float = 0.0,
    sigma_hi: float = 40.0,
    sigma_release: float = 2.0,
    pocket_ca_gidx: Optional[np.ndarray] = None,
    ref_pocket_ca_8a15: Optional[np.ndarray] = None,
    mcs_gidx: Optional[np.ndarray] = None,
    mcs_xyz_8a15: Optional[np.ndarray] = None,
    step_scale_eta: float = 1.5,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    n_step: int = 200,
    diff_chunk_size: int = 4,
    ca_rmsd_gate: float = 3.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """fp32 OpenDDE diffusion with optional Kabsch MCS guidance and ProtenixProjector2610."""
    from opendde.model.utils import centre_random_augmentation
    from opendde.utils.torch_utils import autocasting_disable_decorator

    device = struct_s_inputs.device
    skip_amp = bool(model.configs.skip_amp.sample_diffusion)
    dtype = torch.float32 if skip_amp else struct_s_inputs.dtype

    sched = model.inference_noise_scheduler(N_step=n_step, device=device, dtype=dtype)
    pair_z = diff_cache["pair_z"].to(dtype) if diff_cache["pair_z"] is not None else None
    p_lm = diff_cache["p_lm/c_l"][0].to(dtype) if diff_cache["p_lm/c_l"][0] is not None else None
    c_l = diff_cache["p_lm/c_l"][1].to(dtype) if diff_cache["p_lm/c_l"][1] is not None else None
    z_tr = None if pair_z is not None else struct_z.to(dtype)
    s_in = struct_s_inputs.to(dtype)
    s_tr = struct_s.to(dtype)

    use_mcs = (
        guide_type in ("x0_pull", "repaint")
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

    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    denoise_net = model.diffusion_module
    enable_fusion = model.enable_efficient_fusion

    diag_ca_rmsds: list[float] = []
    steps_guided = 0
    steps_gated = 0

    @autocasting_disable_decorator(skip_amp)
    def _run_chunk(kc: int) -> torch.Tensor:
        nonlocal steps_guided, steps_gated
        eps0 = torch.randn((kc, n_atoms, 3), device=device, dtype=torch.float32, generator=torch_gen)
        x_l = sched[0].float() * eps0
        for c_tau_last, c_tau in zip(sched[:-1], sched[1:]):
            x_l = (
                centre_random_augmentation(
                    x_input_coords=x_l, N_sample=1, torch_generator=torch_gen, numpy_rng=np_rng
                )
                .squeeze(dim=-3)
                .float()
            )
            gamma = float(gamma0) if c_tau > gamma_min else 0.0
            t_hat = c_tau_last.float() * (gamma + 1.0)
            delta_noise = torch.sqrt((t_hat**2 - c_tau_last.float() ** 2).clamp(min=0.0))
            step_noise = torch.randn(x_l.shape, device=device, dtype=torch.float32, generator=torch_gen)
            x_noisy = x_l + noise_scale_lambda * delta_noise * step_noise
            t_hat_t = t_hat.reshape(1).expand(kc)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not skip_amp):
                x_denoised = denoise_net(
                    x_noisy=x_noisy.to(dtype),
                    t_hat_noise_level=t_hat_t.to(dtype),
                    input_feature_dict=struct_feat,
                    s_inputs=s_in,
                    s_trunk=s_tr,
                    z_trunk=z_tr,
                    pair_z=pair_z,
                    p_lm=p_lm,
                    c_l=c_l,
                    chunk_size=None,
                    enable_efficient_fusion=enable_fusion,
                )
            x_denoised = x_denoised.float()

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
                        torch.matmul(x_mcs_t.unsqueeze(0).expand(kc, -1, -1), rot_b.transpose(-1, -2))
                        + trans_b.unsqueeze(1)
                    ).float()
                else:
                    steps_gated += 1

            if in_window and guide_type == "x0_pull" and x_mcs_al is not None and valid_mask is not None:
                w_eff = float(w_guide) * valid_mask.float().view(kc, 1, 1)
                x_denoised[:, mcs_idx_t, :] = (1.0 - w_eff) * x_denoised[:, mcs_idx_t, :] + w_eff * x_mcs_al

            if projector is not None and ct <= projector.cfg.t_thresh:
                x_denoised = projector.project(x_denoised, final_step=False)

            delta = (x_noisy - x_denoised) / t_hat_t[..., None, None].clamp(min=1e-8)
            dt_step = c_tau.float() - t_hat_t
            x_l = x_noisy + float(step_scale_eta) * dt_step[..., None, None] * delta

            if in_window and guide_type == "repaint" and x_mcs_al is not None and valid_mask is not None:
                a_eff = float(w_guide) * valid_mask.float().view(kc, 1, 1)
                eps_rp = torch.randn(x_mcs_al.shape, device=device, dtype=torch.float32, generator=torch_gen)
                x_xtal_noisy = x_mcs_al + c_tau.float() * eps_rp
                x_l[:, mcs_idx_t, :] = (1.0 - a_eff) * x_l[:, mcs_idx_t, :] + a_eff * x_xtal_noisy

        if projector is not None:
            x_l = projector.project(x_l, final_step=True)
        return x_l

    chunks = []
    rem = int(n_sample)
    while rem > 0:
        kc = min(int(diff_chunk_size), rem)
        chunks.append(_run_chunk(kc))
        rem -= kc
    out = torch.cat(chunks, dim=0).float()
    diag = {
        "n_steps_guided": steps_guided,
        "n_steps_gated_out": steps_gated,
        "mean_guide_ca_rmsd": round(float(np.mean(diag_ca_rmsds)), 4) if diag_ca_rmsds else None,
    }
    return out, diag


def make_projector(
    smi: str, lig_gidx: np.ndarray, prot_gidx: np.ndarray, all_elems: np.ndarray, device: torch.device
) -> ProtenixProjector2610:
    """Build ProtenixProjector2610 from a blind ETKDGv3 reference conformer."""
    mol_h = Chem.AddHs(Chem.RemoveAllHs(Chem.MolFromSmiles(smi)))
    etk = AllChem.ETKDGv3()
    etk.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, etk) != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass
    return ProtenixProjector2610(
        lig_mol_hfree=Chem.RemoveAllHs(mol_h),
        lig_gidx=lig_gidx,
        prot_gidx=prot_gidx,
        all_atomic_nums=all_elems,
        device=device,
        cfg=Proj2610Config(),
    )


def compute_dmat_and_selectors(
    x_k_np: np.ndarray,
    ca_gidx: np.ndarray,
    lig_gidx: np.ndarray,
    smiles: str,
    projector: ProtenixProjector2610,
    device: torch.device,
    kde_sigma: float = 0.75,
    cluster_radius: float = 1.50,
    l1_radius: float = 2.50,
) -> dict[str, Any]:
    """Compute medoid, KDE peak, L1-average, and cluster-L1-average poses."""
    k_total = x_k_np.shape[0]
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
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

    mean_d = dmat.mean(axis=1)
    med_k = int(np.argmin(mean_d))
    kde_scores = np.exp(-0.5 * (dmat / kde_sigma) ** 2).sum(axis=1)
    kde_k = int(max(range(k_total), key=lambda k: (round(float(kde_scores[k]), 8), -float(mean_d[k]))))

    syms = ref_mol.GetSubstructMatches(ref_mol, uniquify=False, maxMatches=256)
    sym_perms = [list(s) for s in syms if len(s) == n_lig] or [list(range(n_lig))]

    def _avg_cluster(anchor_k: int, radius: float) -> tuple[np.ndarray, list[int]]:
        mems = [k for k in range(k_total) if dmat[anchor_k, k] <= radius] or [anchor_k]
        if len(mems) == 1:
            return x_k_np[mems[0]].copy().astype(np.float32), mems
        anc_ca = x_k_np[anchor_k, ca_gidx].astype(np.float64)
        anc_lig = x_k_np[anchor_k, lig_gidx].astype(np.float64)
        pm = np.linalg.norm(anc_ca - anc_lig.mean(0), axis=1) <= 10.0
        if int(pm.sum()) < 20:
            pm = np.ones(len(anc_ca), dtype=bool)
        aligned = []
        for k in mems:
            rot, trans = kabsch_np(x_k_np[k, ca_gidx].astype(np.float64)[pm], anc_ca[pm])
            lk = x_k_np[k, lig_gidx].astype(np.float64) @ rot.T + trans
            best_lk, best_dd = lk, 1e9
            for perm in sym_perms:
                cand = lk[perm]
                dd = float(np.sqrt(np.mean(np.sum((cand - anc_lig) ** 2, axis=-1))))
                if dd < best_dd:
                    best_dd, best_lk = dd, cand
            aligned.append(best_lk)
        x_out = x_k_np[anchor_k].copy().astype(np.float32)
        x_out[lig_gidx] = np.mean(aligned, axis=0).astype(np.float32)
        with torch.no_grad():
            xt = torch.from_numpy(x_out).unsqueeze(0).to(device=device, dtype=torch.float32)
            x_proj = projector.project(xt, final_step=True)[0].cpu().numpy().astype(np.float32)
        return x_proj, mems

    x_l1_np, l1_mems = _avg_cluster(med_k, l1_radius)
    x_cl1_np, cl1_mems = _avg_cluster(kde_k, cluster_radius)
    iu = np.triu_indices(k_total, 1)
    return {
        "D": dmat,
        "med_k": med_k,
        "kde_k": kde_k,
        "mean_pwrmsd": round(float(dmat[iu].mean()), 4) if len(iu[0]) > 0 else 0.0,
        "x_l1_np": x_l1_np,
        "l1_members": l1_mems,
        "x_cl1_np": x_cl1_np,
        "cl1_members": cl1_mems,
    }


def write_canonical_pose_trio(
    coords_np: np.ndarray,
    fm_cpu: dict[str, torch.Tensor],
    lig_gidx: np.ndarray,
    smiles: str,
    name: str,
    out_stem: Path,
    tpl_st: gemmi.Structure,
    atom_array: Any = None,
    entity_poly_type: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Write canonical 3-chain (A/B/C) PDB + heavy-atom SDF + mmCIF."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    a2t = fm_cpu["atom_to_token_idx"].numpy()
    asym_tok = fm_cpu["asym_id"].numpy()
    res_tok = fm_cpu["residue_index"].numpy()
    is_prot = fm_cpu["is_protein"].numpy().astype(bool)
    chars = fm_cpu["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
    prot_ri_base = int(res_tok[a2t[is_prot]].min())

    prot_xyz: dict[tuple[str, int, str], np.ndarray] = {}
    for ai in np.where(is_prot)[0]:
        ti = int(a2t[ai])
        ck = "A" if int(asym_tok[ti]) == 0 else "B"
        ri0 = int(res_tok[ti]) - prot_ri_base
        prot_xyz[(ck, ri0, anames[ai])] = coords_np[ai].astype(np.float64)

    st = tpl_st.clone()
    st.name = name
    for ck in ("A", "B"):
        poly = [r for r in st[0][ck] if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        for ri0, res in enumerate(poly):
            for atom in res:
                key = (ck, ri0, atom.name.strip())
                if key in prot_xyz:
                    p = prot_xyz[key]
                    atom.pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))

    out_cif = out_stem.with_suffix(".cif")
    if atom_array is not None and entity_poly_type is not None:
        from opendde.data.utils import save_structure_cif

        save_structure_cif(
            atom_array=atom_array,
            pred_coordinate=torch.from_numpy(coords_np.astype(np.float32)),
            output_fpath=str(out_cif),
            entity_poly_type=entity_poly_type,
            pdb_id=name,
        )
    else:
        st.make_mmcif_document().write_file(str(out_cif))

    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    lig_xyz = coords_np[lig_gidx].astype(np.float64)
    lig_mol = Chem.Mol(ref_mol)
    lig_mol.RemoveAllConformers()
    conf = Chem.Conformer(lig_mol.GetNumAtoms())
    for i in range(lig_mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(lig_xyz[i, 0]), float(lig_xyz[i, 1]), float(lig_xyz[i, 2])))
    lig_mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(lig_mol, replaceExistingTags=True)
    out_sdf = out_stem.with_suffix(".sdf")
    w = Chem.SDWriter(str(out_sdf))
    w.write(lig_mol)
    w.close()

    prot_lines = [
        ln for ln in st.make_pdb_string().splitlines() if not ln.startswith(("END", "MASTER", "CONECT"))
    ]
    max_serial = 0
    for ln in prot_lines:
        if ln.startswith(("ATOM  ", "HETATM", "TER   ")):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except ValueError:
                pass
    elem_counts: dict[str, int] = defaultdict(int)
    lig_serials: list[int] = []
    het_lines: list[str] = []
    cur_serial = max_serial + 1
    for ai, atom in enumerate(lig_mol.GetAtoms()):
        el = atom.GetSymbol().upper()
        elem_counts[el] += 1
        raw_name = f"{el}{elem_counts[el]}"
        aname = f" {raw_name:<3s}" if (len(el) == 1 and len(raw_name) < 4) else f"{raw_name:<4s}"[:4]
        het_lines.append(
            f"HETATM{cur_serial:5d} {aname} LIG C   1    "
            f"{lig_xyz[ai, 0]:8.3f}{lig_xyz[ai, 1]:8.3f}{lig_xyz[ai, 2]:8.3f}  1.00 20.00          {el:>2s}  "
        )
        lig_serials.append(cur_serial)
        cur_serial += 1
    conect_lines = [
        f"CONECT{lig_serials[b.GetBeginAtomIdx()]:5d}{lig_serials[b.GetEndAtomIdx()]:5d}" + " " * 64
        for b in lig_mol.GetBonds()
    ]
    out_pdb = out_stem.with_suffix(".pdb")
    tmp = out_pdb.with_suffix(".pdb.tmp")
    tmp.write_text("\n".join(prot_lines + het_lines + conect_lines + ["END" + " " * 77]) + "\n")
    os.replace(tmp, out_pdb)
    return {"cif": str(out_cif), "pdb": str(out_pdb), "sdf": str(out_sdf)}


def build_opendde_job(
    tid: str,
    ns2b_seq: str,
    ns3_seq: str,
    ns2b_a3m: str,
    ns3_a3m: str,
    blind_sdf: str,
    msa_paths: dict[str, str],
) -> dict[str, Any]:
    return {
        "name": tid,
        "covalent_bonds": [],
        "sequences": [
            {
                "proteinChain": {
                    "id": ["A"],
                    "sequence": ns2b_seq,
                    "count": 1,
                    "templatesPath": ns2b_a3m,
                    "pairedMsaPath": msa_paths["ns2b_paired"],
                    "unpairedMsaPath": msa_paths["ns2b_unpaired"],
                }
            },
            {
                "proteinChain": {
                    "id": ["B"],
                    "sequence": ns3_seq,
                    "count": 1,
                    "templatesPath": ns3_a3m,
                    "pairedMsaPath": msa_paths["ns3_paired"],
                    "unpairedMsaPath": msa_paths["ns3_unpaired"],
                }
            },
            {"ligand": {"id": ["L"], "ligand": f"FILE_{blind_sdf}", "count": 1}},
        ],
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="OpenDDE closed-template, MCS-guided, and pair-constraint co-folding runner."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    ap.add_argument("--engine", choices=["opendde_v2", "opendde_v1_lora"], default="opendde_v2")
    ap.add_argument("--ckpt", type=Path, default=None, help="OpenDDE base checkpoint path.")
    ap.add_argument("--lora-ckpt", type=Path, default=None, help="Optional LoRA checkpoint (for opendde_v1_lora).")
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared inputs manifest JSON.")
    ap.add_argument("--mcs-manifest", type=Path, default=None, help="Optional MCS conditioning manifest JSON.")
    ap.add_argument("--pair-specs", type=Path, default=None, help="Optional pair-trunk distance constraints JSON.")
    ap.add_argument("--ref-cif", type=Path, default=None, help="Reference 214-residue closed-conformation mmCIF.")
    ap.add_argument("--arms", type=str, default="unguided_denovo,mcs_x0pull_w05_r20")
    ap.add_argument("--slice-k", type=int, choices=[1, 4], default=4)
    ap.add_argument("--k-samples", type=int, default=8)
    ap.add_argument("--n-cycle", type=int, default=4)
    ap.add_argument("--n-step", type=int, default=200)
    ap.add_argument("--diff-chunk", type=int, default=4)
    ap.add_argument("--trunk-seed", type=int, default=69427)
    ap.add_argument("--stage-offload", action="store_true", default=True)
    ap.add_argument("--no-stage-offload", dest="stage_offload", action="store_false")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--only-targets", type=str, default=None)
    ap.add_argument("--kalign-bin", type=str, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="CPU-only featurization and atom-order verification.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    manifest_path = args.manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    tpl_cfg = manifest.get("template_info", manifest.get("template_8a15", {}))
    prot_chains = manifest["protein_chains"]
    ns2b_seq, ns3_seq = prot_chains[0]["sequence"], prot_chains[1]["sequence"]
    msa_paths = {
        "ns2b_paired": prot_chains[0]["pairedMsaPath"],
        "ns2b_unpaired": prot_chains[0]["unpairedMsaPath"],
        "ns3_paired": prot_chains[1]["pairedMsaPath"],
        "ns3_unpaired": prot_chains[1]["unpairedMsaPath"],
    }

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm: {a}")

    mcs_meta: dict[str, Any] = {}
    mcs_by_id: dict[str, dict[str, Any]] = {}
    if args.mcs_manifest and args.mcs_manifest.is_file():
        mcs_raw = json.loads(args.mcs_manifest.read_text())
        mcs_meta = mcs_raw.get("meta", {})
        for entry in mcs_raw.get("targets", mcs_raw.get("drugs", [])):
            mcs_by_id[entry["target_id"]] = entry

    pair_by_id: dict[str, dict[str, Any]] = {}
    if args.pair_specs and args.pair_specs.is_file():
        pair_raw = json.loads(args.pair_specs.read_text())
        pair_by_id = pair_raw.get("targets", pair_raw)

    records_all = manifest.get("targets", manifest.get("blind_400", []))
    allow = {x.strip() for x in args.only_targets.split(",") if x.strip()} if args.only_targets else None
    selected = [
        r for r in records_all if allow is None or r.get("target_id", r["name"]) in allow
    ]
    if args.num_shards > 1:
        selected = [r for i, r in enumerate(selected) if i % args.num_shards == args.shard_idx]

    kalign_bin = (
        args.kalign_bin
        or (cfg.get("tools", {}).get("kalign_bin") if isinstance(cfg.get("tools"), dict) else None)
        or os.environ.get("KALIGN_BIN")
        or shutil.which("kalign")
        or "kalign"
    )
    ref_cif = args.ref_cif or Path(tpl_cfg["cif"])
    mmcif_dir = Path(tpl_cfg["mmcif_dir"])
    rel_dates = Path(tpl_cfg["release_date_cache"])

    out_dir = args.out_dir
    (out_dir / "poses").mkdir(parents=True, exist_ok=True)
    (out_dir / "done").mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        from opendde.config.inference import build_inference_config

        install_single_chain_template_patches()
        mname = "opendde_v2" if args.engine == "opendde_v2" else "opendde_v1"
        cfg_tmp = build_inference_config(model_name=mname, fill_required_with_null=True)
        cfg_tmp.use_msa = True
        cfg_tmp.use_template = True
        cfg_tmp.use_rna_msa = False
        with tempfile.TemporaryDirectory() as td:
            featurizer = build_opendde_featurizer(cfg_tmp, mmcif_dir, rel_dates, Path(td), kalign_bin)
            if selected:
                rec0 = selected[0]
                tid0 = rec0.get("target_id", rec0["name"])
                job0 = build_opendde_job(
                    tid0, ns2b_seq, ns3_seq, rec0["ns2b_a3m"], rec0["ns3_a3m"], rec0["blind_sdf"], msa_paths
                )
                data0, _ = featurizer.featurize(job0)
                fm0 = data0["input_feature_dict"]
                lg0 = np.where(fm0["is_ligand"].numpy().astype(bool))[0]
                verify_runtime_ligand_atom_order(tid0, rec0["smiles"], fm0, lg0)
                print(f"[DRY-RUN PASS] Verified featurization and 1:1 ligand atom order on {tid0}")
        return

    from opendde.model.opendde import update_input_feature_dict
    from opendde.utils.seed import seed_everything
    from opendde.utils.torch_utils import disable_cudnn_benchmark, to_device
    from runner.inference import opendde_kernel_inference_context, update_inference_configs

    device = torch.device("cuda:0")
    cpu_dev = torch.device("cpu")
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    install_single_chain_template_patches()
    tpl_st = gemmi.read_structure(str(ref_cif))
    tpl_st.remove_alternative_conformations()

    ckpt_default = (
        resolve_path(cfg, "models", "opendde_v2_ckpt", default="checkpoints/opendde_v2.pt")
        if args.engine == "opendde_v2"
        else resolve_path(cfg, "models", "opendde_v1_ckpt", default="checkpoints/opendde.pt")
    )
    ckpt_path = args.ckpt or ckpt_default
    mname = "opendde_v2" if args.engine == "opendde_v2" else "opendde_v1"
    model, configs = load_opendde_model(mname, ckpt_path, args.n_cycle, args.n_step, lora_ckpt=args.lora_ckpt)
    trunk_modules = get_trunk_module_names(model)
    if not args.stage_offload:
        model.to(device)

    ns3_pocket_ri0 = [int(x) for x in mcs_meta.get("ns3_pocket_ri0", [])]
    ref_pocket_ca = (
        np.asarray(mcs_meta["ns3_pocket_ca_xyz_8a15"], dtype=np.float64)
        if "ns3_pocket_ca_xyz_8a15" in mcs_meta
        else None
    )

    tpl_cache = Path(tempfile.mkdtemp(prefix="opendde_tpl_"))
    try:
        featurizer = build_opendde_featurizer(configs, mmcif_dir, rel_dates, tpl_cache, kalign_bin)
        with opendde_kernel_inference_context(configs), disable_cudnn_benchmark(device):
            for idx_i, rec in enumerate(selected, 1):
                tid = rec.get("target_id", rec["name"])
                smi = rec["smiles"]
                chash = compute_config_hash(
                    {
                        "v": SCRIPT_VERSION,
                        "engine": args.engine,
                        "tid": tid,
                        "arms": arms,
                        "k": args.k_samples,
                        "n_step": args.n_step,
                    }
                )
                done_p = out_dir / "done" / f"{tid}.json"
                if done_p.is_file():
                    try:
                        if json.loads(done_p.read_text()).get("run_config_hash") == chash:
                            continue
                    except Exception:
                        pass

                t0 = time.perf_counter()
                job = build_opendde_job(
                    tid, ns2b_seq, ns3_seq, rec["ns2b_a3m"], rec["ns3_a3m"], rec["blind_sdf"], msa_paths
                )
                data, atom_array = featurizer.featurize(job)
                tpl_audit = apply_template_slice_and_audit(
                    tid,
                    data["input_feature_dict"],
                    rec.get("templates", [rec.get("template_pdb", "8a15")]),
                    args.slice_k,
                )

                n_tok = int(data["N_token"])
                update_inference_configs(model.configs, n_tok)
                model.configs.skip_amp.sample_diffusion = True

                fm_cpu = data["input_feature_dict"]
                prot_gidx = np.where(fm_cpu["is_protein"].numpy().astype(bool))[0]
                lig_gidx = np.where(fm_cpu["is_ligand"].numpy().astype(bool))[0]
                n_atoms = int(len(fm_cpu["is_protein"]))
                chars = fm_cpu["ref_atom_name_chars"].argmax(-1).numpy()
                anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
                a2t = fm_cpu["atom_to_token_idx"].numpy()
                asym_tok = fm_cpu["asym_id"].numpy()
                res_idx_tok = fm_cpu["residue_index"].numpy()
                prot_ri_base = int(res_idx_tok[a2t[prot_gidx]].min())
                ca_gidx = np.array([ai for ai in prot_gidx if anames[ai] == "CA"], dtype=np.int64)

                pocket_ca_gidx = None
                if ns3_pocket_ri0:
                    ri0_to_ca = {
                        int(res_idx_tok[int(a2t[ai])]) - prot_ri_base: int(ai)
                        for ai in ca_gidx
                        if int(asym_tok[int(a2t[ai])]) == 1
                    }
                    pocket_ca_gidx = np.array([ri0_to_ca[ri0] for ri0 in ns3_pocket_ri0], dtype=np.int64)

                verify_runtime_ligand_atom_order(tid, smi, fm_cpu, lig_gidx)
                all_elems = (fm_cpu["ref_element"].argmax(-1).numpy() + 1).astype(np.int64)
                entity_poly_type = {k: v for k, v in data["entity_poly_type"].items() if v != "non-polymer"}
                projector = make_projector(smi, lig_gidx, prot_gidx, all_elems, device)

                def _run_trunk(dist_constraint: Optional[torch.Tensor] = None) -> tuple[Any, ...]:
                    if args.stage_offload:
                        _move_modules(model, DIFF_CONF_MODULES, cpu_dev)
                        torch.cuda.empty_cache()
                        _move_modules(model, trunk_modules, device)
                    seed_everything(args.trunk_seed, deterministic=False)
                    feat_in = {k: v for k, v in fm_cpu.items()}
                    if dist_constraint is not None:
                        feat_in["constraint_feature"] = {"distance": dist_constraint}
                    feat_d = to_device(feat_in, device)
                    feat_d["inference_seed"] = torch.tensor(args.trunk_seed, dtype=torch.long, device=device)
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        feat_d = update_input_feature_dict(
                            model.relative_position_encoding.generate_relp(feat_d)
                        )
                        res_chunk = 4 if args.stage_offload else model.configs.infer_setting.chunk_size
                        s_in, s_tr, z_tr = model.get_pairformer_output(
                            input_feature_dict=feat_d, N_cycle=args.n_cycle, chunk_size=res_chunk
                        )
                        for kdel in list(feat_d.keys()):
                            if "template_" in kdel or kdel in (
                                "msa",
                                "has_deletion",
                                "deletion_value",
                                "msa_mask",
                                "profile",
                                "deletion_mean",
                                "token_bonds",
                                "constraint_feature",
                            ):
                                del feat_d[kdel]
                        st_feat, st_s_in, st_s, st_z = model.expand_to_structural_tokens(
                            input_feature_dict=feat_d, s_inputs=s_in, s=s_tr, z=z_tr, chunk_size=res_chunk
                        )
                        del feat_d, s_in, s_tr, z_tr
                    if args.stage_offload:
                        _move_modules(model, trunk_modules, cpu_dev)
                        torch.cuda.empty_cache()
                        _move_modules(model, DIFF_CONF_MODULES, device)
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        dcache = model.prepare_diffusion_cache(input_feature_dict=st_feat, z=st_z)
                    return st_feat, st_s_in, st_s, st_z, dcache

                # Share unconstrained trunk across base and MCS-guided arms
                need_base_trunk = any(a != "pair_trunk" for a in arms)
                base_trunk = _run_trunk(None) if need_base_trunk else None
                mcs_entry = mcs_by_id.get(tid, {})
                mcs_ref_idx = np.asarray(mcs_entry.get("mcs_ref_idx", []), dtype=np.int64)
                mcs_gidx = lig_gidx[mcs_ref_idx] if len(mcs_ref_idx) > 0 else np.zeros((0,), dtype=np.int64)
                mcs_xyz = (
                    np.asarray(mcs_entry.get("mcs_xyz_8a15", []), dtype=np.float64)
                    if len(mcs_ref_idx) > 0
                    else np.zeros((0, 3), dtype=np.float64)
                )

                runs_out: dict[str, Any] = {}
                for arm_name in arms:
                    spec = ARM_SPECS[arm_name]
                    t_a0 = time.perf_counter()
                    resolved_pairs: list[dict[str, Any]] = []

                    if arm_name == "pair_trunk":
                        if tid not in pair_by_id:
                            continue
                        pair_list = pair_by_id[tid].get("constraint_spec", {}).get("pairs", [])
                        dist_t, resolved_pairs = build_pair_constraint_and_ca_map(fm_cpu, n_tok, pair_list)
                        st_feat, st_s_in, st_s, st_z, dcache = _run_trunk(dist_t)
                    else:
                        assert base_trunk is not None
                        st_feat, st_s_in, st_s, st_z, dcache = base_trunk

                    rseed = target_seed(args.engine, tid, donor_rank=1)
                    x_k_gpu, gdiag = run_diffusion_trajectories(
                        model=model,
                        struct_feat=st_feat,
                        struct_s_inputs=st_s_in,
                        struct_s=st_s,
                        struct_z=st_z,
                        diff_cache=dcache,
                        n_atoms=n_atoms,
                        n_sample=args.k_samples,
                        projector=projector,
                        seed=rseed,
                        guide_type=spec["guide_type"],
                        w_guide=spec["w"],
                        sigma_hi=spec["sigma_hi"],
                        sigma_release=spec["sigma_release"],
                        pocket_ca_gidx=pocket_ca_gidx,
                        ref_pocket_ca_8a15=ref_pocket_ca,
                        mcs_gidx=mcs_gidx,
                        mcs_xyz_8a15=mcs_xyz,
                        n_step=args.n_step,
                        diff_chunk_size=args.diff_chunk,
                    )
                    x_k_np = x_k_gpu.cpu().numpy()
                    sel = compute_dmat_and_selectors(x_k_np, ca_gidx, lig_gidx, smi, projector, device)

                    adir = out_dir / "poses" / tid / arm_name
                    poses_list = []
                    for k in range(args.k_samples):
                        pid = f"{tid}__{arm_name}__k{k:02d}"
                        trio = write_canonical_pose_trio(
                            x_k_np[k], fm_cpu, lig_gidx, smi, pid, adir / pid, tpl_st, atom_array, entity_poly_type
                        )
                        p_rec = {
                            "pose_id": pid,
                            "kind": "traj",
                            "k": k,
                            "is_medoid": k == int(sel["med_k"]),
                            "is_kde_peak": k == int(sel["kde_k"]),
                            **trio,
                        }
                        if resolved_pairs:
                            p_rec["pair_sat"] = evaluate_pair_satisfaction(x_k_np[k], resolved_pairs)
                        poses_list.append(p_rec)

                    for kind_lbl, k_id, arr_np in (
                        ("l1avg", -1, sel["x_l1_np"]),
                        ("cluster_l1avg", -2, sel["x_cl1_np"]),
                    ):
                        pid_c = f"{tid}__{arm_name}__{kind_lbl}"
                        trio_c = write_canonical_pose_trio(
                            arr_np, fm_cpu, lig_gidx, smi, pid_c, adir / pid_c, tpl_st, atom_array, entity_poly_type
                        )
                        p_rec = {"pose_id": pid_c, "kind": kind_lbl, "k": k_id, **trio_c}
                        if resolved_pairs:
                            p_rec["pair_sat"] = evaluate_pair_satisfaction(arr_np, resolved_pairs)
                        poses_list.append(p_rec)

                    runs_out[arm_name] = {
                        "arm": arm_name,
                        "seed": rseed,
                        "wall_s": round(time.perf_counter() - t_a0, 2),
                        "med_k": int(sel["med_k"]),
                        "kde_k": int(sel["kde_k"]),
                        "mean_pwrmsd": sel["mean_pwrmsd"],
                        "guide_diag": gdiag,
                        "poses": poses_list,
                    }
                    del x_k_gpu
                    if arm_name == "pair_trunk":
                        del st_feat, st_s_in, st_s, st_z, dcache
                        torch.cuda.empty_cache()

                del base_trunk
                torch.cuda.empty_cache()
                gc.collect()

                peak_gib = round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
                done_obj = {
                    "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_config_hash": chash,
                    "engine": args.engine,
                    "target_id": tid,
                    "template_audit": tpl_audit,
                    "peak_vram_gib": peak_gib,
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "runs": runs_out,
                }
                tmp_p = done_p.with_suffix(".json.tmp")
                tmp_p.write_text(json.dumps(done_obj, indent=2) + "\n")
                os.replace(tmp_p, done_p)
                print(
                    f"  [sh{args.shard_idx} {idx_i:3d}/{len(selected)}] {tid:20s} "
                    f"runs={len(runs_out)} | {done_obj['wall_s']:5.1f}s | peak={peak_gib:.2f} GiB",
                    flush=True,
                )
    finally:
        shutil.rmtree(tpl_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
