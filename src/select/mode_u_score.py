#!/usr/bin/env python3
"""Unified-Receptor (Mode-U) Structural Likelihood Scoring across Three Backbones.

Places candidate ligand basins onto a shared, frozen sequence-aligned reference receptor
(e.g., U_8A15 for drug-like ligands or U_5H4I for fragments) and evaluates cross-backbone
structural likelihoods without receptor-conformation confounds:

  - `--backbone opendde`   : OpenDDE v2 96-bin symmetry-aware distogram PMF + ConfidenceHead
                             (`-gpde`, `ipSAE_min`, `ipTM`, `plddt_lig`, shape complementarity).
  - `--backbone protenix`  : Protenix-2025 64-bin symmetry-aware distogram PMF + ConfidenceHead
                             (`-pae10`, `-gpde`, `-pde10`, `lig_prot_iptm`, `plddt_lig`).
  - `--backbone esmfold21` : ESMFold2.1 Parcae trunk (cached ESMC hidden states) + 64-bin
                             distogram + ConfidenceHead (`iptm`, `pair_chains_iptm_BL`,
                             `-pde_pkt`, `-pae_pkt`) + optional multi-seed low-sigma SDEdit drift.
"""
from __future__ import annotations

import os

os.environ.setdefault("LAYERNORM_TYPE", "torch")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import io
import json
import pickle
import re
import shutil
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree

from src.common import framelib as FL
from src.common.config import load_config, resolve_path

try:
    from src.common import templates as TPL
except Exception:
    TPL = None

try:
    from src.common import lora as LORA
except Exception:
    LORA = None

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def _opt_path(cfg: Dict[str, Any], *keys: str) -> Optional[Path]:
    try:
        return resolve_path(cfg, *keys)
    except KeyError:
        return None


def _load_opendde_v2(
    ckpt_path: Path,
    device: torch.device,
    *,
    n_cycle: int = 4,
    n_step: int = 200,
    dtype: str = "bf16",
    use_msa: bool = True,
    use_template: bool = True,
) -> Tuple[Any, Any]:
    """Instantiate OpenDDE v2 and strict-load checkpoint weights."""
    from opendde.config.inference import apply_runtime_compatibility, build_inference_config
    from opendde.model.opendde import OpenDDE
    from opendde.model.triangular.layers import skip_weight_init
    from opendde.utils.checkpoint import load_checkpoint_file
    from runner.inference import inference_model_state

    configs = build_inference_config(model_name="opendde_v2", fill_required_with_null=True)
    configs.model.N_cycle = int(n_cycle)
    configs.sample_diffusion.N_step = int(n_step)
    configs.use_msa = bool(use_msa)
    configs.use_template = bool(use_template)
    configs.use_rna_msa = False
    configs.data.template.fetch_remote = False
    configs.triangle_multiplicative = "cuequivariance"
    configs.triangle_attention = "cuequivariance"
    configs.enable_efficient_fusion = False
    configs.enable_diffusion_shared_vars_cache = True
    configs.enable_tf32 = device.type == "cuda"
    configs.dtype = dtype if device.type == "cuda" else "fp32"
    configs = apply_runtime_compatibility(configs, device)

    with skip_weight_init():
        model = OpenDDE(configs)
    state_dict = inference_model_state(load_checkpoint_file(str(ckpt_path)), keep=["constraint_embedder"])
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected, f"OpenDDE checkpoint mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
    model.eval()
    return model, configs


def _load_protenix_2025(
    ckpt_path: Path,
    device: torch.device,
    *,
    n_cycle: int = 10,
    dtype: str = "bf16",
    use_template: bool = True,
    kalign_binary_path: str = "kalign",
) -> Tuple[Any, Any]:
    """Instantiate Protenix-2025 and strict-load checkpoint weights."""
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from ml_collections.config_dict import ConfigDict
    from protenix.config.config import parse_configs
    from protenix.model.protenix import Protenix

    model_name = "protenix_base_20250630_v1.0.0"
    if model_name not in model_configs:
        model_name = "protenix_base_default_v1.0.0"
    inf_cfg = dict(inference_configs)
    inf_cfg["model_name"] = model_name
    raw_cfg = {**configs_base, **{"data": data_configs}, **inf_cfg}
    configs = parse_configs(configs=raw_cfg, fill_required_with_null=True)
    configs.update(ConfigDict(model_configs[model_name]))
    configs.model_name = model_name
    configs.load_checkpoint_dir = str(ckpt_path.resolve().parent)
    configs.dump_dir = str(Path(tempfile.gettempdir()) / "protenix_modeu_dump")
    configs.model.N_cycle = int(n_cycle)
    configs.dtype = "fp32" if device.type == "cpu" else str(dtype)
    configs.use_msa = True
    configs.use_rna_msa = False
    configs.use_template = bool(use_template)
    configs.need_atom_confidence = False
    configs.triangle_multiplicative = "cuequivariance"
    configs.triangle_attention = "cuequivariance"
    configs.enable_efficient_fusion = True
    configs.enable_diffusion_shared_vars_cache = True
    configs.data.template.kalign_binary_path = str(kalign_binary_path)

    model = Protenix(configs)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, configs


def _read_a3m_records(path: Path) -> List[Tuple[str, str]]:
    recs: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    chunks: List[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(chunks)))
            hdr = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if hdr is not None:
        recs.append((hdr, "".join(chunks)))
    return recs


def _build_keyed_esm_msa(pair_path: Path, nonpair_path: Path) -> Tuple[str, Any]:
    """Build ESMFold2 keyed MSA (`key=<taxid>`) for paired NS2B-NS3 chains."""
    from esm.utils.msa import MSA

    pair_recs = _read_a3m_records(pair_path)
    nonpair_recs = _read_a3m_records(nonpair_path)
    query_seq = pair_recs[0][1]
    buf = [f">query key=0\n{query_seq}\n"]
    for h, seq in pair_recs[1:]:
        m = re.search(r"_(\d+)/", h)
        key = int(m.group(1)) if m else -1
        buf.append(f">{h} key={key}\n{seq}\n")
    for h, seq in nonpair_recs[1:]:
        buf.append(f">{h} key=-1\n{seq}\n")
    return query_seq, MSA.from_a3m(io.StringIO("".join(buf)))

AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}


# ==============================================================================
# Shared Geometry, Alignment, and Scoring Helpers
# ==============================================================================

def _stable_seed(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _make_crn(tag: str, n_atoms: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic common random numbers (SO(3) rotation, translation, Gaussian noise)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_stable_seed(tag))
    mat = torch.randn((3, 3), generator=gen, dtype=torch.float32)
    Q, R = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diag(R))
    diag_sign[diag_sign == 0] = 1.0
    Q = Q * diag_sign.unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    tr = torch.randn((1, 3), generator=gen, dtype=torch.float32)
    eps = torch.randn((n_atoms, 3), generator=gen, dtype=torch.float32)
    return Q.to(device), tr.to(device), eps.to(device)


def _kabsch_align_torch(P: torch.Tensor, Q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched Kabsch aligning P [B, N, 3] -> Q [B, N, 3] in float64."""
    P64 = P.double()
    Q64 = Q.double()
    pm = P64.mean(dim=1, keepdim=True)
    qm = Q64.mean(dim=1, keepdim=True)
    H = torch.bmm((P64 - pm).transpose(1, 2), Q64 - qm)
    U, _S, Vh = torch.linalg.svd(H)
    V = Vh.transpose(1, 2)
    R = torch.bmm(V, U.transpose(1, 2))
    neg = torch.linalg.det(R) < 0
    if neg.any():
        V_fix = V.clone()
        V_fix[neg, :, -1] *= -1.0
        R = torch.bmm(V_fix, U.transpose(1, 2))
    t = qm - torch.bmm(pm, R.transpose(1, 2))
    return R.to(P.dtype), t.to(P.dtype)


def _sym_min_rmsd_batch(
    x_pred: torch.Tensor,
    x_true: torch.Tensor,
    perms_t: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Return `(raw_rmsd [K], sym_rmsd [K], best_perm_idx [K])`."""
    raw = torch.sqrt(torch.mean(torch.sum((x_pred - x_true) ** 2, dim=-1), dim=-1).clamp(min=0.0))
    if perms_t.shape[0] <= 1:
        r_np = raw.cpu().numpy()
        return r_np, r_np, torch.zeros(x_pred.shape[0], dtype=torch.long, device=x_pred.device)
    xp_s = x_pred[:, perms_t, :]  # [K, S, Nl, 3]
    diff2 = torch.sum((xp_s - x_true.unsqueeze(1)) ** 2, dim=-1).mean(dim=-1)
    best_vals, best_idx = diff2.min(dim=-1)
    sym = torch.sqrt(best_vals.clamp(min=0.0))
    return raw.cpu().numpy(), sym.cpu().numpy(), best_idx


def _compute_ipsae_min_from_pae(
    pae: np.ndarray,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    pae_cutoff: float = 10.0,
) -> float:
    """Compute directional interface predicted aligned error score (`ipSAE_min`)."""
    def _dir(sub: np.ndarray) -> float:
        best = 0.0
        for i in range(sub.shape[0]):
            row = sub[i]
            mask = row < pae_cutoff
            n_res = int(mask.sum())
            if n_res == 0:
                continue
            n_eff = max(n_res, 27)
            d0 = max(1.0, 1.24 * ((n_eff - 15.0) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (row[mask] / d0) ** 2)))
            if val > best:
                best = val
        return best

    return float(
        min(
            _dir(pae[np.ix_(prot_tok_idx, lig_tok_idx)]),
            _dir(pae[np.ix_(lig_tok_idx, prot_tok_idx)]),
        )
    )


def _weighted_kabsch_np(
    P: np.ndarray,
    Q: np.ndarray,
    w: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if w is None:
        pm, qm = P64.mean(axis=0), Q64.mean(axis=0)
        H = (P64 - pm).T @ (Q64 - qm)
    else:
        wn = np.asarray(w, dtype=np.float64)
        wn = wn / max(float(wn.sum()), 1e-12)
        pm = (P64 * wn[:, None]).sum(axis=0)
        qm = (Q64 * wn[:, None]).sum(axis=0)
        H = ((P64 - pm) * wn[:, None]).T @ (Q64 - qm)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1.0
        R = Vt.T @ U.T
    t = qm - R @ pm
    d = np.linalg.norm(P64 @ R.T + t - Q64, axis=-1)
    return R, t, d


def align_ligand_to_receptor_u(
    pred_chains_ca: Dict[str, Tuple[str, np.ndarray]],
    ref_chains_ca: Dict[str, Tuple[str, np.ndarray]],
    lig_xyz_native: np.ndarray,
    seq_aln_cache: Optional[Dict[Tuple[str, str], Tuple[List[int], List[int], int]]] = None,
    local_radius_a: float = 15.0,
) -> Tuple[np.ndarray, float]:
    """Align a candidate ligand onto the unified receptor frame via robust IRLS pocket CA Kabsch."""
    cache = seq_aln_cache if seq_aln_cache is not None else {}
    P_list, Q_list = [], []
    used_ref: set[str] = set()
    for _p_ch, (p_seq, p_xyz) in pred_chains_ca.items():
        best_r = None
        for r_ch, (r_seq, r_xyz) in ref_chains_ca.items():
            if r_ch in used_ref:
                continue
            key = (p_seq, r_seq)
            if key not in cache:
                cache[key] = FL._pair_one(p_seq, r_seq)
            pi, ti, ident = cache[key]
            if best_r is None or ident > best_r[0]:
                best_r = (ident, r_ch, pi, ti, r_xyz)
        if best_r is not None and best_r[0] >= 5:
            _, r_ch, pi, ti, r_xyz = best_r
            used_ref.add(r_ch)
            P_list.append(p_xyz[pi])
            Q_list.append(r_xyz[ti])
    P_all = np.concatenate(P_list, axis=0)
    Q_all = np.concatenate(Q_list, axis=0)
    d_ca_lig = cKDTree(lig_xyz_native).query(P_all, k=1)[0]
    local_idx = np.where(d_ca_lig <= local_radius_a)[0]
    if len(local_idx) < 12:
        local_idx = np.argsort(d_ca_lig)[: min(30, len(P_all))]
    P_loc, Q_loc = P_all[local_idx], Q_all[local_idx]
    R, t, d = _weighted_kabsch_np(P_loc, Q_loc)
    for _ in range(2):
        w = 1.0 / (1.0 + (d / 3.0) ** 2)
        R, t, d = _weighted_kabsch_np(P_loc, Q_loc, w=w)
    return (lig_xyz_native @ R.T + t).astype(np.float64), float(np.median(d))


def _load_receptor_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[Tuple[int, int, str], int]], Optional[Dict[Tuple[int, int], int]]]:
    """Load unified receptor coordinates (`prot_coords_u` or `coords`), crystal mask, and optional atom maps."""
    data = np.load(npz_path, allow_pickle=True)
    if "prot_coords_u" in data:
        coords = data["prot_coords_u"].astype(np.float32)
    else:
        coords = data["coords"].astype(np.float32)

    if "from_crystal_atom" in data:
        cryst_mask = data["from_crystal_atom"].astype(bool)
    elif "from_8a15" in data:
        cryst_mask = data["from_8a15"].astype(bool)
    else:
        cryst_mask = np.ones(len(coords), dtype=bool)

    atom_map: Optional[Dict[Tuple[int, int, str], int]] = None
    ca_map: Optional[Dict[Tuple[int, int], int]] = None
    if all(k in data for k in ("chain", "res_idx", "atom_name")):
        atom_map = {}
        ca_map = {}
        ch_to_asym = {"A": 0, "B": 1}
        for gi, (ch, ri, an) in enumerate(zip(data["chain"], data["res_idx"], data["atom_name"])):
            aid = ch_to_asym.get(str(ch), 0)
            sidx = int(ri)
            an_s = str(an).strip()
            atom_map[(aid, sidx, an_s)] = gi
            if an_s == "CA":
                ca_map[(aid, sidx)] = gi
    return coords, cryst_mask, atom_map, ca_map


def _select_pose_cache_coords(pc: Dict[str, Any], receptor_tag: str) -> np.ndarray:
    """Resolve the aligned ligand coordinate array `(K, N_lig, 3)` inside a pose cache entry."""
    candidates = [
        f"lig_xyz_{receptor_tag}",
        "lig_xyz_u5" if "5h4i" in receptor_tag.lower() or receptor_tag.lower() == "u5" else "lig_xyz_u8",
        "lig_xyz_u",
        "lig_xyz",
    ]
    for key in candidates:
        if key in pc:
            return np.asarray(pc[key], dtype=np.float32)
    raise KeyError(f"Pose cache entry missing ligand coordinates; tried {candidates}, found {list(pc.keys())}")


# ==============================================================================
# Backbone 1: OpenDDE v2 Mode-U (96-bin Distogram + ConfidenceHead `-gpde`)
# ==============================================================================

@torch.no_grad()
def score_opendde_1a_distogram(
    disto_logits: torch.Tensor,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    prot_rep_u_t: torch.Tensor,
    lig_xyz_u: np.ndarray,
    sym_perms_t: torch.Tensor,
    d_cfg: Any = SimpleNamespace(no_bins=96, min_bin=2.25, max_bin=25.75),
) -> Tuple[List[Dict[str, float]], np.ndarray]:
    """Symmetry-maximized 96-bin OpenDDE v2 distogram scoring on the unified receptor."""
    logits = disto_logits.float()
    if logits.ndim == 4:
        logits = logits[0]
    dev = logits.device
    pt = torch.as_tensor(prot_tok_idx, device=dev, dtype=torch.long)
    lt = torch.as_tensor(lig_tok_idx, device=dev, dtype=torch.long)
    logits_pl = logits[pt][:, lt, :]  # (Np, Nl, 96)
    log_P = F.log_softmax(logits_pl, dim=-1)
    P = torch.exp(log_P)

    no_bins = int(d_cfg.no_bins)
    boundaries = torch.linspace(
        float(d_cfg.min_bin), float(d_cfg.max_bin), no_bins - 1, device=dev, dtype=torch.float32
    )
    bw = float((boundaries[1] - boundaries[0]).item())
    centers = torch.cat(
        [boundaries[:1] - 0.5 * bw, 0.5 * (boundaries[:-1] + boundaries[1:]), boundaries[-1:] + 0.5 * bw]
    )
    w8 = P[..., centers < 8.0].sum(dim=-1)
    w12 = P[..., centers < 12.0].sum(dim=-1)
    lo_far = log_P - log_P[..., no_bins - 1 : no_bins]
    w8_sum = float(w8.sum().item()) + 1e-6
    w12_sum = float(w12.sum().item()) + 1e-6

    S, Nl = sym_perms_t.shape
    K = lig_xyz_u.shape[0]
    res: List[Dict[str, float]] = []
    lig_best = np.empty_like(lig_xyz_u)
    for k in range(K):
        lxyz = torch.as_tensor(lig_xyz_u[k], device=dev, dtype=torch.float32)
        d_pl = torch.cdist(prot_rep_u_t, lxyz)
        bins = (d_pl.unsqueeze(-1) > boundaries).sum(dim=-1).long()
        bins_s = bins[:, sym_perms_t].permute(1, 0, 2)
        d_s = d_pl[:, sym_perms_t].permute(1, 0, 2)
        idx_exp = bins_s.unsqueeze(-1)
        lp_g = torch.gather(log_P.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=idx_exp).squeeze(-1)
        lo_g = torch.gather(lo_far.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=idx_exp).squeeze(-1)
        c12_ll = (lp_g * w12.unsqueeze(0)).sum(dim=(1, 2)) / w12_sum
        c8_ll = (lp_g * w8.unsqueeze(0)).sum(dim=(1, 2)) / w8_sum
        pmf_lo = lo_g.sum(dim=(1, 2)) / float(Nl)
        full_ll = lp_g.mean(dim=(1, 2))
        s_best = int(torch.argmax(pmf_lo).item())
        d_best = d_s[s_best]
        lp_best = lp_g[s_best]

        d_cl = torch.clamp(d_best, min=float(centers[0].item()), max=float(centers[-1].item()))
        Q_soft = F.softmax(-((d_cl.unsqueeze(-1) - centers.view(1, 1, -1)) ** 2) / (2.0 * 0.5 * 0.5), dim=-1)
        neg_kl = (Q_soft * (log_P - torch.log(Q_soft.clamp(min=1e-12)))).sum(dim=-1)
        w_u = torch.maximum(w12, (d_best < 12.0).float())
        soft_kl = float((neg_kl * w_u).sum().item() / (float(w_u.sum().item()) + 1e-6))
        m10 = d_best < 10.0
        raw_lt10 = float(lp_best[m10].mean().item()) if bool(m10.any().item()) else -10.0
        res.append(
            {
                "disto_pmf_logodds": float(pmf_lo[s_best].item()),
                "disto_contact12_ll": float(c12_ll[s_best].item()),
                "disto_contact8_ll": float(c8_ll[s_best].item()),
                "disto_soft_kl": soft_kl,
                "disto_full_ll": float(full_ll[s_best].item()),
                "disto_raw_lt10": raw_lt10,
            }
        )
        lig_best[k] = lig_xyz_u[k][sym_perms_t[s_best].cpu().numpy()]
    return res, lig_best


@torch.no_grad()
def score_opendde_1c_confidence(
    model: Any,
    pair_feat: Dict[str, Any],
    struct_feat: Dict[str, Any],
    pair_s_inputs: torch.Tensor,
    pair_s: torch.Tensor,
    pair_z: torch.Tensor,
    contact_probs: torch.Tensor,
    X_centered: torch.Tensor,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    lig_gidx: np.ndarray,
    chunk_conf: int = 2,
    n_cycle: int = 4,
) -> Dict[str, np.ndarray]:
    """Run OpenDDE v2 ConfidenceHead and shape-complementarity head on unified-receptor poses."""
    from opendde.model import sample_confidence
    from opendde.utils.torch_utils import autocasting_disable_decorator

    K = X_centered.shape[0]
    cols = [
        "conf_ranking_score",
        "conf_iptm",
        "conf_ptm",
        "conf_plddt",
        "conf_lig_plddt",
        "conf_gpde",
        "conf_has_clash",
        "conf_iptm_AL",
        "conf_iptm_BL",
        "conf_iptm_lig_mean",
        "conf_gpde_AL",
        "conf_gpde_BL",
        "conf_gpde_lig_mean",
        "conf_ipsae_min",
        "shape_comp_global",
        "shape_comp_pair_mean",
    ]
    out = {c: np.full(K, np.nan, dtype=np.float32) for c in cols}
    lig_idx_t = torch.tensor(lig_gidx, dtype=torch.long)

    pae_cfg = model.configs.confidence.pae
    pae_edges = torch.linspace(float(pae_cfg.min_bin), float(pae_cfg.max_bin), int(pae_cfg.no_bins) - 1)
    pae_bw = float(pae_edges[1] - pae_edges[0])
    pae_centers = torch.cat(
        [pae_edges[:1] - 0.5 * pae_bw, 0.5 * (pae_edges[:-1] + pae_edges[1:]), pae_edges[-1:] + 0.5 * pae_bw]
    ).to(X_centered.device)

    for s0 in range(0, K, chunk_conf):
        s1 = min(K, s0 + chunk_conf)
        sub_coords = X_centered[s0:s1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            plddt_logits, pae_logits, pde_logits, _resolved = model.run_confidence_head(
                input_feature_dict=pair_feat,
                s_inputs=pair_s_inputs,
                s_trunk=pair_s,
                z_trunk=pair_z,
                pair_mask=None,
                x_pred_coords=sub_coords,
                triangle_multiplicative=model.configs.triangle_multiplicative,
                triangle_attention=model.configs.triangle_attention,
                chunk_size=None,
            )

        res_inputs = model.get_residue_level_confidence_inputs(
            input_feature_dict=pair_feat,
            pae_logits=pae_logits,
            pde_logits=pde_logits,
            contact_probs=contact_probs,
            target_device=plddt_logits.device,
        )
        summary_list, full_list = autocasting_disable_decorator(True)(
            sample_confidence.compute_full_data_and_summary
        )(
            configs=model.configs,
            pae_logits=res_inputs["pae_logits"],
            plddt_logits=plddt_logits,
            pde_logits=res_inputs["pde_logits"],
            contact_probs=res_inputs["contact_probs"],
            token_asym_id=res_inputs["token_asym_id"],
            token_has_frame=res_inputs["token_has_frame"],
            atom_coordinate=sub_coords,
            atom_to_token_idx=res_inputs["atom_to_token_idx"],
            atom_is_polymer=1 - pair_feat["is_ligand"],
            N_recycle=n_cycle,
            interested_atom_mask=None,
            return_full_data=True,
            mol_id=None,
            elements_one_hot=None,
            offload_to_cpu=True,
        )

        pae_probs = F.softmax(res_inputs["pae_logits"].float(), dim=-1)
        exp_pae = (pae_probs * pae_centers.view(1, 1, 1, -1)).sum(dim=-1).cpu().numpy()

        sc_dict: Dict[str, torch.Tensor] = {}
        try:
            model.add_shape_complementarity_predictions(
                pred_dict=sc_dict,
                input_feature_dict=struct_feat,
                coordinate=sub_coords.float(),
            )
            if sc_dict.get("shape_comp_global_pred") is not None:
                out["shape_comp_global"][s0:s1] = sc_dict["shape_comp_global_pred"].detach().cpu().float().numpy().reshape(-1)
            if sc_dict.get("shape_comp_pair_mean_pred") is not None:
                out["shape_comp_pair_mean"][s0:s1] = sc_dict["shape_comp_pair_mean_pred"].detach().cpu().float().numpy().reshape(-1)
        except Exception:
            pass

        for j, summ in enumerate(summary_list):
            idx = s0 + j
            out["conf_ranking_score"][idx] = float(summ["ranking_score"].item())
            out["conf_iptm"][idx] = float(summ["iptm"].item())
            out["conf_ptm"][idx] = float(summ["ptm"].item())
            out["conf_plddt"][idx] = float(summ["plddt"].item())
            out["conf_gpde"][idx] = float(summ["gpde"].item())
            out["conf_has_clash"][idx] = float(summ["has_clash"].item())
            out["conf_ipsae_min"][idx] = _compute_ipsae_min_from_pae(exp_pae[j], prot_tok_idx, lig_tok_idx)

            cp_iptm = summ.get("chain_pair_iptm")
            if cp_iptm is not None:
                mat = cp_iptm.detach().cpu().float().numpy() if torch.is_tensor(cp_iptm) else np.asarray(cp_iptm, dtype=np.float32)
                if mat.shape[0] >= 3 and mat.shape[1] >= 3:
                    al = float(0.5 * (mat[0, 2] + mat[2, 0]))
                    bl = float(0.5 * (mat[1, 2] + mat[2, 1]))
                    out["conf_iptm_AL"][idx] = al
                    out["conf_iptm_BL"][idx] = bl
                    out["conf_iptm_lig_mean"][idx] = 0.5 * (al + bl)

            cp_gpde = summ.get("chain_pair_gpde")
            if cp_gpde is not None:
                gmat = cp_gpde.detach().cpu().float().numpy() if torch.is_tensor(cp_gpde) else np.asarray(cp_gpde, dtype=np.float32)
                if gmat.shape[0] >= 3 and gmat.shape[1] >= 3:
                    gal = float(0.5 * (gmat[0, 2] + gmat[2, 0]))
                    gbl = float(0.5 * (gmat[1, 2] + gmat[2, 1]))
                    out["conf_gpde_AL"][idx] = gal
                    out["conf_gpde_BL"][idx] = gbl
                    out["conf_gpde_lig_mean"][idx] = 0.5 * (gal + gbl)

            if full_list is not None and j < len(full_list):
                ap = full_list[j]["atom_plddt"]
                if torch.is_tensor(ap):
                    out["conf_lig_plddt"][idx] = float(ap[lig_idx_t].float().mean().item())
                else:
                    out["conf_lig_plddt"][idx] = float(np.asarray(ap, dtype=np.float32)[lig_gidx].mean())

        del plddt_logits, pae_logits, pde_logits, _resolved, res_inputs, summary_list, full_list, sc_dict

    return out


def run_opendde_mode_u(args: argparse.Namespace, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Execute unified-receptor Mode-U scoring with OpenDDE v2."""
    from opendde.model.opendde import update_input_feature_dict
    from opendde.utils.seed import seed_everything
    from opendde.utils.torch_utils import autocasting_disable_decorator, disable_cudnn_benchmark, to_device
    from runner.inference import opendde_kernel_inference_context, update_inference_configs

    if TPL is None:
        raise ImportError("src.common.templates is required for OpenDDE Mode-U scoring.")

    items = json.loads(args.manifest.read_text())
    with args.pose_cache.open("rb") as fh:
        pose_cache = pickle.load(fh)
    prot_u, _, _, _ = _load_receptor_npz(args.receptor_npz)
    n_prot_atoms = int(prot_u.shape[0])

    TPL.install_single_chain_template_patches()
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt_path = args.checkpoint or _opt_path(cfg, "checkpoints", "opendde_v2")
    if ckpt_path is None:
        raise ValueError("OpenDDE v2 checkpoint path required via --checkpoint or config checkpoints.opendde_v2.")
    tpl_dir = args.templates_dir or _opt_path(cfg, "templates_dir")
    rel_dates = args.release_dates or _opt_path(cfg, "release_dates_json") or (
        (tpl_dir.parent / "release_dates.json") if tpl_dir is not None else None
    )
    msa_dir = args.msa_dir or _opt_path(cfg, "msa_dir") or ((_opt_path(cfg, "data_dir") or Path("data")) / "msa")
    kalign_bin = _opt_path(cfg, "tools", "kalign_bin")

    model, configs = _load_opendde_v2(
        ckpt_path=ckpt_path,
        device=device,
        n_cycle=args.n_cycle,
        n_step=200,
        dtype="bf16",
        use_msa=True,
        use_template=True,
    )
    tpl_cache = Path(tempfile.mkdtemp(prefix="opendde_modeu_tpl_"))
    if tpl_dir is None or rel_dates is None:
        raise ValueError("Both --templates-dir and --release-dates (or config equivalents) are required.")
    TPL.configure_k4_templates(
        configs, tpl_dir, rel_dates, tpl_cache, kalign_bin=kalign_bin, enable_tfg=False
    )
    featurizer = TPL.build_holotpl_featurizer(configs)
    TPL.enable_same_seq_k4_templates(featurizer)
    model.to(device)
    model.eval()

    rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    try:
        with opendde_kernel_inference_context(configs), disable_cudnn_benchmark(device):
            for idx, it in enumerate(items, 1):
                lig = str(it.get("lig") or it["target_id"])
                arm_info = it["arms"][args.arm_key] if "arms" in it else it
                t0 = time.perf_counter()
                job = TPL.build_opendde_job(
                    lig, arm_info["ns2b_a3m"], arm_info["ns3_a3m"], it["blind_sdf"], msa_dir=msa_dir
                )
                data, _ = featurizer.featurize(job)
                TPL.apply_template_slice_and_audit(
                    lig, data["input_feature_dict"], arm_info["templates"], int(arm_info.get("slice_k", 4))
                )

                n_tok = int(data["N_token"])
                update_inference_configs(model.configs, n_tok)
                model.configs.skip_amp.confidence_head = False

                fm_cpu = data["input_feature_dict"]
                is_lig_a = fm_cpu["is_ligand"].numpy().astype(bool)
                lig_gidx = np.where(is_lig_a)[0]
                pc = pose_cache[lig]
                od_z = (fm_cpu["ref_element"][lig_gidx].argmax(-1).numpy() + 1).tolist()
                assert od_z == pc["ref_z"], f"{lig}: OpenDDE atomic numbers mismatch pose cache"
                assert int((~is_lig_a).sum()) == n_prot_atoms

                seed_everything(69427, deterministic=False)
                feat = to_device({k: v for k, v in fm_cpu.items()}, device)
                feat["inference_seed"] = torch.tensor(69427, dtype=torch.long, device=device)

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feat = update_input_feature_dict(model.relative_position_encoding.generate_relp(feat))
                    dyn = hasattr(model.configs.infer_setting, "dynamic_chunk_size") and model.configs.infer_setting.dynamic_chunk_size
                    res_chunk = model._get_dynamic_chunk_size(n_tok) if dyn else model.configs.infer_setting.chunk_size
                    s_inputs, s, z = model.get_pairformer_output(
                        input_feature_dict=feat, N_cycle=args.n_cycle, chunk_size=res_chunk
                    )
                    disto_logits = autocasting_disable_decorator(True)(model.distogram_head)(z.float())
                    contact_probs = autocasting_disable_decorator(True)(model.compute_distogram_contact_probs)(z.float())
                    pair_feat = {
                        k: v
                        for k, v in feat.items()
                        if "template_" not in k
                        and k not in ("msa", "has_deletion", "deletion_value", "msa_mask", "profile", "deletion_mean", "token_bonds")
                    }
                    struct_chunk = (
                        model._get_dynamic_chunk_size(pair_feat["parent_residue_idx"].shape[-1])
                        if (model.enable_structural_token_expansion and dyn)
                        else res_chunk
                    )
                    struct_feat, _, _, _ = model.expand_to_structural_tokens(
                        input_feature_dict=pair_feat, s_inputs=s_inputs, s=s, z=z, chunk_size=struct_chunk
                    )

                rep_mask = fm_cpu["distogram_rep_atom_mask"].numpy().astype(bool)
                rep_idx = np.where(rep_mask)[0]
                prot_tok_idx = np.where(~is_lig_a[rep_idx])[0]
                lig_tok_idx = np.where(is_lig_a[rep_idx])[0]
                prot_rep_atom = rep_idx[prot_tok_idx]
                sym_perms_t = torch.as_tensor(pc["sym_perms"], device=device, dtype=torch.long)

                lig_xyz_u = _select_pose_cache_coords(pc, args.receptor_tag)
                prot_rep_u_t = torch.as_tensor(prot_u[prot_rep_atom], device=device, dtype=torch.float32)
                res_1a, lig_best = score_opendde_1a_distogram(
                    disto_logits, prot_tok_idx, lig_tok_idx, prot_rep_u_t, lig_xyz_u, sym_perms_t
                )

                K = lig_xyz_u.shape[0]
                prot_cent = prot_u.mean(axis=0, keepdims=True)
                X_np = np.empty((K, n_prot_atoms + lig_xyz_u.shape[1], 3), dtype=np.float32)
                X_np[:, :n_prot_atoms, :] = (prot_u - prot_cent)[None, :, :]
                X_np[:, n_prot_atoms:, :] = lig_best - prot_cent[None, :, :]
                X_t = torch.as_tensor(X_np, device=device, dtype=torch.float32)

                c1 = score_opendde_1c_confidence(
                    model=model,
                    pair_feat=pair_feat,
                    struct_feat=struct_feat,
                    pair_s_inputs=s_inputs,
                    pair_s=s,
                    pair_z=z,
                    contact_probs=contact_probs,
                    X_centered=X_t,
                    prot_tok_idx=prot_tok_idx,
                    lig_tok_idx=lig_tok_idx,
                    lig_gidx=lig_gidx,
                    chunk_conf=args.chunk_size,
                    n_cycle=args.n_cycle,
                )
                for k in range(K):
                    rows.append(
                        {
                            "target_id": lig,
                            "pose_id": pc["pose_ids"][k],
                            "backbone": "opendde",
                            "receptor_tag": args.receptor_tag,
                            "neg_gpde": -float(c1["conf_gpde_lig_mean"][k]),
                            "neg_pae10": float("nan"),
                            "iptm": float(c1["conf_iptm_lig_mean"][k]),
                            "ipsae_min": float(c1["conf_ipsae_min"][k]),
                            "plddt_lig": float(c1["conf_lig_plddt"][k]),
                            "ranking_score": float(c1["conf_ranking_score"][k]),
                            "disto_raw_lt10": float(res_1a[k]["disto_raw_lt10"]),
                            "disto_pmf_logodds": float(res_1a[k]["disto_pmf_logodds"]),
                        }
                    )
                if idx % 10 == 0 or idx == len(items):
                    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                    print(
                        f"[OpenDDE Mode-U] {idx}/{len(items)} {lig} (K={K}) {time.perf_counter() - t0:.2f}s peakVRAM={peak_gb:.2f} GiB",
                        flush=True,
                    )
                del feat, pair_feat, struct_feat, s_inputs, s, z, disto_logits, contact_probs, X_t
                torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tpl_cache, ignore_errors=True)

    print(f"[OpenDDE Mode-U DONE] {len(rows)} rows in {time.perf_counter() - t_all:.1f}s", flush=True)
    return pd.DataFrame(rows)


# ==============================================================================
# Backbone 2: Protenix-2025 Mode-U (64-bin Distogram + ConfidenceHead `-pae10`)
# ==============================================================================

def precompute_protenix_distogram_context(
    distogram_logits: torch.Tensor,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    min_bin: float = 2.3125,
    max_bin: float = 21.6875,
    no_bins: int = 64,
) -> Dict[str, Any]:
    logits = distogram_logits.float()
    if logits.ndim == 4:
        logits = logits[0]
    dev = logits.device
    pt = torch.as_tensor(prot_tok_idx, device=dev, dtype=torch.long)
    lt = torch.as_tensor(lig_tok_idx, device=dev, dtype=torch.long)
    logits_pl = logits[pt][:, lt, :]
    log_P = F.log_softmax(logits_pl, dim=-1)
    P = torch.exp(log_P)

    boundaries = torch.linspace(min_bin, max_bin, no_bins - 1, device=dev, dtype=torch.float32)
    bw = float((boundaries[1] - boundaries[0]).item())
    centers = torch.cat(
        [boundaries[:1] - 0.5 * bw, 0.5 * (boundaries[:-1] + boundaries[1:]), boundaries[-1:] + 0.5 * bw]
    )
    return {
        "log_P": log_P,
        "p_contact_8": P[..., centers < 8.0].sum(dim=-1),
        "p_contact_12": P[..., centers < 12.0].sum(dim=-1),
        "log_odds_vs_far": log_P - log_P[..., no_bins - 1 : no_bins],
        "boundaries": boundaries,
        "centers": centers,
        "device": dev,
    }


@torch.no_grad()
def score_protenix_1a_distogram(
    disto_ctx: Dict[str, Any],
    prot_rep_xyz_t: torch.Tensor,
    lig_xyz_np: np.ndarray,
    sym_perms_t: torch.Tensor,
) -> Dict[str, Any]:
    """Symmetry-maximized 64-bin Protenix distogram scoring for one pose."""
    dev = disto_ctx["device"]
    log_P = disto_ctx["log_P"]
    w12 = disto_ctx["p_contact_12"]
    w8 = disto_ctx["p_contact_8"]
    lo_far = disto_ctx["log_odds_vs_far"]
    boundaries = disto_ctx["boundaries"]
    centers = disto_ctx["centers"]
    w12_sum = float(w12.sum().item()) + 1e-6
    w8_sum = float(w8.sum().item()) + 1e-6

    lig_xyz = torch.as_tensor(lig_xyz_np, device=dev, dtype=torch.float32)
    S, Nl = sym_perms_t.shape
    d_pl = torch.cdist(prot_rep_xyz_t, lig_xyz)
    bins = (d_pl.unsqueeze(-1) > boundaries).sum(dim=-1).long()
    bins_s = bins[:, sym_perms_t].permute(1, 0, 2)
    d_s = d_pl[:, sym_perms_t].permute(1, 0, 2)
    idx_exp = bins_s.unsqueeze(-1)

    lp_g = torch.gather(log_P.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=idx_exp).squeeze(-1)
    lo_g = torch.gather(lo_far.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=idx_exp).squeeze(-1)
    pmf_lo = lo_g.sum(dim=(1, 2)) / float(Nl)
    c12_ll = (lp_g * w12.unsqueeze(0)).sum(dim=(1, 2)) / w12_sum
    c8_ll = (lp_g * w8.unsqueeze(0)).sum(dim=(1, 2)) / w8_sum
    s_best = int(torch.argmax(pmf_lo).item())

    d_best = d_s[s_best]
    lp_best = lp_g[s_best]
    m10 = d_best < 10.0
    raw_lt10 = float(lp_best[m10].mean().item()) if bool(m10.any().item()) else -10.0

    return {
        "disto_pmf_logodds": float(pmf_lo[s_best].item()),
        "disto_contact12_ll": float(c12_ll[s_best].item()),
        "disto_contact8_ll": float(c8_ll[s_best].item()),
        "disto_raw_lt10": raw_lt10,
        "best_sym_idx": s_best,
    }


@torch.no_grad()
def score_protenix_1c_confidence(
    model: Any,
    configs: Any,
    feat: Dict[str, Any],
    s_inputs: torch.Tensor,
    s_trunk: torch.Tensor,
    z_trunk: torch.Tensor,
    disto_logits: torch.Tensor,
    X_clean: torch.Tensor,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    lig_gidx_t: torch.Tensor,
    chunk_poses: int = 4,
) -> List[Dict[str, float]]:
    """Run Protenix-2025 ConfidenceHead on unified-receptor poses."""
    from protenix.model import sample_confidence
    from protenix.utils.torch_utils import autocasting_disable_decorator

    device = s_trunk.device
    K = int(X_clean.shape[0])
    contact_probs = autocasting_disable_decorator(True)(sample_confidence.compute_contact_prob)(
        distogram_logits=disto_logits.float(),
        **sample_confidence.get_bin_params(configs.loss.distogram),
    )
    plddt_bins = sample_confidence.get_bin_params(configs.loss.plddt)
    pae_bins = sample_confidence.get_bin_params(configs.loss.pae)
    pde_bins = sample_confidence.get_bin_params(configs.loss.pde)

    pt_t = torch.as_tensor(prot_tok_idx, device=device, dtype=torch.long)
    lt_t = torch.as_tensor(lig_tok_idx, device=device, dtype=torch.long)
    rep_mask = feat["distogram_rep_atom_mask"].bool()
    lig_asym = int(torch.unique(feat["asym_id"][lt_t])[0].item())

    out: List[Dict[str, float]] = []
    for s0 in range(0, K, chunk_poses):
        s1 = min(s0 + chunk_poses, K)
        c_sub = X_clean[s0:s1]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            plddt_logits, pae_logits, pde_logits, _resolved = model.run_confidence_head(
                input_feature_dict=feat,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                pair_mask=None,
                x_pred_coords=c_sub,
                triangle_multiplicative=configs.triangle_multiplicative,
                triangle_attention=configs.triangle_attention,
                inplace_safe=False,
                chunk_size=None,
            )
        summary_list, _ = autocasting_disable_decorator(True)(
            sample_confidence.compute_full_data_and_summary
        )(
            configs=configs,
            pae_logits=pae_logits.float(),
            plddt_logits=plddt_logits.float(),
            pde_logits=pde_logits.float(),
            contact_probs=contact_probs,
            token_asym_id=feat["asym_id"],
            token_has_frame=feat["has_frame"],
            atom_coordinate=c_sub,
            atom_to_token_idx=feat["atom_to_token_idx"],
            atom_is_polymer=1 - feat["is_ligand"],
            N_recycle=int(configs.model.N_cycle),
            interested_atom_mask=None,
            return_full_data=False,
        )
        atom_plddt = autocasting_disable_decorator(True)(sample_confidence.logits_to_score)(
            plddt_logits.float(), **plddt_bins
        )
        pae_mat = autocasting_disable_decorator(True)(sample_confidence.logits_to_score)(
            pae_logits.float(), **pae_bins
        )
        pde_mat = autocasting_disable_decorator(True)(sample_confidence.logits_to_score)(
            pde_logits.float(), **pde_bins
        )
        rep_coords = c_sub[:, rep_mask, :]

        for bi in range(s1 - s0):
            sc = summary_list[bi]
            lig_plddt = float(atom_plddt[bi, lig_gidx_t].mean().item())
            d_pl = torch.cdist(rep_coords[bi, pt_t], rep_coords[bi, lt_t])
            m10 = d_pl < 10.0
            pae_pl = pae_mat[bi][pt_t][:, lt_t]
            pae_lp = pae_mat[bi][lt_t][:, pt_t].T
            pde_pl = pde_mat[bi][pt_t][:, lt_t]
            if bool(m10.any().item()):
                pae_pl_c10 = float((0.5 * (pae_pl[m10] + pae_lp[m10])).mean().item())
                pde_pl_c10 = float(pde_pl[m10].mean().item())
            else:
                pae_pl_c10 = float((0.5 * (pae_pl + pae_lp)).mean().item())
                pde_pl_c10 = float(pde_pl.mean().item())

            c_iptm = sc["chain_iptm"].detach().cpu().float().tolist()
            cp_iptm = sc["chain_pair_iptm"].detach().cpu().float().tolist()
            cp_gpde = sc["chain_pair_gpde"].detach().cpu().float().tolist()
            prot_chains = [ci for ci in range(len(c_iptm)) if ci != lig_asym]
            lig_prot_iptm = float(np.mean([cp_iptm[lig_asym][ci] for ci in prot_chains]))
            lig_prot_gpde = float(np.mean([cp_gpde[lig_asym][ci] for ci in prot_chains]))

            out.append(
                {
                    "ranking_score": float(sc["ranking_score"].detach().cpu().item()),
                    "iptm": float(sc["iptm"].detach().cpu().item()),
                    "lig_prot_iptm": lig_prot_iptm,
                    "lig_plddt": lig_plddt,
                    "neg_gpde": -lig_prot_gpde,
                    "neg_pae10": -pae_pl_c10,
                    "neg_pde10": -pde_pl_c10,
                }
            )
        del plddt_logits, pae_logits, pde_logits, _resolved, atom_plddt, pae_mat, pde_mat
    del contact_probs
    return out


def run_protenix_mode_u(args: argparse.Namespace, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Execute unified-receptor Mode-U scoring with Protenix-2025."""
    from protenix.data.inference.infer_dataloader import get_inference_dataloader
    from protenix.model.protenix import update_input_feature_dict
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import to_device

    if TPL is None:
        raise ImportError("src.common.templates is required for Protenix Mode-U scoring.")

    items = json.loads(args.manifest.read_text())
    with args.pose_cache.open("rb") as fh:
        pose_cache = pickle.load(fh)
    prot_u, _, _, _ = _load_receptor_npz(args.receptor_npz)
    n_prot_atoms = int(prot_u.shape[0])
    prot_cent = prot_u.mean(axis=0, keepdims=True)
    prot_centered = prot_u - prot_cent

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt_path = args.checkpoint or _opt_path(cfg, "checkpoints", "protenix")
    if ckpt_path is None:
        raise ValueError("Protenix checkpoint required via --checkpoint or config checkpoints.protenix.")
    tpl_dir = args.templates_dir or _opt_path(cfg, "templates_dir")
    rel_dates = args.release_dates or _opt_path(cfg, "release_dates_json") or (
        (tpl_dir.parent / "release_dates.json") if tpl_dir is not None else None
    )
    msa_dir = args.msa_dir or _opt_path(cfg, "msa_dir") or ((_opt_path(cfg, "data_dir") or Path("data")) / "msa")
    kalign_bin = _opt_path(cfg, "tools", "kalign_bin") or Path("kalign")

    if LORA is not None:
        LORA.install_holo_template_patches(use_mc_coupling=True)
    model, configs = _load_protenix_2025(
        ckpt_path=ckpt_path,
        device=device,
        dtype="bf16",
        use_template=True,
        n_cycle=args.n_cycle,
        kalign_binary_path=str(kalign_bin),
    )

    protein_chains = [
        {
            "sequence": TPL.ZIKA_NS2B_SEQ,
            "pairedMsaPath": str(msa_dir / "1" / "pairing.a3m"),
            "unpairedMsaPath": str(msa_dir / "1" / "non_pairing.a3m"),
        },
        {
            "sequence": TPL.ZIKA_NS3_SEQ,
            "pairedMsaPath": str(msa_dir / "0" / "pairing.a3m"),
            "unpairedMsaPath": str(msa_dir / "0" / "non_pairing.a3m"),
        },
    ]
    records = []
    for it in items:
        lig = str(it.get("lig") or it["target_id"])
        arm = it["arms"][args.arm_key] if "arms" in it else it
        seqs = []
        for ci, pc_c in enumerate(protein_chains):
            seqs.append(
                {
                    "proteinChain": {
                        "sequence": pc_c["sequence"],
                        "count": 1,
                        "unpairedMsaPath": pc_c["unpairedMsaPath"],
                        "pairedMsaPath": pc_c["pairedMsaPath"],
                        "templatesPath": arm["ns2b_a3m"] if ci == 0 else arm["ns3_a3m"],
                    }
                }
            )
        seqs.append({"ligand": {"ligand": f"FILE_{it['blind_sdf']}", "count": 1}})
        records.append({"name": lig, "covalent_bonds": [], "sequences": seqs})

    with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as tf:
        json.dump(records, tf, indent=2)
        in_json = Path(tf.name)

    all_rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    try:
        configs.input_json_path = str(in_json)
        configs.num_workers = 0
        configs.data.template.prot_template_mmcif_dir = str(tpl_dir)
        configs.data.template.release_dates_path = str(rel_dates)
        configs.data.template.prot_template_cache_dir = None
        configs.data.template.fetch_remote = False

        dl = get_inference_dataloader(configs=configs)
        if LORA is not None:
            LORA.configure_template_dataloader(dl, max_template_date="2025-06-30", zero_center_positions=False)

        for idx, batch in enumerate(dl, 1):
            data, _aa, err = batch[0]
            lig = str(data["sample_name"])
            assert not err, f"{lig}: dataloader error {err}"
            t0 = time.perf_counter()
            feat = to_device(data["input_feature_dict"], device)

            pc = pose_cache[lig]
            lig_xyz_u = _select_pose_cache_coords(pc, args.receptor_tag)
            sym_perms = pc["sym_perms"]
            K = lig_xyz_u.shape[0]

            is_lig_a = feat["is_ligand"].detach().cpu().numpy() > 0.5
            px_z = (feat["ref_element"].argmax(dim=-1).detach().cpu().numpy()[is_lig_a] + 1).tolist()
            assert px_z == pc["ref_z"], f"{lig}: atomic numbers mismatch pose cache"
            assert int((~is_lig_a).sum()) == n_prot_atoms

            n_token = int(feat["residue_index"].shape[-1])
            chunk_size = model._get_dynamic_chunk_size(n_token) if hasattr(model, "_get_dynamic_chunk_size") else 4
            seed_everything(_stable_seed(f"px2025_trunk:{lig}") % 1_000_000, deterministic=False)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                feat = model.relative_position_encoding.generate_relp(feat)
                feat = update_input_feature_dict(feat)
                s_inputs, s_cur, z_cur = model.get_pairformer_output(
                    input_feature_dict=feat,
                    N_cycle=args.n_cycle,
                    inplace_safe=True,
                    chunk_size=chunk_size,
                    mc_dropout=False,
                )
                disto_logits = model.distogram_head(z_cur.float())

            rep_mask = feat["distogram_rep_atom_mask"].detach().cpu().numpy() > 0.5
            rep_idx = np.where(rep_mask)[0]
            prot_tok_idx = np.where(~is_lig_a[rep_idx])[0]
            lig_tok_idx = np.where(is_lig_a[rep_idx])[0]
            prot_rep_atom = rep_idx[prot_tok_idx]
            lig_gidx = np.where(is_lig_a)[0]

            d_cfg = configs.loss.distogram
            disto_ctx = precompute_protenix_distogram_context(
                disto_logits,
                prot_tok_idx=prot_tok_idx,
                lig_tok_idx=lig_tok_idx,
                min_bin=float(d_cfg.min_bin),
                max_bin=float(d_cfg.max_bin),
                no_bins=int(d_cfg.no_bins),
            )
            prot_rep_u_t = torch.as_tensor(prot_u[prot_rep_atom], device=device, dtype=torch.float32)
            sym_perms_t = torch.as_tensor(sym_perms, device=device, dtype=torch.long)

            lig_xyz_best = np.empty_like(lig_xyz_u)
            r1a_list: List[Dict[str, Any]] = []
            for k in range(K):
                r1a = score_protenix_1a_distogram(disto_ctx, prot_rep_u_t, lig_xyz_u[k], sym_perms_t)
                r1a_list.append(r1a)
                lig_xyz_best[k] = lig_xyz_u[k][sym_perms[r1a["best_sym_idx"]]]

            X_clean_np = np.empty((K, n_prot_atoms + lig_xyz_u.shape[1], 3), dtype=np.float32)
            X_clean_np[:, :n_prot_atoms, :] = prot_centered[None, :, :]
            X_clean_np[:, n_prot_atoms:, :] = lig_xyz_best - prot_cent[None, :, :]
            X_clean_t = torch.as_tensor(X_clean_np, device=device, dtype=torch.float32)
            lig_gidx_t = torch.as_tensor(lig_gidx, device=device, dtype=torch.long)

            res_1c = score_protenix_1c_confidence(
                model=model,
                configs=configs,
                feat=feat,
                s_inputs=s_inputs.float(),
                s_trunk=s_cur.float(),
                z_trunk=z_cur.float(),
                disto_logits=disto_logits,
                X_clean=X_clean_t,
                prot_tok_idx=prot_tok_idx,
                lig_tok_idx=lig_tok_idx,
                lig_gidx_t=lig_gidx_t,
                chunk_poses=args.chunk_size,
            )
            for k in range(K):
                rk = res_1c[k]
                all_rows.append(
                    {
                        "target_id": lig,
                        "pose_id": pc["pose_ids"][k],
                        "backbone": "protenix",
                        "receptor_tag": args.receptor_tag,
                        "neg_gpde": float(rk["neg_gpde"]),
                        "neg_pae10": float(rk["neg_pae10"]),
                        "neg_pde10": float(rk["neg_pde10"]),
                        "iptm": float(rk["lig_prot_iptm"]),
                        "plddt_lig": float(rk["lig_plddt"]),
                        "ranking_score": float(rk["ranking_score"]),
                        "disto_pmf_logodds": float(r1a_list[k]["disto_pmf_logodds"]),
                        "disto_raw_lt10": float(r1a_list[k]["disto_raw_lt10"]),
                    }
                )
            if idx % 10 == 0 or idx == len(items):
                peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                print(
                    f"[Protenix Mode-U] {idx}/{len(items)} {lig} (K={K}) {time.perf_counter() - t0:.2f}s peakVRAM={peak_gb:.2f} GiB",
                    flush=True,
                )
            del feat, s_inputs, s_cur, z_cur, disto_logits, disto_ctx, X_clean_t
            torch.cuda.empty_cache()
    finally:
        in_json.unlink(missing_ok=True)

    print(f"[Protenix Mode-U DONE] {len(all_rows)} rows in {time.perf_counter() - t_all:.1f}s", flush=True)
    return pd.DataFrame(all_rows)


# ==============================================================================
# Backbone 3: ESMFold2.1 Mode-U (ConfidenceHead + 64-bin Distogram + SDEdit Drift)
# ==============================================================================

def build_esm_to_receptor_prot_indices(
    feats: Dict[str, torch.Tensor],
    prot_atom_map: Dict[Tuple[int, int, str], int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map ESMFold2.1 1,624 protein atoms onto the unified receptor's 1,626-atom ordering."""
    atm_mask = feats["atom_attention_mask"][0].bool().cpu().numpy()
    tok_mask = feats["token_attention_mask"][0].bool().cpu().numpy()
    a2t = feats["atom_to_token"][0].cpu().numpy()
    asym = feats["asym_id"][0].cpu().numpy()
    ridx = feats["residue_index"][0].cpu().numpy()
    mol_type = feats["mol_type"][0].cpu().numpy()
    ref_chars = feats["ref_atom_name_chars"][0].cpu().numpy()

    prot_tok_indices = np.where((mol_type == 0) & tok_mask)[0]
    prot_gidx = np.where((mol_type[a2t] == 0) & atm_mask)[0]
    esm_to_u: List[int] = []
    for ai in prot_gidx:
        ti = int(a2t[ai])
        an = "".join(chr(int(c) + 32) for c in ref_chars[ai] if int(c) != 0).strip()
        key = (int(asym[ti]), int(ridx[ti]), an)
        assert key in prot_atom_map, f"Missing protein atom in unified receptor map: {key}"
        esm_to_u.append(prot_atom_map[key])
    assert len(prot_tok_indices) == 214, f"Expected 214 protein tokens, got {len(prot_tok_indices)}"
    assert len(esm_to_u) == 1624, f"Expected 1624 ESMFold2.1 protein atoms, got {len(esm_to_u)}"
    return prot_gidx, np.asarray(esm_to_u, dtype=np.int64), prot_tok_indices


def build_esm_ligand_mapping(
    lbl: str,
    blind_sdf: str,
    smiles: str,
    cache_ref_z: Sequence[int],
    cache_sym_perms: np.ndarray,
    feats: Dict[str, torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Chem.Mol]:
    """Map pose-cache ligand atom indices to ESMFold2.1 atom ordering via graph isomorphism."""
    m_blind = Chem.RemoveAllHs(Chem.SDMolSupplier(blind_sdf, removeHs=True, sanitize=False)[0])
    try:
        Chem.SanitizeMol(m_blind)
    except Exception:
        pass
    z_blind = [a.GetAtomicNum() for a in m_blind.GetAtoms()]
    assert list(cache_ref_z) == z_blind, f"{lbl}: cache atomic numbers != blind_sdf"

    m_smi = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    z_smi = [a.GetAtomicNum() for a in m_smi.GetAtoms()]

    a2t = feats["atom_to_token"][0].cpu().numpy()
    mol_type = feats["mol_type"][0].cpu().numpy()
    atm_mask = feats["atom_attention_mask"][0].bool().cpu().numpy()
    tok_mask = feats["token_attention_mask"][0].bool().cpu().numpy()
    disto_idx = feats["distogram_atom_idx"][0].cpu().numpy()
    ref_elem = feats["ref_element"][0].cpu().numpy()

    lig_gidx = np.where((mol_type[a2t] == 3) & atm_mask)[0]
    lig_tok_indices = np.where((mol_type == 3) & tok_mask)[0]
    z_esm = ref_elem[lig_gidx].tolist()

    assert len(lig_gidx) == len(z_smi) == len(z_blind), f"{lbl}: ligand heavy atom count mismatch"
    assert z_esm == z_smi, f"{lbl}: ESM ref_element != RDKit SMILES atomic numbers"
    assert np.array_equal(disto_idx[lig_tok_indices], lig_gidx), f"{lbl}: ligand not 1:1 token-to-disto"

    match = m_blind.GetSubstructMatch(m_smi, useChirality=True)
    if not match or len(match) != len(z_smi):
        match = m_blind.GetSubstructMatch(m_smi, useChirality=False)
    assert match and len(match) == len(z_smi), f"{lbl}: ligand graph isomorphism failed"
    blind_to_esm = np.asarray(match, dtype=np.int64)
    assert [z_blind[i] for i in blind_to_esm] == z_esm, f"{lbl}: mapped element mismatch"

    inv_map = np.empty_like(blind_to_esm)
    inv_map[blind_to_esm] = np.arange(len(blind_to_esm))
    sym_perms_esm = np.asarray(
        [[int(inv_map[p[int(blind_to_esm[i])]]) for i in range(len(blind_to_esm))] for p in cache_sym_perms],
        dtype=np.int64,
    )
    return lig_gidx, lig_tok_indices, blind_to_esm, sym_perms_esm, m_smi


def verify_covalent_bonds_and_insertion(
    lbl: str,
    m_smi: Chem.Mol,
    lig_xyz: np.ndarray,
    X_full: np.ndarray,
    prot_gidx: np.ndarray,
    lig_gidx: np.ndarray,
    prot_u_1624: np.ndarray,
) -> None:
    """Assert zero coordinate corruption after tensor insertion and physical covalent bond lengths."""
    err_p = float(np.max(np.abs(X_full[0, prot_gidx] - prot_u_1624)))
    err_l = float(np.max(np.abs(X_full[:, lig_gidx] - lig_xyz)))
    assert err_p == 0.0 and err_l == 0.0, f"{lbl}: tensor insertion mismatch err_p={err_p} err_l={err_l}"
    for bond in m_smi.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        d = np.linalg.norm(lig_xyz[:, u, :] - lig_xyz[:, v, :], axis=-1)
        assert float(d.min()) > 0.8 and float(d.max()) < 2.5, (
            f"{lbl}: unphysical ligand bond ({u}-{v}): min={d.min():.3f}, max={d.max():.3f}"
        )


@torch.inference_mode()
def run_esmfold21_trunk_once(
    model: Any,
    feats: Dict[str, torch.Tensor],
    prot_lm_hs: torch.Tensor,
    *,
    trunk_seed: int = 0,
    num_loops: int = 20,
    lm_dropout: float = 0.0,
    msa_max_depth: int = 1024,
    msa_column_mask_rate: float = 0.0,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Run ESMFold2.1 Parcae trunk once per target using precomputed protein LM hidden states."""
    from esm.models.esmfold2.processor import _lm_dropout_context, _seed_context

    tok_mask = feats["token_attention_mask"]
    atm_mask = feats["atom_attention_mask"]
    atom_to_token = feats["atom_to_token"]
    ref_pos = feats["ref_pos"]
    ref_element = feats["ref_element"]
    ref_charge = feats["ref_charge"]
    ref_atom_name_chars = feats["ref_atom_name_chars"]
    ref_space_uid = feats["ref_space_uid"]
    residue_index = feats["residue_index"]
    asym_id = feats["asym_id"]
    sym_id = feats["sym_id"]
    entity_id = feats["entity_id"]
    mol_type = feats["mol_type"]
    res_type = feats["res_type"]
    token_index = feats["token_index"]
    token_bonds = feats["token_bonds"]

    B, L = tok_mask.shape
    L_prot = prot_lm_hs.shape[1]
    assert L >= L_prot and bool((mol_type[0, :L_prot] == 0).all().item())
    lm_hs = torch.zeros(
        (B, L, prot_lm_hs.shape[2], prot_lm_hs.shape[3]),
        device=device,
        dtype=prot_lm_hs.dtype,
    )
    lm_hs[:, :L_prot] = prot_lm_hs

    with _seed_context(trunk_seed), _lm_dropout_context(model, lm_dropout):
        total_steps = max(1, num_loops + 1)
        num_res_types = int(model.config.num_res_types)
        max_atomic_num = int(model.config.max_atomic_number)
        char_vocab_size = int(model.config.char_vocab_size)

        res_type_oh = F.one_hot(res_type.long(), num_classes=num_res_types).float() * tok_mask.unsqueeze(-1).float()
        msa = feats.get("msa")
        msa_mask = feats.get("msa_attention_mask")
        has_deletion = feats.get("has_deletion")
        deletion_value = feats.get("deletion_value")
        deletion_mean = feats.get("deletion_mean")
        if msa is not None:
            msa_oh_profile = F.one_hot(msa.long(), num_classes=num_res_types).float()
            if msa_mask is not None:
                mf = msa_mask.float().unsqueeze(-1)
                valid_cnt = msa_mask.float().sum(dim=1).clamp(min=1)
                profile = (msa_oh_profile * mf).sum(dim=1) / valid_cnt.unsqueeze(-1)
            else:
                profile = msa_oh_profile.mean(dim=1)
        else:
            profile = res_type_oh
        if deletion_mean is None:
            deletion_mean = torch.zeros(B, L, device=device)

        atm_mask_f = atm_mask.float()
        ref_element_oh = F.one_hot(ref_element.long(), num_classes=max_atomic_num).float() * atm_mask_f.unsqueeze(-1)
        ref_atom_name_chars_oh = (
            F.one_hot(ref_atom_name_chars.long(), num_classes=char_vocab_size).float()
            * atm_mask_f.unsqueeze(-1).unsqueeze(-1)
        )
        atom_to_token_m = atom_to_token * atm_mask.long()

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            x_inputs = model.inputs_embedder(
                aatype=res_type_oh,
                profile=profile.float(),
                deletion_mean=deletion_mean.float(),
                ref_pos=ref_pos,
                atom_attention_mask=atm_mask,
                ref_space_uid=ref_space_uid,
                ref_charge=ref_charge,
                ref_element=ref_element_oh,
                ref_atom_name_chars=ref_atom_name_chars_oh,
                atom_to_token=atom_to_token_m,
            )
            z_init = model.z_init_1(x_inputs).unsqueeze(2) + model.z_init_2(x_inputs).unsqueeze(1)
            rel_pos = model.rel_pos(
                residue_index=residue_index,
                asym_id=asym_id,
                sym_id=sym_id,
                entity_id=entity_id,
                token_index=token_index,
            )
            token_bonds_enc = model.token_bonds(token_bonds.float())
            z_init = z_init + rel_pos + token_bonds_enc
            lm_z = model.language_model(lm_hs.detach())
            del lm_hs

            pair_mask = tok_mask[:, :, None].float() * tok_mask[:, None, :].float()
            z = model._init_pair_state(z_init)
            a, b_mat = model._discretized_dynamics()
            a = a.view(1, 1, 1, -1).to(device=z.device, dtype=z.dtype)
            b_mat = b_mat.to(device=z.device, dtype=z.dtype)
            msa_inputs = model._msa_inputs(
                msa, msa_mask, has_deletion, deletion_value, x_inputs, msa_max_depth, msa_column_mask_rate
            )
            z = model._run_one_loop(
                z=z,
                z_init=z_init,
                lm_z=lm_z,
                _msa_inputs=msa_inputs,
                pair_mask=pair_mask,
                a=a,
                b_mat=b_mat,
                tok_mask=tok_mask,
                total_steps=total_steps,
            )
            del z_init, lm_z, msa_inputs, a, b_mat
            z = model.parcae_readout(z)
            z = model.parcae_coda(z, pair_attention_mask=pair_mask).float()

        distogram_logits = model._distogram_logits(z)

    return {
        "x_inputs": x_inputs.detach(),
        "z": z.detach(),
        "rel_pos": rel_pos.detach(),
        "token_bonds_enc": token_bonds_enc.detach(),
        "distogram_logits": distogram_logits.detach().float(),
        "ref_element_oh": ref_element_oh.detach(),
        "ref_atom_name_chars_oh": ref_atom_name_chars_oh.detach(),
        "atom_to_token_m": atom_to_token_m.detach(),
    }


@torch.inference_mode()
def score_esmfold21_distogram_64bin(
    disto_logits: torch.Tensor,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    prot_rep_xyz_u: np.ndarray,
    lig_xyz_u: np.ndarray,
    sym_perms: np.ndarray,
    device: torch.device,
) -> Tuple[List[Dict[str, float]], np.ndarray]:
    """Symmetry-aware 64-bin distogram scoring (2.0-22.0 A) for ESMFold2.1."""
    logits = disto_logits[0].float()
    pt = torch.as_tensor(prot_tok_idx, device=device, dtype=torch.long)
    lt = torch.as_tensor(lig_tok_idx, device=device, dtype=torch.long)
    logits_pl = logits[pt][:, lt, :]
    log_P = F.log_softmax(logits_pl, dim=-1)
    P = torch.exp(log_P)

    no_bins = logits.shape[-1]
    edges_all = torch.linspace(2.0, 22.0, no_bins + 1, device=device, dtype=torch.float32)
    boundaries = edges_all[1:-1]
    centers = 0.5 * (edges_all[:-1] + edges_all[1:])
    w12 = P[..., centers < 12.0].sum(dim=-1)
    w12_sum = float(w12.sum().item()) + 1e-6
    lo_far = log_P - log_P[..., no_bins - 1 : no_bins]

    prot_rep_t = torch.as_tensor(prot_rep_xyz_u, device=device, dtype=torch.float32)
    sym_perms_t = torch.as_tensor(sym_perms, device=device, dtype=torch.long)
    S, Nl = sym_perms_t.shape
    K = lig_xyz_u.shape[0]

    res: List[Dict[str, float]] = []
    lig_best = np.empty_like(lig_xyz_u)
    for k in range(K):
        lxyz = torch.as_tensor(lig_xyz_u[k], device=device, dtype=torch.float32)
        d_pl = torch.cdist(prot_rep_t, lxyz)
        bins = (d_pl.unsqueeze(-1) > boundaries).sum(dim=-1).long()
        bins_s = bins[:, sym_perms_t].permute(1, 0, 2)
        d_s = d_pl[:, sym_perms_t].permute(1, 0, 2)
        lp_g = torch.gather(log_P.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=bins_s.unsqueeze(-1)).squeeze(-1)
        lo_g = torch.gather(lo_far.unsqueeze(0).expand(S, -1, -1, -1), dim=-1, index=bins_s.unsqueeze(-1)).squeeze(-1)

        pmf_lo = lo_g.sum(dim=(1, 2)) / float(Nl)
        c12_ll = (lp_g * w12.unsqueeze(0)).sum(dim=(1, 2)) / w12_sum
        s_best = int(torch.argmax(pmf_lo).item())
        d_best = d_s[s_best]
        lp_best = lp_g[s_best]
        m10 = d_best < 10.0
        disto_ll_pkt = float(lp_best[m10].mean().item()) if bool(m10.any().item()) else -10.0

        res.append(
            {
                "disto_ll_lig_pkt": disto_ll_pkt,
                "disto_pmf_lo": float(pmf_lo[s_best].item()),
                "disto_c12_ll": float(c12_ll[s_best].item()),
            }
        )
        lig_best[k] = lig_xyz_u[k][sym_perms[s_best]]
    return res, lig_best


@torch.inference_mode()
def extract_esmfold21_1c_metrics(
    model: Any,
    feats: Dict[str, torch.Tensor],
    trunk: Dict[str, torch.Tensor],
    x_pred_t: torch.Tensor,
    prot_gidx: np.ndarray,
    lig_gidx: np.ndarray,
    prot_tok_idx: np.ndarray,
    lig_tok_idx: np.ndarray,
    chunk_k: int = 4,
) -> List[Dict[str, float]]:
    """Run microbatched ESMFold2.1 ConfidenceHead and extract rich pocket/ligand metrics."""
    K = x_pred_t.shape[0]
    keys = ("iptm", "ptm", "pair_chains_iptm", "plddt_per_atom", "pae", "pde")
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    for i0 in range(0, K, chunk_k):
        i1 = min(i0 + chunk_k, K)
        conf_out = model.confidence_head(
            s_inputs=trunk["x_inputs"],
            z=trunk["z"],
            x_pred=x_pred_t[i0:i1],
            distogram_atom_idx=feats["distogram_atom_idx"],
            token_attention_mask=feats["token_attention_mask"],
            atom_to_token=trunk["atom_to_token_m"],
            atom_attention_mask=feats["atom_attention_mask"],
            asym_id=feats["asym_id"],
            mol_type=feats["mol_type"],
            num_diffusion_samples=i1 - i0,
            relative_position_encoding=trunk["rel_pos"],
            token_bonds_encoding=trunk["token_bonds_enc"],
        )
        for key in keys:
            parts[key].append(conf_out[key].detach().cpu().numpy())
        del conf_out

    iptm_np = np.concatenate(parts["iptm"], axis=0)
    ptm_np = np.concatenate(parts["ptm"], axis=0)
    pci_np = np.concatenate(parts["pair_chains_iptm"], axis=0)
    plddt_atom_np = np.concatenate(parts["plddt_per_atom"], axis=0)
    pae_np = np.concatenate(parts["pae"], axis=0)
    pde_np = np.concatenate(parts["pde"], axis=0)

    disto_idx_np = feats["distogram_atom_idx"][0].cpu().numpy()
    prot_rep_gidx = disto_idx_np[prot_tok_idx]
    x_cpu = x_pred_t.detach().cpu().numpy()

    rows: List[Dict[str, float]] = []
    for k in range(K):
        P_rep = x_cpu[k, prot_rep_gidx]
        L_xyz = x_cpu[k, lig_gidx]
        D_rep = np.linalg.norm(P_rep[:, None, :] - L_xyz[None, :, :], axis=-1).min(axis=1)
        pkt_local = np.where(D_rep <= 10.0)[0]
        if len(pkt_local) < 5:
            pkt_local = np.argsort(D_rep)[:20]
        pkt_toks = prot_tok_idx[pkt_local]

        pae_k = pae_np[k]
        pde_k = pde_np[k]
        pae_sym_pkt = 0.5 * (
            pae_k[np.ix_(lig_tok_idx, pkt_toks)] + pae_k[np.ix_(pkt_toks, lig_tok_idx)].T
        )
        pde_pkt = 0.5 * (
            pde_k[np.ix_(lig_tok_idx, pkt_toks)] + pde_k[np.ix_(pkt_toks, lig_tok_idx)].T
        )
        pde_prot = 0.5 * (
            pde_k[np.ix_(lig_tok_idx, prot_tok_idx)] + pde_k[np.ix_(prot_tok_idx, lig_tok_idx)].T
        )
        lig_plddt = plddt_atom_np[k, lig_gidx]

        rows.append(
            {
                "iptm": float(iptm_np[k]),
                "ptm": float(ptm_np[k]),
                "pair_chains_iptm_BL": float(pci_np[k, 2, 1]),
                "pair_chains_iptm_AL": float(pci_np[k, 2, 0]),
                "plddt_lig_mean": float(lig_plddt.mean()),
                "pae_lig_pkt_mean": float(pae_sym_pkt.mean()),
                "pde_lig_pkt_mean": float(pde_pkt.mean()),
                "pde_lig_prot_mean": float(pde_prot.mean()),
                "ipsae_min": _compute_ipsae_min_from_pae(pae_k, prot_tok_idx, lig_tok_idx, pae_cutoff=10.0),
            }
        )
    return rows


@torch.inference_mode()
def run_esmfold21_sdedit_drift(
    lbl: str,
    frame_tag: str,
    model: Any,
    feats: Dict[str, torch.Tensor],
    trunk: Dict[str, torch.Tensor],
    X_t: torch.Tensor,
    lig_gidx_t: torch.Tensor,
    poc_idx_t: torch.Tensor,
    sym_perms_t: torch.Tensor,
    n_seeds: int = 8,
    sigma0: float = 1.5,
    steps: int = 10,
) -> np.ndarray:
    """Measure multi-seed low-sigma ODE SDEdit stability drift [n_seeds, K] in Angstroms."""
    K, n_atoms, _ = X_t.shape
    device = X_t.device
    dm = model.structure_head.diffusion_module
    sigma_data = float(model.config.structure_head.diffusion_module.sigma_data)
    atm_mask_1 = feats["atom_attention_mask"][0].bool()
    atom_mask_k = feats["atom_attention_mask"].repeat_interleave(K, 0).float()
    inference_cache: Dict[str, Any] = {}

    p_exp = 7.0
    inv_p = 1.0 / p_exp
    s_min = 0.0004 * sigma_data
    k_idx = torch.arange(steps, device=device, dtype=torch.float32)
    sched = (sigma0**inv_p + (k_idx / max(1, steps - 1)) * (s_min**inv_p - sigma0**inv_p)).pow(p_exp)
    sched = F.pad(sched, (0, 1), value=0.0)

    drifts = np.zeros((n_seeds, K), dtype=np.float64)
    for m in range(n_seeds):
        R_s, tr_s, eps_s = _make_crn(f"esm21_sdedit:{lbl}:{frame_tag}:m={m}", n_atoms, device)
        X_init = torch.matmul(X_t, R_s) + tr_s.unsqueeze(0)
        X_init[:, ~atm_mask_1, :] = 0.0
        eps_m = eps_s.clone()
        eps_m[~atm_mask_1, :] = 0.0
        x_cur = X_init + float(sched[0].item()) * eps_m.unsqueeze(0)

        for step_i in range(steps):
            s_tm = float(sched[step_i].item())
            s_t = float(sched[step_i + 1].item())
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                x_den = dm(
                    x_noisy=x_cur,
                    t_hat=torch.full((1,), s_tm, device=device, dtype=torch.float32),
                    ref_pos=feats["ref_pos"],
                    ref_charge=feats["ref_charge"],
                    ref_mask=feats["atom_attention_mask"],
                    ref_element=trunk["ref_element_oh"],
                    ref_atom_name_chars=trunk["ref_atom_name_chars_oh"],
                    ref_space_uid=feats["ref_space_uid"],
                    tok_idx=trunk["atom_to_token_m"],
                    s_inputs=trunk["x_inputs"],
                    s_trunk=None,
                    z_trunk=trunk["z"],
                    relative_position_encoding=trunk["rel_pos"],
                    asym_id=feats["asym_id"],
                    residue_index=feats["residue_index"],
                    entity_id=feats["entity_id"],
                    token_index=feats["token_index"],
                    sym_id=feats["sym_id"],
                    token_attention_mask=feats["token_attention_mask"],
                    num_diffusion_samples=K,
                    return_token_repr=False,
                    return_atom_repr=False,
                    inference_cache=inference_cache,
                )["x_denoised"].float()
            x_cur_aln = model.structure_head._weighted_rigid_align(
                x_cur.float(), x_den.float(), atom_mask_k, atom_mask_k
            )
            x_cur = x_cur_aln + (s_t - s_tm) * ((x_cur_aln - x_den) / max(s_tm, 1e-6))

        R_p, t_p = _kabsch_align_torch(x_cur[:, poc_idx_t, :], X_init[:, poc_idx_t, :])
        lig_fin_aln = torch.bmm(x_cur[:, lig_gidx_t, :], R_p.transpose(1, 2)) + t_p
        _, r_drift, _ = _sym_min_rmsd_batch(lig_fin_aln, X_init[:, lig_gidx_t, :], sym_perms_t)
        drifts[m] = r_drift
    return drifts


def run_esmfold21_mode_u(args: argparse.Namespace, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Execute unified-receptor Mode-U scoring with ESMFold2.1."""
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        EsmFold2Model,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    if TPL is None:
        raise ImportError("src.common.templates is required for ESMFold2.1 MSA helpers.")

    items = json.loads(args.manifest.read_text())
    with args.pose_cache.open("rb") as fh:
        pose_cache = pickle.load(fh)
    u_coords, u_cryst, prot_atom_map, _ = _load_receptor_npz(args.receptor_npz)
    if prot_atom_map is None:
        raise ValueError(
            f"Receptor NPZ {args.receptor_npz} must contain chain/res_idx/atom_name arrays for ESMFold2.1 mapping."
        )

    snapshot = args.checkpoint or _opt_path(cfg, "checkpoints", "esmfold21")
    if snapshot is None:
        raise ValueError("ESMFold2.1 snapshot path required via --checkpoint or config checkpoints.esmfold21.")
    hs_cache = args.hs_cache or _opt_path(cfg, "checkpoints", "esmfold21_hs_cache")
    if hs_cache is None:
        raise ValueError("ESMC hidden-state cache path required via --hs-cache or config checkpoints.esmfold21_hs_cache.")

    msa_dir = args.msa_dir or _opt_path(cfg, "msa_dir") or ((_opt_path(cfg, "data_dir") or Path("data")) / "msa")
    ns2b_seq, ns2b_msa = _build_keyed_esm_msa(msa_dir / "1" / "pairing.a3m", msa_dir / "1" / "non_pairing.a3m")
    ns3_seq, ns3_msa = _build_keyed_esm_msa(msa_dir / "0" / "pairing.a3m", msa_dir / "0" / "non_pairing.a3m")
    builder = ESMFold2InputBuilder(ccd_cache=snapshot)

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)

    model = EsmFold2Model.from_pretrained(snapshot, esmc_precision="fp8", device=device).eval()
    model.set_kernel_backend("fused")
    prot_lm_hs = torch.load(hs_cache, map_location=device, weights_only=True)
    if model.esmc is not None:
        model.esmc.to("cpu")
        model._esmc_parked = True
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, it in enumerate(items, 1):
        lig = str(it.get("lig") or it["target_id"])
        smi = str(it["smiles"])
        pc = pose_cache[lig]
        t0 = time.perf_counter()

        spi = StructurePredictionInput(
            sequences=[
                ProteinInput(id="A", sequence=ns2b_seq, msa=ns2b_msa),
                ProteinInput(id="B", sequence=ns3_seq, msa=ns3_msa),
                LigandInput(id="L", smiles=smi),
            ]
        )
        feats, _ = builder.prepare_input(spi, seed=0, device=device)
        prot_gidx, esm_to_u, prot_tok_idx = build_esm_to_receptor_prot_indices(feats, prot_atom_map)
        lig_gidx, lig_tok_idx, blind_to_esm, sym_perms_esm, m_smi = build_esm_ligand_mapping(
            lig, it["blind_sdf"], smi, pc["ref_z"], pc["sym_perms"], feats
        )
        trunk = run_esmfold21_trunk_once(
            model, feats, prot_lm_hs, trunk_seed=0, num_loops=args.n_cycle, device=device
        )

        disto_idx_np = feats["distogram_atom_idx"][0].cpu().numpy()
        prot_rep_loc = np.searchsorted(prot_gidx, disto_idx_np[prot_tok_idx])
        A_pad = int(feats["ref_pos"].shape[1])
        prot_gidx_t = torch.as_tensor(prot_gidx, device=device, dtype=torch.long)
        lig_gidx_t = torch.as_tensor(lig_gidx, device=device, dtype=torch.long)
        sym_perms_t = torch.as_tensor(sym_perms_esm, device=device, dtype=torch.long)

        prot_u_1624 = u_coords[esm_to_u].astype(np.float32)
        f_cryst_1624 = u_cryst[esm_to_u].astype(bool)
        lig_xyz_raw = _select_pose_cache_coords(pc, args.receptor_tag)
        lig_xyz_esm = lig_xyz_raw[:, blind_to_esm, :].astype(np.float32)

        disto_rows, lig_best = score_esmfold21_distogram_64bin(
            trunk["distogram_logits"], prot_tok_idx, lig_tok_idx, prot_u_1624[prot_rep_loc], lig_xyz_esm, sym_perms_esm, device
        )

        prot_cent = prot_u_1624.mean(axis=0, keepdims=True)
        K = lig_best.shape[0]
        X_np = np.zeros((K, A_pad, 3), dtype=np.float32)
        X_np[:, prot_gidx, :] = (prot_u_1624 - prot_cent)[None, :, :]
        X_np[:, lig_gidx, :] = lig_best - prot_cent[None, :, :]
        verify_covalent_bonds_and_insertion(
            lig, m_smi, lig_best - prot_cent[None, :, :], X_np, prot_gidx, lig_gidx, prot_u_1624 - prot_cent
        )
        X_t = torch.as_tensor(X_np, device=device, dtype=torch.float32)

        c1_rows = extract_esmfold21_1c_metrics(
            model, feats, trunk, X_t, prot_gidx, lig_gidx, prot_tok_idx, lig_tok_idx, chunk_k=args.chunk_size
        )

        drifts_all: Optional[np.ndarray] = None
        if args.run_sdedit:
            med_lig_t = torch.median(X_t[:, lig_gidx, :], dim=0).values
            d_p_med = torch.cdist(X_t[0, prot_gidx_t, :], med_lig_t).min(dim=-1).values
            cryst_t = torch.as_tensor(f_cryst_1624, device=device, dtype=torch.bool)
            poc_local = torch.where((d_p_med <= 10.0) & cryst_t)[0]
            if len(poc_local) < 50:
                poc_local = torch.argsort(d_p_med)[:150]
            poc_idx_t = prot_gidx_t[poc_local]

            drifts_all = np.zeros((args.sdedit_seeds, K), dtype=np.float64)
            for i0 in range(0, K, 12):
                i1 = min(i0 + 12, K)
                drifts_all[:, i0:i1] = run_esmfold21_sdedit_drift(
                    lig,
                    args.receptor_tag,
                    model,
                    feats,
                    trunk,
                    X_t[i0:i1],
                    lig_gidx_t,
                    poc_idx_t,
                    sym_perms_t,
                    n_seeds=args.sdedit_seeds,
                    sigma0=args.sdedit_sigma0,
                    steps=args.sdedit_steps,
                )

        for k in range(K):
            row: Dict[str, Any] = {
                "target_id": lig,
                "pose_id": pc["pose_ids"][k],
                "backbone": "esmfold21",
                "receptor_tag": args.receptor_tag,
                "neg_gpde": -float(c1_rows[k]["pde_lig_pkt_mean"]),
                "neg_pae10": -float(c1_rows[k]["pae_lig_pkt_mean"]),
                "iptm": float(c1_rows[k]["iptm"]),
                "iptm_BL": float(c1_rows[k]["pair_chains_iptm_BL"]),
                "pde_pkt": float(c1_rows[k]["pde_lig_pkt_mean"]),
                "pde_prot": float(c1_rows[k]["pde_lig_prot_mean"]),
                "pae_pkt": float(c1_rows[k]["pae_lig_pkt_mean"]),
                "plddt_lig": float(c1_rows[k]["plddt_lig_mean"]),
                "ipsae_min": float(c1_rows[k]["ipsae_min"]),
                "disto_pmf_logodds": float(disto_rows[k]["disto_pmf_lo"]),
            }
            if drifts_all is not None:
                row["sdedit_drift_mean"] = float(drifts_all[:, k].mean())
                row["sdedit_drift_std"] = float(drifts_all[:, k].std(ddof=1)) if args.sdedit_seeds > 1 else 0.0
                row["sdedit_drift_med"] = float(np.median(drifts_all[:, k]))
            rows.append(row)

        if idx % 10 == 0 or idx == len(items):
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            print(
                f"[ESMFold2.1 Mode-U] {idx}/{len(items)} {lig} (K={K}) {time.perf_counter() - t0:.1f}s peakVRAM={peak_gb:.2f} GiB",
                flush=True,
            )
        del feats, trunk, X_t
        torch.cuda.empty_cache()

    print(f"[ESMFold2.1 Mode-U DONE] {len(rows)} rows in {time.perf_counter() - t_all:.1f}s", flush=True)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Unified-receptor (Mode-U) cross-backbone structural likelihood scorer."
    )
    ap.add_argument("--backbone", required=True, choices=("opendde", "protenix", "esmfold21"))
    ap.add_argument("--config", type=Path, default=None, help="Repository YAML/JSON config.")
    ap.add_argument("--manifest", type=Path, required=True, help="Target manifest JSON.")
    ap.add_argument("--pose-cache", type=Path, required=True, help="Pickle cache of unified-receptor ligand poses.")
    ap.add_argument("--receptor-npz", type=Path, required=True, help="Unified receptor .npz from build_unified_receptor.py.")
    ap.add_argument("--receptor-tag", type=str, default="u8a15", help="Receptor frame tag (e.g. u8a15 or u5h4i).")
    ap.add_argument("--out-csv", type=Path, required=True, help="Output CSV of per-pose Mode-U scores.")
    ap.add_argument("--arm-key", type=str, default="top4_frag_k4", help="Template arm key inside manifest items.")
    ap.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value.")
    ap.add_argument("--chunk-size", type=int, default=4, help="ConfidenceHead pose microbatch size.")
    ap.add_argument("--n-cycle", type=int, default=None, help="Trunk recycles/loops (defaults: 4 opendde, 10 protenix, 20 esmfold21).")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override backbone checkpoint/snapshot path.")
    ap.add_argument("--templates-dir", type=Path, default=None, help="Sanitized template mmCIF directory.")
    ap.add_argument("--release-dates", type=Path, default=None, help="Template release dates JSON.")
    ap.add_argument("--msa-dir", type=Path, default=None, help="Directory with paired/unpaired Zika NS2B/NS3 MSAs.")
    ap.add_argument("--hs-cache", type=Path, default=None, help="Precomputed ESMC protein hidden states .pt (ESMFold2.1).")
    ap.add_argument("--run-sdedit", action="store_true", help="Also run multi-seed SDEdit stability drift (ESMFold2.1).")
    ap.add_argument("--sdedit-seeds", type=int, default=8, help="CRN seeds for SDEdit stability drift.")
    ap.add_argument("--sdedit-sigma0", type=float, default=1.5, help="Initial noise scale (A) for SDEdit drift.")
    ap.add_argument("--sdedit-steps", type=int, default=10, help="ODE denoising steps for SDEdit drift.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    cfg = load_config(args.config)

    if args.n_cycle is None:
        args.n_cycle = {"opendde": 4, "protenix": 10, "esmfold21": 20}[args.backbone]

    if args.backbone == "opendde":
        df = run_opendde_mode_u(args, cfg)
    elif args.backbone == "protenix":
        df = run_protenix_mode_u(args, cfg)
    elif args.backbone == "esmfold21":
        df = run_esmfold21_mode_u(args, cfg)
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"[mode_u_score] Wrote {len(df)} scored poses -> {args.out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
