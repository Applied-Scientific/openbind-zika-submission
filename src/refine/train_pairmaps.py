#!/usr/bin/env python3
"""Self-supervised training for cross-model PairMap MLPs.

Maps cached single-model Pairformer pair representations (``C = 128`` from
Protenix or Boltz-2) into OpenDDE v2 pair space (``C = 512``) using strictly
label-free MSE regression on z-scored pair tensors (zero 3D crystal coordinates
required).

Default architecture is the 2-block residual MLP (``res2``, ``128 -> 1536 -> 512``,
5.72M parameters) trained with block-balanced sampling (35% protein-protein,
55% protein-ligand, 10% ligand-ligand) to prioritize binding-interface fidelity.
Trained checkpoints are written as ``best_protenix_to_opendde.pt`` and
``best_boltz2_to_opendde.pt`` for direct use by ``src.refine.soupfold_sdedit``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repository root is importable when executed directly
_THIS_FILE = Path(__file__).resolve()
_DEFAULT_REPO_ROOT = _THIS_FILE.parents[2]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402

N_NS2B_DEFAULT = 46
N_PROT_DEFAULT = 214
DEFAULT_BLOCK_PROBS = (0.35, 0.55, 0.10)

ABLATION_CONFIGS: list[tuple[str, str, int, tuple[float, float, float]]] = [
    ("std_uniform", "soupfold", 1024, (0.834, 0.158, 0.008)),
    ("std_pl_balanced", "soupfold", 1024, (0.35, 0.55, 0.10)),
    ("res2_pl_balanced", "res2", 1024, (0.35, 0.55, 0.10)),
    ("res2_w1536_plbal", "res2", 1536, (0.35, 0.55, 0.10)),
]


class PairMap(nn.Module):
    """MLP mapping peer-model pair representations into OpenDDE v2 pair space.

    ``arch="res2"`` with ``c_in=128, hidden=1536, c_out=512`` has 5.72M parameters
    and matches the exact checkpoint layout loaded by ``src.refine.soupfold_sdedit``.
    """

    def __init__(self, c_in: int, c_out: int, hidden: int = 1536, arch: str = "res2") -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.hidden = int(hidden)
        self.arch = arch
        if arch == "soupfold":
            self.net = nn.Sequential(
                nn.Linear(self.c_in, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.c_out),
            )
        elif arch == "res2":
            self.in_proj = nn.Sequential(
                nn.Linear(self.c_in, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
            )
            self.res_block = nn.Sequential(
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.hidden),
                nn.LayerNorm(self.hidden),
            )
            self.out_act = nn.SiLU()
            self.out_proj = nn.Linear(self.hidden, self.c_out)
        else:
            raise ValueError(f"Unknown PairMap arch: {arch!r} (expected 'res2' or 'soupfold')")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "soupfold":
            return self.net(x)
        h = self.in_proj(x)
        h = self.out_act(h + self.res_block(h))
        return self.out_proj(h)


def compute_channel_stats(tensors: list[torch.Tensor]) -> dict[str, Any]:
    """Compute exact float64 channel mean and std over all (i, j) pairs."""
    c = int(tensors[0].shape[-1])
    s1 = torch.zeros(c, dtype=torch.float64)
    s2 = torch.zeros(c, dtype=torch.float64)
    n_total = 0
    for z in tensors:
        zf = z.reshape(-1, c).to(torch.float64)
        s1 += zf.sum(dim=0)
        s2 += (zf * zf).sum(dim=0)
        n_total += int(zf.shape[0])
    mean = s1 / max(1, n_total)
    var = (s2 / max(1, n_total) - mean * mean).clamp(min=1e-8)
    std = torch.sqrt(var)
    return {"mean": mean.float(), "std": std.float(), "n_pairs": int(n_total)}


def split_blocks(
    z: torch.Tensor,
    n_prot: int = N_PROT_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a square pair tensor ``[N, N, C]`` into flattened ``(PP, PL+LP, LL)`` blocks."""
    c = int(z.shape[-1])
    pp = z[:n_prot, :n_prot].reshape(-1, c)
    pl = torch.cat(
        [z[:n_prot, n_prot:].reshape(-1, c), z[n_prot:, :n_prot].reshape(-1, c)],
        dim=0,
    )
    ll = z[n_prot:, n_prot:].reshape(-1, c)
    return pp, pl, ll


@torch.no_grad()
def evaluate_pairmap(
    model: PairMap,
    val_items: list[dict[str, Any]],
    peer_stat: dict[str, Any],
    anchor_stat: dict[str, Any],
    device: torch.device,
    n_prot: int = N_PROT_DEFAULT,
    n_ns2b: int = N_NS2B_DEFAULT,
) -> dict[str, Any]:
    """Evaluate PairMap cosine similarity, MSE, R^2, and norm ratio across pair blocks."""
    model.eval()
    p_mu = peer_stat["mean"].to(device)
    p_sd = peer_stat["std"].to(device)
    a_mu = anchor_stat["mean"].to(device)
    a_sd = anchor_stat["std"].to(device)
    c_out = int(a_mu.shape[0])

    agg: dict[str, dict[str, float]] = {
        k: {
            "sse": 0.0,
            "sst": 0.0,
            "cos_sum": 0.0,
            "n": 0.0,
            "pred_norm_sum": 0.0,
            "true_norm_sum": 0.0,
        }
        for k in ("all", "pp", "pl", "ns2b_l", "ns3_l", "ll")
    }
    per_tgt_pl_cos_drug: list[float] = []
    per_tgt_pl_cos_frag: list[float] = []
    per_tgt_pl_cos_all: list[float] = []

    for it in val_items:
        zp = it["z_peer"].to(device=device, dtype=torch.float32)
        za = it["z_anchor"].to(device=device, dtype=torch.float32)
        n_tok = int(zp.shape[0])
        xp = (zp - p_mu) / p_sd
        ya = (za - a_mu) / a_sd

        yp = model(xp.reshape(-1, xp.shape[-1])).reshape(n_tok, n_tok, c_out)

        blocks = {
            "all": (yp.reshape(-1, c_out), ya.reshape(-1, c_out)),
            "pp": (yp[:n_prot, :n_prot].reshape(-1, c_out), ya[:n_prot, :n_prot].reshape(-1, c_out)),
            "pl": (
                torch.cat(
                    [yp[:n_prot, n_prot:].reshape(-1, c_out), yp[n_prot:, :n_prot].reshape(-1, c_out)],
                    dim=0,
                ),
                torch.cat(
                    [ya[:n_prot, n_prot:].reshape(-1, c_out), ya[n_prot:, :n_prot].reshape(-1, c_out)],
                    dim=0,
                ),
            ),
            "ns2b_l": (
                torch.cat(
                    [yp[:n_ns2b, n_prot:].reshape(-1, c_out), yp[n_prot:, :n_ns2b].reshape(-1, c_out)],
                    dim=0,
                ),
                torch.cat(
                    [ya[:n_ns2b, n_prot:].reshape(-1, c_out), ya[n_prot:, :n_ns2b].reshape(-1, c_out)],
                    dim=0,
                ),
            ),
            "ns3_l": (
                torch.cat(
                    [yp[n_ns2b:n_prot, n_prot:].reshape(-1, c_out), yp[n_prot:, n_ns2b:n_prot].reshape(-1, c_out)],
                    dim=0,
                ),
                torch.cat(
                    [ya[n_ns2b:n_prot, n_prot:].reshape(-1, c_out), ya[n_prot:, n_ns2b:n_prot].reshape(-1, c_out)],
                    dim=0,
                ),
            ),
            "ll": (yp[n_prot:, n_prot:].reshape(-1, c_out), ya[n_prot:, n_prot:].reshape(-1, c_out)),
        }
        for bk, (pr, tr) in blocks.items():
            if pr.shape[0] == 0:
                continue
            sse = float(((pr - tr) ** 2).sum().item())
            tr_c = tr - tr.mean(dim=0, keepdim=True)
            sst = float((tr_c ** 2).sum().item())
            cos = F.cosine_similarity(pr, tr, dim=-1)
            agg[bk]["sse"] += sse
            agg[bk]["sst"] += sst
            agg[bk]["cos_sum"] += float(cos.sum().item())
            agg[bk]["n"] += float(pr.shape[0])
            agg[bk]["pred_norm_sum"] += float(pr.norm(dim=-1).sum().item())
            agg[bk]["true_norm_sum"] += float(tr.norm(dim=-1).sum().item())
            if bk == "pl":
                c_mean = float(cos.mean().item())
                per_tgt_pl_cos_all.append(c_mean)
                if it.get("is_fragment") is True:
                    per_tgt_pl_cos_frag.append(c_mean)
                elif it.get("is_fragment") is False:
                    per_tgt_pl_cos_drug.append(c_mean)

    out: dict[str, Any] = {}
    for bk, d in agg.items():
        n = max(1.0, d["n"])
        mse = d["sse"] / (n * float(c_out))
        rel_mse = d["sse"] / max(1e-8, d["sst"])
        out[bk] = {
            "cosine": round(d["cos_sum"] / n, 4),
            "mse": round(mse, 5),
            "rel_mse": round(rel_mse, 5),
            "r2": round(1.0 - rel_mse, 4),
            "norm_ratio": round(d["pred_norm_sum"] / max(1e-8, d["true_norm_sum"]), 4),
        }
    pl_summary: dict[str, Any] = {}
    if per_tgt_pl_cos_all:
        pl_summary["mean"] = round(float(np.mean(per_tgt_pl_cos_all)), 4)
        pl_summary["median"] = round(float(np.median(per_tgt_pl_cos_all)), 4)
        pl_summary["min"] = round(float(np.min(per_tgt_pl_cos_all)), 4)
    if per_tgt_pl_cos_drug:
        pl_summary["drug_mean"] = round(float(np.mean(per_tgt_pl_cos_drug)), 4)
    if per_tgt_pl_cos_frag:
        pl_summary["frag_mean"] = round(float(np.mean(per_tgt_pl_cos_frag)), 4)
    out["pl_per_target"] = pl_summary
    return out


def train_one_config(
    peer_name: str,
    cfg_name: str,
    arch: str,
    hidden: int,
    block_probs: tuple[float, float, float] | None,
    train_blocks: dict[str, tuple[torch.Tensor, torch.Tensor]],
    val_items: list[dict[str, Any]],
    peer_stat: dict[str, Any],
    anchor_stat: dict[str, Any],
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    device: torch.device,
    n_prot: int = N_PROT_DEFAULT,
    n_ns2b: int = N_NS2B_DEFAULT,
) -> tuple[PairMap, dict[str, Any]]:
    """Train one PairMap configuration with block-balanced MSE and cosine LR schedule."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    c_in = int(peer_stat["mean"].shape[0])
    c_out = int(anchor_stat["mean"].shape[0])
    model = PairMap(c_in=c_in, c_out=c_out, hidden=hidden, arch=arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    p_mu = peer_stat["mean"].to(device)
    p_sd = peer_stat["std"].to(device)
    a_mu = anchor_stat["mean"].to(device)
    a_sd = anchor_stat["std"].to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    xp_pp, ya_pp = train_blocks["pp"]
    xp_pl, ya_pl = train_blocks["pl"]
    xp_ll, ya_ll = train_blocks["ll"]
    n_pp, n_pl, n_ll = int(xp_pp.shape[0]), int(xp_pl.shape[0]), int(xp_ll.shape[0])
    n_tot = max(1, n_pp + n_pl + n_ll)

    if block_probs is None:
        b_pp = int(round(batch_size * n_pp / n_tot))
        b_pl = int(round(batch_size * n_pl / n_tot))
        b_ll = max(0, batch_size - b_pp - b_pl)
    else:
        b_pp = int(round(batch_size * block_probs[0]))
        b_pl = int(round(batch_size * block_probs[1]))
        b_ll = max(0, batch_size - b_pp - b_pl)

    t0 = time.perf_counter()
    model.train()
    ema_loss = 0.0
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed)

    for step in range(1, steps + 1):
        xs = []
        ys = []
        if b_pp > 0 and n_pp > 0:
            i_pp = torch.randint(0, n_pp, (b_pp,), device=device, generator=g_gen)
            xs.append(xp_pp[i_pp])
            ys.append(ya_pp[i_pp])
        if b_pl > 0 and n_pl > 0:
            i_pl = torch.randint(0, n_pl, (b_pl,), device=device, generator=g_gen)
            xs.append(xp_pl[i_pl])
            ys.append(ya_pl[i_pl])
        if b_ll > 0 and n_ll > 0:
            i_ll = torch.randint(0, n_ll, (b_ll,), device=device, generator=g_gen)
            xs.append(xp_ll[i_ll])
            ys.append(ya_ll[i_ll])

        bx = torch.cat(xs, dim=0).float()
        by = torch.cat(ys, dim=0).float()

        bx = (bx - p_mu) / p_sd
        by = (by - a_mu) / a_sd

        pred = model(bx)
        loss = F.mse_loss(pred, by)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()
        lv = float(loss.item())
        ema_loss = lv if step == 1 else (0.98 * ema_loss + 0.02 * lv)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t0
    val_metrics = evaluate_pairmap(
        model, val_items, peer_stat, anchor_stat, device, n_prot=n_prot, n_ns2b=n_ns2b
    )
    pl_pt = val_metrics.get("pl_per_target", {})
    extra = ""
    if "drug_mean" in pl_pt and "frag_mean" in pl_pt:
        extra = f" | PL(drug/frag)={pl_pt['drug_mean']:.4f}/{pl_pt['frag_mean']:.4f}"
    print(
        f"  [{peer_name} | {cfg_name:18s}] params={n_params / 1e6:.2f}M {train_s:.1f}s "
        f"loss={ema_loss:.4f} | VAL cos(ALL/PP/PL/LL)="
        f"{val_metrics['all']['cosine']:.4f}/{val_metrics['pp']['cosine']:.4f}/"
        f"{val_metrics['pl']['cosine']:.4f}/{val_metrics['ll']['cosine']:.4f} | "
        f"R2(PP/PL)={val_metrics['pp']['r2']:.4f}/{val_metrics['pl']['r2']:.4f}{extra}",
        flush=True,
    )
    return model, {
        "cfg_name": cfg_name,
        "arch": arch,
        "hidden": hidden,
        "block_probs": list(block_probs) if block_probs is not None else None,
        "n_params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "train_s": round(train_s, 2),
        "final_ema_loss": round(ema_loss, 5),
        "val": val_metrics,
    }


def _normalize_entry(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        return {"label": raw, "is_fragment": None}
    if isinstance(raw, dict):
        label = raw.get("label") or raw.get("target_id") or raw.get("name")
        if not label:
            raise ValueError(f"Manifest entry missing label/target_id/name: {raw}")
        return {"label": str(label), "is_fragment": raw.get("is_fragment")}
    raise ValueError(f"Unsupported manifest entry type: {type(raw).__name__}")


def _resolve_peer_cache_dir(base_dir: Path, peer: str) -> Path:
    """Resolve either a direct per-model cache dir or a parent dir with model subfolders."""
    sub = base_dir / peer
    if sub.is_dir():
        return sub
    return base_dir


def _load_split_entries(
    split_manifest: Path | None,
    opendde_dir: Path,
    peer_dirs: dict[str, Path],
    val_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train/val split from JSON manifest or build a deterministic split over common caches."""
    if split_manifest is not None:
        man = json.loads(split_manifest.read_text(encoding="utf-8"))
        train_ents = [_normalize_entry(e) for e in man["train"]]
        val_ents = [_normalize_entry(e) for e in man["val"]]
        train_set = {e["label"] for e in train_ents}
        val_set = {e["label"] for e in val_ents}
        assert len(train_set & val_set) == 0, "Overlap detected between train and val splits"
        for holdout_key in ("holdout", "test", "postcut"):
            if holdout_key in man:
                holdout_set = {_normalize_entry(e)["label"] for e in man[holdout_key]}
                overlap = (train_set | val_set) & holdout_set
                assert len(overlap) == 0, f"Leakage detected against {holdout_key}: {sorted(overlap)[:5]}"
        return train_ents, val_ents

    common = {p.stem for p in opendde_dir.glob("*.pt")}
    for pdir in peer_dirs.values():
        common &= {p.stem for p in pdir.glob("*.pt")}
    labels = sorted(common)
    if len(labels) < 2:
        raise RuntimeError(
            f"Found only {len(labels)} common cached .pt files across {opendde_dir} and {list(peer_dirs.values())}"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(labels))
    n_val = max(1, int(round(len(labels) * val_fraction)))
    val_idx = set(int(i) for i in perm[:n_val])
    train_ents = [{"label": labels[i], "is_fragment": None} for i in range(len(labels)) if i not in val_idx]
    val_ents = [{"label": labels[i], "is_fragment": None} for i in range(len(labels)) if i in val_idx]
    return train_ents, val_ents


def _load_pair_tensor(pt_path: Path) -> torch.Tensor:
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "z" in payload:
        return payload["z"]
    if isinstance(payload, torch.Tensor):
        return payload
    raise ValueError(f"Expected tensor or dict with 'z' key in {pt_path}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Train label-free PairMap MLPs mapping Protenix / Boltz-2 pair tensors to OpenDDE v2 pair space.",
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML path configuration.")
    ap.add_argument(
        "--source-model",
        type=str,
        choices=["protenix", "boltz2", "both"],
        default="both",
        help="Source model(s) to train PairMap adapters for (default: both).",
    )
    ap.add_argument(
        "--opendde-cache-dir",
        type=Path,
        default=None,
        help="Directory containing cached OpenDDE v2 pair tensors (<label>.pt).",
    )
    ap.add_argument(
        "--source-cache-dir",
        type=Path,
        default=None,
        help="Directory containing source pair caches (either <label>.pt directly or protenix/ & boltz2/ subdirs).",
    )
    ap.add_argument(
        "--protenix-cache-dir",
        type=Path,
        default=None,
        help="Optional explicit directory for cached Protenix pair tensors (<label>.pt).",
    )
    ap.add_argument(
        "--boltz2-cache-dir",
        type=Path,
        default=None,
        help="Optional explicit directory for cached Boltz-2 pair tensors (<label>.pt).",
    )
    ap.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest with 'train' and 'val' entry lists (auto-splits if omitted).",
    )
    ap.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Validation fraction when --split-manifest is omitted (default: 0.15).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for trained checkpoints and training summary JSON.",
    )
    ap.add_argument(
        "--arch",
        type=str,
        choices=["res2", "soupfold"],
        default="res2",
        help="PairMap architecture (default: res2, 2-block residual MLP).",
    )
    ap.add_argument(
        "--hidden",
        type=int,
        default=1536,
        help="Hidden width of PairMap MLP (default: 1536; 5.72M params for 128->1536->512 res2).",
    )
    ap.add_argument(
        "--block-probs",
        type=float,
        nargs=3,
        metavar=("P_PP", "P_PL", "P_LL"),
        default=list(DEFAULT_BLOCK_PROBS),
        help="Block-balanced sampling probabilities for (PP, PL, LL) pairs (default: 0.35 0.55 0.10).",
    )
    ap.add_argument(
        "--run-ablation",
        action="store_true",
        help="Also compare standard and residual PairMap variants and select the best on validation.",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=6000,
        help="Number of optimizer steps per PairMap configuration (default: 6000).",
    )
    ap.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count (when set, overrides --steps as epochs * ceil(n_train_pairs / batch_size)).",
    )
    ap.add_argument("--batch-size", type=int, default=16384, help="Pair batch size (default: 16384).")
    ap.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate (default: 1e-3).")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4).")
    ap.add_argument("--grad-clip", type=float, default=2.0, help="Gradient norm clipping threshold (default: 2.0).")
    ap.add_argument(
        "--max-pp-pairs",
        type=int,
        default=1_200_000,
        help="Maximum protein-protein pairs cached on device (keeps 100%% of PL & LL pairs; default: 1200000).",
    )
    ap.add_argument("--n-prot", type=int, default=N_PROT_DEFAULT, help="Number of protein tokens (default: 214).")
    ap.add_argument("--n-ns2b", type=int, default=N_NS2B_DEFAULT, help="Number of NS2B tokens for diagnostics (default: 46).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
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

    opendde_dir = args.opendde_cache_dir or (work_dir / "pair_cache" / "opendde_v2")
    out_dir = args.out_dir or (work_dir / "pairmaps")
    out_dir.mkdir(parents=True, exist_ok=True)

    peers = ["protenix", "boltz2"] if args.source_model == "both" else [args.source_model]
    peer_dirs: dict[str, Path] = {}
    for peer in peers:
        explicit = args.protenix_cache_dir if peer == "protenix" else args.boltz2_cache_dir
        if explicit is not None:
            peer_dirs[peer] = explicit
        elif args.source_cache_dir is not None:
            peer_dirs[peer] = _resolve_peer_cache_dir(args.source_cache_dir, peer)
        else:
            peer_dirs[peer] = work_dir / "pair_cache" / peer

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cache_dtype = torch.float16 if device.type == "cuda" else torch.float32

    train_ents, val_ents = _load_split_entries(
        split_manifest=args.split_manifest,
        opendde_dir=opendde_dir,
        peer_dirs=peer_dirs,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(
        f"[PairMap Train] device={device} peers={peers} train={len(train_ents)} val={len(val_ents)}",
        flush=True,
    )

    t0 = time.perf_counter()
    od_train = [_load_pair_tensor(opendde_dir / f"{e['label']}.pt") for e in train_ents]
    od_val = [_load_pair_tensor(opendde_dir / f"{e['label']}.pt") for e in val_ents]
    od_stat = compute_channel_stats(od_train)
    print(
        f"[PairMap Train] Loaded OpenDDE v2 anchor ({od_stat['n_pairs']:,} train pairs) "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    od_pp_full = torch.cat([split_blocks(z, n_prot=args.n_prot)[0] for z in od_train], dim=0)
    od_pl_full = torch.cat([split_blocks(z, n_prot=args.n_prot)[1] for z in od_train], dim=0)
    od_ll_full = torch.cat([split_blocks(z, n_prot=args.n_prot)[2] for z in od_train], dim=0)
    n_pp_total = int(od_pp_full.shape[0])
    rng_sub = np.random.default_rng(args.seed)
    n_pp_keep = min(args.max_pp_pairs, n_pp_total)
    pp_sub_idx = torch.from_numpy(rng_sub.choice(n_pp_total, size=n_pp_keep, replace=False))
    od_pp = od_pp_full[pp_sub_idx].to(device=device, dtype=cache_dtype)
    od_pl = od_pl_full.to(device=device, dtype=cache_dtype)
    od_ll = od_ll_full.to(device=device, dtype=cache_dtype)
    del od_pp_full, od_pl_full, od_ll_full
    print(
        f"  Anchor train pairs on {device} ({cache_dtype}): "
        f"PP={od_pp.shape[0]:,} (from {n_pp_total:,}), PL={od_pl.shape[0]:,}, LL={od_ll.shape[0]:,}",
        flush=True,
    )

    bprobs = tuple(float(x) for x in args.block_probs)
    prob_sum = sum(bprobs)
    if prob_sum <= 0.0:
        raise ValueError(f"Invalid --block-probs: {bprobs}")
    bprobs = (bprobs[0] / prob_sum, bprobs[1] / prob_sum, bprobs[2] / prob_sum)

    if args.run_ablation:
        configs = list(ABLATION_CONFIGS)
    else:
        cfg_tag = f"{args.arch}_w{args.hidden}_plbal"
        configs = [(cfg_tag, args.arch, args.hidden, bprobs)]

    n_cached_pairs = int(od_pp.shape[0] + od_pl.shape[0] + od_ll.shape[0])
    if args.epochs is not None:
        steps_per_epoch = max(1, math.ceil(n_cached_pairs / max(1, args.batch_size)))
        total_steps = args.epochs * steps_per_epoch
    else:
        total_steps = args.steps

    summary: dict[str, Any] = {
        "n_train": len(train_ents),
        "n_val": len(val_ents),
        "n_train_pairs": od_stat["n_pairs"],
        "n_train_pp": int(od_pp.shape[0]),
        "n_train_pl": int(od_pl.shape[0]),
        "n_train_ll": int(od_ll.shape[0]),
        "steps": total_steps,
        "peers": {},
    }

    if device.type == "cuda":
        torch.cuda.init()
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    for peer in peers:
        pdir = peer_dirs[peer]
        print(f"\n=== Training PairMap: {peer} -> opendde_v2 ===", flush=True)
        p_train = [_load_pair_tensor(pdir / f"{e['label']}.pt") for e in train_ents]
        p_val = [_load_pair_tensor(pdir / f"{e['label']}.pt") for e in val_ents]
        p_stat = compute_channel_stats(p_train)

        p_pp = torch.cat([split_blocks(z, n_prot=args.n_prot)[0] for z in p_train], dim=0)[pp_sub_idx].to(
            device=device, dtype=cache_dtype
        )
        p_pl = torch.cat([split_blocks(z, n_prot=args.n_prot)[1] for z in p_train], dim=0).to(
            device=device, dtype=cache_dtype
        )
        p_ll = torch.cat([split_blocks(z, n_prot=args.n_prot)[2] for z in p_train], dim=0).to(
            device=device, dtype=cache_dtype
        )
        train_blocks = {"pp": (p_pp, od_pp), "pl": (p_pl, od_pl), "ll": (p_ll, od_ll)}
        val_items = [
            {
                "label": e["label"],
                "is_fragment": e.get("is_fragment"),
                "z_peer": zp,
                "z_anchor": za,
            }
            for e, zp, za in zip(val_ents, p_val, od_val)
        ]

        peer_runs = []
        best_model: PairMap | None = None
        best_rec: dict[str, Any] | None = None
        best_score = -1e9

        for cfg_name, arch, hidden, cfg_bprobs in configs:
            model, rec = train_one_config(
                peer_name=peer,
                cfg_name=cfg_name,
                arch=arch,
                hidden=hidden,
                block_probs=cfg_bprobs,
                train_blocks=train_blocks,
                val_items=val_items,
                peer_stat=p_stat,
                anchor_stat=od_stat,
                steps=total_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                seed=args.seed,
                device=device,
                n_prot=args.n_prot,
                n_ns2b=args.n_ns2b,
            )
            peer_runs.append(rec)
            score = 0.70 * rec["val"]["pl"]["cosine"] + 0.30 * rec["val"]["pp"]["cosine"]
            if score > best_score:
                best_score = score
                best_model = model
                best_rec = rec
            else:
                del model

        assert best_model is not None and best_rec is not None
        ckpt = {
            "peer": peer,
            "anchor": "opendde_v2",
            "arch": best_rec["arch"],
            "c_in": int(p_stat["mean"].shape[0]),
            "c_out": int(od_stat["mean"].shape[0]),
            "hidden": int(best_rec["hidden"]),
            "cfg_name": best_rec["cfg_name"],
            "state_dict": {k: v.cpu() for k, v in best_model.state_dict().items()},
            "peer_stat": {"mean": p_stat["mean"].cpu(), "std": p_stat["std"].cpu()},
            "anchor_stat": {"mean": od_stat["mean"].cpu(), "std": od_stat["std"].cpu()},
            "val_metrics": best_rec["val"],
        }
        ckpt_path = out_dir / f"best_{peer}_to_opendde.pt"
        torch.save(ckpt, ckpt_path)
        print(
            f"  --> SELECTED [{peer}]: {best_rec['cfg_name']} | "
            f"VAL PL cos={best_rec['val']['pl']['cosine']:.4f} R2={best_rec['val']['pl']['r2']:.4f} | "
            f"PP cos={best_rec['val']['pp']['cosine']:.4f} R2={best_rec['val']['pp']['r2']:.4f} -> {ckpt_path}",
            flush=True,
        )
        summary["peers"][peer] = {
            "selected": best_rec["cfg_name"],
            "ckpt_path": str(ckpt_path),
            "runs": peer_runs,
        }
        del p_train, p_val, p_pp, p_pl, p_ll, train_blocks, val_items, best_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        summary["peak_vram_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    sum_path = out_dir / "pairmap_training_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vram_str = f"peak_VRAM={summary['peak_vram_gib']:.2f} GiB | " if "peak_vram_gib" in summary else ""
    print(f"\n[PairMap Train] COMPLETE | {vram_str}{sum_path}", flush=True)


if __name__ == "__main__":
    main()
