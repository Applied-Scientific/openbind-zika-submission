#!/usr/bin/env python3
"""Pair-Blended OpenDDE v2 Diffusion & Low-Noise Coupled SDEdit Refinement.

Implements 3-way Pairformer representation blending (default: 40% OpenDDE v2 /
30% Protenix / 30% Boltz-2 mapped into OpenDDE v2 pair space via learned
PairMap MLPs in fp32) followed by fp32 diffusion sampling with ``Proj2610``
geometry projection (``src.common.proj2610.ProtenixProjector2610``):

  * ``--mode sdedit``: Coupled low-noise SDEdit initialized on a sanitized
    anchor complex (``sigma = 1.0 A`` or ``1.5 A``, ``K = 10`` trajectories
    along the trailing steps of the 200-step EDM schedule).
  * ``--mode denovo``: Full de novo diffusion sampling from the complete
    200-step EDM noise schedule using the same 3-way blended pair tensor.

Post-sampling aggregation computes **Cluster-L1avg** (Gaussian KDE mode at
``sigma_kde = 0.75 A``, symmetry-aligned averaging of cluster members within
``r = 1.50 A``, projected back onto the ideal ligand geometry manifold via
``ProtenixProjector2610``) alongside single-trajectory KDE mode, classic
medoid, and ``r = 2.50 A`` reference averages.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import zipfile

warnings.filterwarnings("ignore")

import gemmi
import numpy as np
import torch
import torch.nn as nn
from Bio.Align import PairwiseAligner
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D

RDLogger.DisableLog("rdApp.*")

# Ensure repository root is importable when executed directly
_THIS_FILE = Path(__file__).resolve()
_DEFAULT_REPO_ROOT = _THIS_FILE.parents[2]
if str(_DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_REPO_ROOT))

from src.common.config import REPO_ROOT, load_config, resolve_path  # noqa: E402
from src.common.proj2610 import Proj2610Config, ProtenixProjector2610  # noqa: E402
from src.common.templates import (  # noqa: E402
    MAX_TEMPLATE_DATE,
    ZIKA_NS2B_NONPAIR_A3M,
    ZIKA_NS2B_PAIR_A3M,
    ZIKA_NS2B_SEQ,
    ZIKA_NS3_NONPAIR_A3M,
    ZIKA_NS3_PAIR_A3M,
    ZIKA_NS3_SEQ,
    build_holotpl_featurizer,
    install_single_chain_template_patches,
)
from src.verify.verify_and_package import (  # noqa: E402
    DETACHED_CUTOFF_A,
    extract_ligand_mol,
    find_detached_atoms_in_residue,
    impute_carbonyl_o_from_backbone,
    impute_second_carboxylate_oxygen,
    sanitize_gemmi_protein_inplace,
    sha256_file,
)

_PT = Chem.GetPeriodicTable()

DEFAULT_ALPHA_OPENDDE = 0.40
DEFAULT_ALPHA_PROTENIX = 0.30
DEFAULT_ALPHA_BOLTZ2 = 0.30
DEFAULT_SIGMA_SDEDIT = 1.0
DEFAULT_KDE_SIGMA = 0.75
DEFAULT_CLUSTER_RADIUS = 1.50


# ---------------------------------------------------------------------------
# Learned Pair Representation Projection (PairMap)
# ---------------------------------------------------------------------------
class PairMap(nn.Module):
    """MLP mapping peer-model pair representations (C=128) into OpenDDE v2 space (C=512)."""

    def __init__(self, c_in: int, c_out: int, hidden: int = 1024, arch: str = "soupfold") -> None:
        super().__init__()
        self.arch = arch
        if arch == "soupfold":
            self.net = nn.Sequential(
                nn.Linear(c_in, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, c_out),
            )
        elif arch == "res2":
            self.in_proj = nn.Sequential(nn.Linear(c_in, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.res_block = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            self.out_act = nn.SiLU()
            self.out_proj = nn.Linear(hidden, c_out)
        else:
            raise ValueError(f"Unknown PairMap arch: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.arch == "soupfold":
            return self.net(x)
        h = self.in_proj(x)
        h = self.out_act(h + self.res_block(h))
        return self.out_proj(h)


def load_pairmap_ckpt(
    path: Path,
    device: torch.device,
) -> Tuple[PairMap, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Load a trained PairMap checkpoint along with peer and anchor normalization statistics."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = PairMap(ck["c_in"], ck["c_out"], ck["hidden"], arch=ck.get("arch", "soupfold"))
    net.load_state_dict(ck["state_dict"])
    net.to(device).eval()
    peer_stat = {"mean": ck["peer_stat"]["mean"].to(device), "std": ck["peer_stat"]["std"].to(device)}
    anchor_stat = {"mean": ck["anchor_stat"]["mean"].to(device), "std": ck["anchor_stat"]["std"].to(device)}
    return net, peer_stat, anchor_stat


# ---------------------------------------------------------------------------
# OpenDDE v2 Loader & Single-Chain K=4 Template Setup
# ---------------------------------------------------------------------------
def load_opendde_v2_model(
    ckpt_path: Path,
    device: torch.device | str = "cpu",
    *,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    enable_efficient_fusion: bool = True,
    enable_diffusion_shared_vars_cache: bool = True,
    n_cycle: int = 4,
    n_step: int = 200,
    dtype: Optional[str] = None,
    use_msa: bool = True,
    use_template: bool = True,
    move_to_device: bool = False,
) -> Tuple[Any, Any]:
    """Instantiate OpenDDE v2 with ``skip_weight_init()`` and strict-load checkpoint weights."""
    from opendde.config.inference import apply_runtime_compatibility, build_inference_config
    from opendde.model.opendde import OpenDDE
    from opendde.model.triangular.layers import skip_weight_init
    from opendde.utils.checkpoint import load_checkpoint_file
    from runner.inference import inference_model_state

    dev = torch.device(device)
    configs = build_inference_config(model_name="opendde_v2", fill_required_with_null=True)
    configs.model.N_cycle = int(n_cycle)
    configs.sample_diffusion.N_step = int(n_step)
    configs.use_msa = bool(use_msa)
    configs.use_template = bool(use_template)
    configs.use_rna_msa = False
    configs.data.template.fetch_remote = False
    configs.triangle_multiplicative = str(triangle_multiplicative)
    configs.triangle_attention = str(triangle_attention)
    configs.enable_efficient_fusion = bool(enable_efficient_fusion)
    configs.enable_diffusion_shared_vars_cache = bool(enable_diffusion_shared_vars_cache)
    configs.enable_tf32 = dev.type == "cuda"
    configs.dtype = dtype if dtype is not None else ("bf16" if dev.type == "cuda" else "fp32")
    configs = apply_runtime_compatibility(configs, dev)

    with skip_weight_init():
        model = OpenDDE(configs)

    state_dict = inference_model_state(
        load_checkpoint_file(str(ckpt_path)),
        keep=["constraint_embedder"],
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Strict load mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.eval()
    if move_to_device and dev.type != "cpu":
        model.to(dev)
    return model, configs


def configure_k4_templates(
    configs: Any,
    templates_dir: Path,
    release_dates_path: Path,
    tpl_cache_dir: Path,
    kalign_bin: Optional[Path] = None,
    enable_tfg: bool = False,
) -> None:
    """Configure OpenDDE for local single-chain K=4 protein templates (``fetch_remote=False``)."""
    os.makedirs(str(tpl_cache_dir), exist_ok=True)
    configs.use_template = True
    configs.data.template.enable_prot_template = True
    configs.data.template.fetch_remote = False
    configs.data.template.prot_template_mmcif_dir = str(templates_dir)
    configs.data.template.prot_template_cache_dir = str(tpl_cache_dir)
    configs.data.template.release_dates_path = str(release_dates_path)
    if kalign_bin is not None:
        configs.data.template.kalign_binary_path = str(kalign_bin)

    guidance = configs.sample_diffusion.guidance
    if isinstance(guidance, dict):
        guidance["enable"] = bool(enable_tfg)
        if enable_tfg and isinstance(guidance.get("rigid"), dict):
            guidance["rigid"]["contact"] = "off"
    else:
        guidance.enable = bool(enable_tfg)
        if enable_tfg:
            guidance.rigid.contact = "off"


def enable_same_seq_k4_templates(featurizer: Any) -> None:
    """Allow K=4 distinct crystal templates with identical sequence by deduplicating on ``hit.name``."""
    from datetime import datetime
    from opendde.data.template.template_parser import TemplateSearchResult

    otf = featurizer.online_template_featurizer

    def _get_templates_by_hit_name(self, sequence_uid, query_sequence, hits, max_template_date=None):
        cutoff = self._max_template_date
        if max_template_date:
            cutoff = (
                datetime.strptime(max_template_date, "%Y-%m-%d")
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

        deduped, seen_names = [], set()
        for hit in valid_hits:
            if hit.name not in seen_names:
                deduped.append(hit)
                seen_names.add(hit.name)

        max_to_collect = self._max_hits if self._max_hits is not None else 4
        features, final_hits = [], []
        last_track = {}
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
        return TemplateSearchResult(features, final_hits, errors, warnings_l), last_track

    otf.get_templates = types.MethodType(_get_templates_by_hit_name, otf)


def audit_k4_single_chain_strict(label: str, feat_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Verify K=4 single-chain template invariants: populated A/B masks and zero inter-chain pairs."""
    from opendde.model.modules import pairformer as opendde_pairformer

    asym = feat_dict["asym_id"]
    m_a, m_b, m_l = (asym == 0), (asym == 1), (asym == 2)
    n_slots = int(feat_dict["template_aatype"].shape[0])
    if n_slots != 4:
        raise AssertionError(f"{label}: expected 4 template slots, got {n_slots}")

    pb_a_slots, pb_b_slots = [], []
    for tid in range(n_slots):
        pb = feat_dict["template_pseudo_beta_mask"][tid]
        pba = int(pb.diagonal()[m_a].sum().item())
        pbb = int(pb.diagonal()[m_b].sum().item())
        pbl = int(pb.diagonal()[m_l].sum().item())
        if not (pba >= 25 and pbb >= 100 and pbl == 0):
            raise AssertionError(f"{label}: unexpected template mask counts A={pba}, B={pbb}, L={pbl}")
        pb_a_slots.append(pba)
        pb_b_slots.append(pbb)
        gm = opendde_pairformer._get_template_geometry_mask(feat_dict, tid, torch.float32)
        if int(gm[m_a][:, m_b].sum().item()) != 0:
            raise AssertionError(f"{label}: non-zero inter-chain A-B template geometry mask")
        if int(gm[m_a][:, m_l].sum().item()) != 0 or int(gm[m_b][:, m_l].sum().item()) != 0:
            raise AssertionError(f"{label}: non-zero protein-ligand template geometry mask")

    return {
        "n_template_slots": n_slots,
        "inter_AB": 0,
        "inter_AL": 0,
        "inter_BL": 0,
        "pb_a_slots": pb_a_slots,
        "pb_b_slots": pb_b_slots,
    }


def ordered_unique_chains(atom_array: Any) -> Tuple[str, ...]:
    seen: List[str] = []
    for ch in atom_array.chain_id:
        s = str(ch)
        if s not in seen:
            seen.append(s)
    return tuple(seen)


def build_opendde_job(
    ent: Dict[str, Any],
    tpl_mode: str,
    msa_paths: Dict[str, str],
) -> Dict[str, Any]:
    """Construct an OpenDDE inference job dict for Zika NS2B (A) + NS3 (B) + ligand (L)."""
    prot_a: Dict[str, Any] = {
        "id": ["A"],
        "sequence": ZIKA_NS2B_SEQ,
        "count": 1,
        "pairedMsaPath": ent.get("ns2b_pair_a3m") or msa_paths["ns2b_pair"],
        "unpairedMsaPath": ent.get("ns2b_nonpair_a3m") or msa_paths["ns2b_nonpair"],
    }
    prot_b: Dict[str, Any] = {
        "id": ["B"],
        "sequence": ZIKA_NS3_SEQ,
        "count": 1,
        "pairedMsaPath": ent.get("ns3_pair_a3m") or msa_paths["ns3_pair"],
        "unpairedMsaPath": ent.get("ns3_nonpair_a3m") or msa_paths["ns3_nonpair"],
    }
    if tpl_mode == "k4":
        prot_a["templatesPath"] = ent["k4_ns2b_a3m"]
        prot_b["templatesPath"] = ent["k4_ns3_a3m"]

    return {
        "name": ent["target_id"],
        "covalent_bonds": [],
        "sequences": [
            {"proteinChain": prot_a},
            {"proteinChain": prot_b},
            {
                "ligand": {
                    "id": ["L"],
                    "ligand": f"FILE_{ent['blind_sdf']}",
                    "count": 1,
                }
            },
        ],
    }


# ---------------------------------------------------------------------------
# Geometry, Anchor Sanitization & Atom-Index Mapping
# ---------------------------------------------------------------------------
def _make_semiglobal_aligner() -> PairwiseAligner:
    aln = PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 2.0
    aln.mismatch_score = -4.0
    aln.open_internal_gap_score = -10.0
    aln.extend_internal_gap_score = -1.0
    aln.open_end_gap_score = 0.0
    aln.extend_end_gap_score = 0.0
    return aln


_SEMIGLOBAL_ALIGNER = _make_semiglobal_aligner()


def align_chain_semiglobal(poly: Sequence[Any], canon_seq: str) -> Dict[int, int]:
    """True semi-global sequence alignment (zero end-gap penalty) mapping observed -> canonical indices."""
    obs_seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in poly)
    if obs_seq == canon_seq:
        return {i: i for i in range(len(poly))}
    best = _SEMIGLOBAL_ALIGNER.align(obs_seq, canon_seq)[0]
    obs_blocks, canon_blocks = best.aligned
    out: Dict[int, int] = {}
    for (os_, oe_), (cs_, ce_) in zip(obs_blocks, canon_blocks):
        for k in range(oe_ - os_):
            oi = int(os_ + k)
            ci = int(cs_ + k)
            if obs_seq[oi] == canon_seq[ci]:
                out[oi] = ci
    return out


def kabsch_np(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Proper-rotation Kabsch alignment mapping ``P`` onto ``Q`` (``P @ R.T + t ~= Q``)."""
    p64 = np.asarray(P, dtype=np.float64)
    q64 = np.asarray(Q, dtype=np.float64)
    pm, qm = p64.mean(0), q64.mean(0)
    H = (p64 - pm).T @ (q64 - qm)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    t = qm - pm @ R.T
    return R, t


def load_complete_reference_atoms(ref_cif: Optional[Path]) -> Dict[Tuple[str, int, str], np.ndarray]:
    """Load an optional complete 214-residue reference structure with detached terminal O/OXT sanitized."""
    if ref_cif is None or not ref_cif.is_file():
        return {}
    st = gemmi.read_structure(str(ref_cif))
    st.remove_alternative_conformations()
    out: Dict[Tuple[str, int, str], np.ndarray] = {}
    for ch_key in ("A", "B"):
        if ch_key not in [c.name for c in st[0]]:
            continue
        poly = list(st[0][ch_key].get_polymer())
        for ri0, res in enumerate(poly):
            det_names = {an for an, _ in find_detached_atoms_in_residue(res, DETACHED_CUTOFF_A)}
            for a in res:
                if a.is_hydrogen():
                    continue
                an = a.name.strip()
                if an in det_names and an in ("O", "OXT"):
                    continue
                out[(ch_key, ri0, an)] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
            if (ch_key, ri0, "CA") in out and (ch_key, ri0, "C") in out:
                if (ch_key, ri0, "O") not in out:
                    if (ch_key, ri0, "OXT") in out:
                        out[(ch_key, ri0, "O")] = impute_second_carboxylate_oxygen(
                            out[(ch_key, ri0, "CA")], out[(ch_key, ri0, "C")], out[(ch_key, ri0, "OXT")]
                        )
                    elif (ch_key, ri0, "N") in out:
                        out[(ch_key, ri0, "O")] = impute_carbonyl_o_from_backbone(
                            out[(ch_key, ri0, "N")], out[(ch_key, ri0, "CA")], out[(ch_key, ri0, "C")]
                        )
                if (ch_key, ri0, "OXT") not in out and ri0 == len(poly) - 1 and (ch_key, ri0, "O") in out:
                    out[(ch_key, ri0, "OXT")] = impute_second_carboxylate_oxygen(
                        out[(ch_key, ri0, "CA")], out[(ch_key, ri0, "C")], out[(ch_key, ri0, "O")]
                    )
    return out


def map_sanitized_anchor_to_opendde(
    anchor_path: Path,
    smiles: str,
    fm: Dict[str, torch.Tensor],
    label: str,
    ref_atoms: Dict[Tuple[str, int, str], np.ndarray],
    sdf_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Map a sanitized anchor complex into the exact OpenDDE ``(N_atom, 3)`` coordinate layout."""
    st = gemmi.read_structure(str(anchor_path))
    st.remove_alternative_conformations()
    ch_map: Dict[str, List[Any]] = {}
    for ch in st[0]:
        poly = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(poly) >= 20:
            ch_map["A" if len(poly) < 80 else "B"] = poly
    if "A" not in ch_map or "B" not in ch_map:
        raise ValueError(f"{label}: missing A/B protein chains in {anchor_path}")

    o2c_a = align_chain_semiglobal(ch_map["A"], ZIKA_NS2B_SEQ)
    o2c_b = align_chain_semiglobal(ch_map["B"], ZIKA_NS3_SEQ)
    if len(o2c_a) < 35 or len(o2c_b) < 145:
        raise ValueError(f"{label}: insufficient sequence alignment A={len(o2c_a)}, B={len(o2c_b)}")

    atom_xyz: Dict[Tuple[str, int, str], np.ndarray] = {}
    n_excluded_detached = 0
    for ch_key, poly, o2c in (("A", ch_map["A"], o2c_a), ("B", ch_map["B"], o2c_b)):
        for o_i, res in enumerate(poly):
            if o_i not in o2c:
                continue
            ri0 = o2c[o_i]
            det_names = {an for an, _ in find_detached_atoms_in_residue(res, DETACHED_CUTOFF_A)}
            n_excluded_detached += len(det_names)
            for a in res:
                if a.is_hydrogen():
                    continue
                an = a.name.strip()
                if an in det_names:
                    continue
                atom_xyz[(ch_key, ri0, an)] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)

    sup_ref: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None

    def _get_sup_ref() -> Dict[Tuple[str, int, str], np.ndarray]:
        nonlocal sup_ref
        if sup_ref is None:
            if not ref_atoms:
                raise RuntimeError(f"{label}: missing anchor protein atom and no --reference-complete-cif provided")
            p_src, p_dst = [], []
            for k, xyz in atom_xyz.items():
                if k[2] == "CA" and k in ref_atoms:
                    p_src.append(ref_atoms[k])
                    p_dst.append(xyz)
            R, t = kabsch_np(np.asarray(p_src), np.asarray(p_dst))
            sup_ref = {k: (v @ R.T + t) for k, v in ref_atoms.items()}
        return sup_ref

    n_atoms = int(len(fm["is_protein"]))
    prot_gidx = np.where(fm["is_protein"].numpy().astype(bool))[0]
    lig_gidx = np.where(fm["is_ligand"].numpy().astype(bool))[0]

    chars = fm["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
    a2t = fm["atom_to_token_idx"].numpy()
    asym_tok = fm["asym_id"].numpy()
    res_idx_tok = fm["residue_index"].numpy()

    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    n_o_imputed = 0
    n_oxt_imputed = 0
    n_ref_imputed = 0
    n_resolved = 0

    for ai in prot_gidx:
        ti = int(a2t[ai])
        ch_name = "A" if int(asym_tok[ti]) == 0 else "B"
        ri0 = int(res_idx_tok[ti]) - 1
        an = anames[ai]
        key = (ch_name, ri0, an)
        if key in atom_xyz:
            coords[ai] = atom_xyz[key]
            n_resolved += 1
        elif an == "O" and (ch_name, ri0, "CA") in atom_xyz and (ch_name, ri0, "C") in atom_xyz:
            if (ch_name, ri0, "OXT") in atom_xyz:
                coords[ai] = impute_second_carboxylate_oxygen(
                    atom_xyz[(ch_name, ri0, "CA")], atom_xyz[(ch_name, ri0, "C")], atom_xyz[(ch_name, ri0, "OXT")]
                )
            elif (ch_name, ri0, "N") in atom_xyz:
                coords[ai] = impute_carbonyl_o_from_backbone(
                    atom_xyz[(ch_name, ri0, "N")], atom_xyz[(ch_name, ri0, "CA")], atom_xyz[(ch_name, ri0, "C")]
                )
            else:
                coords[ai] = _get_sup_ref()[key]
                n_ref_imputed += 1
            atom_xyz[key] = coords[ai]
            n_o_imputed += 1
        elif an == "OXT" and all((ch_name, ri0, k) in atom_xyz for k in ("CA", "C", "O")):
            coords[ai] = impute_second_carboxylate_oxygen(
                atom_xyz[(ch_name, ri0, "CA")], atom_xyz[(ch_name, ri0, "C")], atom_xyz[(ch_name, ri0, "O")]
            )
            atom_xyz[key] = coords[ai]
            n_oxt_imputed += 1
        else:
            s_ref = _get_sup_ref()
            if key not in s_ref:
                raise KeyError(f"{label}: missing atom {key} even in reference structure")
            coords[ai] = s_ref[key]
            n_ref_imputed += 1

    # Verify zero detached protein heavy atoms after mapping
    res_atoms: Dict[Tuple[str, int], List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for ai in prot_gidx:
        ti = int(a2t[ai])
        ch_name = "A" if int(asym_tok[ti]) == 0 else "B"
        ri0 = int(res_idx_tok[ti]) - 1
        res_atoms[(ch_name, ri0)].append((anames[ai], coords[ai]))
    for (ch_name, ri0), alist in res_atoms.items():
        if len(alist) < 2:
            continue
        arr = np.stack([p for _, p in alist], axis=0)
        dm = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
        np.fill_diagonal(dm, np.inf)
        mmin = dm.min(axis=1)
        bad = [(alist[i][0], float(mmin[i])) for i in range(len(alist)) if float(mmin[i]) > DETACHED_CUTOFF_A]
        if bad:
            raise AssertionError(f"{label}: detached atoms remain in {ch_name}:{ri0 + 1}: {bad}")

    # Ligand atom mapping with exact round-trip bond-length check
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    if ref_mol is None or ref_mol.GetNumAtoms() != len(lig_gidx):
        raise ValueError(f"{label}: ligand atom count mismatch vs OpenDDE featurization")
    ref_elems = [a.GetAtomicNum() for a in ref_mol.GetAtoms()]
    fm_elems = (fm["ref_element"][lig_gidx].argmax(-1).numpy() + 1).tolist()
    if ref_elems != fm_elems:
        raise ValueError(f"{label}: ligand element order mismatch vs OpenDDE featurization")

    pmol = extract_ligand_mol(anchor_path, sdf_path, smiles)
    match = pmol.GetSubstructMatch(ref_mol, useChirality=True)
    if not match or len(match) != ref_mol.GetNumAtoms():
        match = pmol.GetSubstructMatch(ref_mol, useChirality=False)
    if not match or len(match) != ref_mol.GetNumAtoms():
        q, t = Chem.RWMol(ref_mol), Chem.RWMol(pmol)
        for m_tmp in (q, t):
            for b in m_tmp.GetBonds():
                b.SetBondType(Chem.BondType.UNSPECIFIED)
                b.SetIsAromatic(False)
            for a in m_tmp.GetAtoms():
                a.SetFormalCharge(0)
                a.SetIsAromatic(False)
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        match = t.GetSubstructMatch(q)
    if not match or len(match) != len(lig_gidx):
        raise ValueError(f"{label}: ligand graph match failed")

    conf = pmol.GetConformer()
    lig_xyz = np.array(
        [[conf.GetAtomPosition(int(pi)).x, conf.GetAtomPosition(int(pi)).y, conf.GetAtomPosition(int(pi)).z] for pi in match],
        dtype=np.float64,
    )
    coords[lig_gidx] = lig_xyz

    bl_diffs = []
    for b in ref_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d_rt = float(np.linalg.norm(coords[lig_gidx[i]] - coords[lig_gidx[j]]))
        d_orig = float(np.linalg.norm(
            np.array(conf.GetAtomPosition(int(match[i]))) - np.array(conf.GetAtomPosition(int(match[j])))
        ))
        bl_diffs.append(abs(d_rt - d_orig))
    lig_rt_max = max(bl_diffs) if bl_diffs else 0.0
    min_pl_d = float(np.min(np.linalg.norm(coords[prot_gidx][:, None, :] - lig_xyz[None, :, :], axis=-1)))

    if not np.isfinite(coords).all():
        raise AssertionError(f"{label}: non-finite coordinates after anchor mapping")
    if lig_rt_max >= 1e-4:
        raise AssertionError(f"{label}: ligand bond-length round-trip error {lig_rt_max:.6f} A >= 1e-4 A")
    if not (1.5 < min_pl_d < 6.0):
        raise AssertionError(f"{label}: suspicious protein-ligand min distance {min_pl_d:.2f} A")

    diag = {
        "lig_bl_max_err": round(lig_rt_max, 6),
        "n_prot_resolved": n_resolved,
        "n_excluded_detached": n_excluded_detached,
        "n_o_imputed": n_o_imputed,
        "n_oxt_imputed": n_oxt_imputed,
        "n_ref_imputed": n_ref_imputed,
        "min_pl_dist": round(min_pl_d, 4),
    }
    return coords.astype(np.float32), diag


# ---------------------------------------------------------------------------
# Diffusion Samplers (Low-Noise Coupled SDEdit & De Novo) + Cluster-L1avg
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_sdedit_trajectories(
    model: Any,
    struct_feat: Dict[str, Any],
    struct_s_inputs: torch.Tensor,
    struct_s: torch.Tensor,
    struct_z: Optional[torch.Tensor],
    diff_cache: Dict[str, Any],
    x_anchor_gpu: torch.Tensor,  # (N_atom, 3) float32
    sigma_start: float,
    n_sample: int,
    projector: Optional[ProtenixProjector2610],
    seed: int,
    step_scale_eta: float = 1.5,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    n_step_full: int = 200,
    diff_chunk_size: int = 5,
) -> Tuple[torch.Tensor, int, float]:
    """Run coupled protein+ligand EDM SDEdit from ``x_anchor_gpu`` at noise level ``sigma_start``."""
    from opendde.model.utils import centre_random_augmentation
    from opendde.utils.torch_utils import autocasting_disable_decorator

    device = x_anchor_gpu.device
    skip_amp = bool(model.configs.skip_amp.sample_diffusion)
    dtype = torch.float32 if skip_amp else struct_s_inputs.dtype

    full_sched = model.inference_noise_scheduler(N_step=n_step_full, device=device, dtype=dtype)
    start_idx = int(torch.argmin(torch.abs(full_sched.float() - float(sigma_start))).item())
    sub_sched = full_sched[start_idx:]
    actual_sigma = float(sub_sched[0].item())

    pair_z = diff_cache["pair_z"].to(dtype) if diff_cache["pair_z"] is not None else None
    p_lm = diff_cache["p_lm/c_l"][0].to(dtype) if diff_cache["p_lm/c_l"][0] is not None else None
    c_l = diff_cache["p_lm/c_l"][1].to(dtype) if diff_cache["p_lm/c_l"][1] is not None else None
    z_tr = None if pair_z is not None else struct_z.to(dtype)
    s_in = struct_s_inputs.to(dtype)
    s_tr = struct_s.to(dtype)

    x_init = (x_anchor_gpu - x_anchor_gpu.mean(dim=-2, keepdim=True)).to(dtype)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    denoise_net = model.diffusion_module
    enable_fusion = model.enable_efficient_fusion

    @autocasting_disable_decorator(skip_amp)
    def _run_chunk(kc: int) -> torch.Tensor:
        eps0 = torch.randn((kc, x_init.shape[0], 3), device=device, dtype=torch.float32, generator=torch_gen)
        x_l = x_init.float().unsqueeze(0).expand(kc, -1, -1) + sub_sched[0].float() * eps0
        for c_tau_last, c_tau in zip(sub_sched[:-1], sub_sched[1:]):
            x_l = (
                centre_random_augmentation(
                    x_input_coords=x_l,
                    N_sample=1,
                    torch_generator=torch_gen,
                    numpy_rng=np_rng,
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
            ct = float(c_tau)
            if projector is not None and ct <= projector.cfg.t_thresh:
                x_denoised = projector.project(x_denoised, final_step=False)
            delta = (x_noisy - x_denoised) / t_hat_t[..., None, None]
            dt = c_tau.float() - t_hat_t
            x_l = x_noisy + float(step_scale_eta) * dt[..., None, None] * delta
        if projector is not None:
            x_l = projector.project(x_l, final_step=True)
        return x_l

    chunks: List[torch.Tensor] = []
    rem = int(n_sample)
    while rem > 0:
        kc = min(int(diff_chunk_size), rem)
        chunks.append(_run_chunk(kc))
        rem -= kc
    return torch.cat(chunks, dim=0).float(), start_idx, actual_sigma


@torch.no_grad()
def run_denovo_trajectories(
    model: Any,
    struct_feat: Dict[str, Any],
    struct_s_inputs: torch.Tensor,
    struct_s: torch.Tensor,
    struct_z: Optional[torch.Tensor],
    diff_cache: Dict[str, Any],
    n_sample: int,
    projector: Optional[ProtenixProjector2610],
    seed: int,
    step_scale_eta: float = 1.5,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale_lambda: float = 1.003,
    n_step_full: int = 200,
    diff_chunk_size: int = 5,
) -> Tuple[torch.Tensor, int, float]:
    """Run full de novo EDM diffusion sampling from pure Gaussian noise with Proj2610."""
    from opendde.model.utils import centre_random_augmentation
    from opendde.utils.torch_utils import autocasting_disable_decorator

    device = struct_s_inputs.device
    skip_amp = bool(model.configs.skip_amp.sample_diffusion)
    dtype = torch.float32 if skip_amp else struct_s_inputs.dtype
    n_atom = int(struct_feat["atom_to_token_idx"].size(-1))

    full_sched = model.inference_noise_scheduler(N_step=n_step_full, device=device, dtype=dtype)
    actual_sigma = float(full_sched[0].item())

    pair_z = diff_cache["pair_z"].to(dtype) if diff_cache["pair_z"] is not None else None
    p_lm = diff_cache["p_lm/c_l"][0].to(dtype) if diff_cache["p_lm/c_l"][0] is not None else None
    c_l = diff_cache["p_lm/c_l"][1].to(dtype) if diff_cache["p_lm/c_l"][1] is not None else None
    z_tr = None if pair_z is not None else struct_z.to(dtype)
    s_in = struct_s_inputs.to(dtype)
    s_tr = struct_s.to(dtype)

    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    denoise_net = model.diffusion_module
    enable_fusion = model.enable_efficient_fusion

    @autocasting_disable_decorator(skip_amp)
    def _run_chunk(kc: int) -> torch.Tensor:
        x_l = full_sched[0].float() * torch.randn(
            (kc, n_atom, 3), device=device, dtype=torch.float32, generator=torch_gen
        )
        for c_tau_last, c_tau in zip(full_sched[:-1], full_sched[1:]):
            x_l = (
                centre_random_augmentation(
                    x_input_coords=x_l,
                    N_sample=1,
                    torch_generator=torch_gen,
                    numpy_rng=np_rng,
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
            ct = float(c_tau)
            if projector is not None and ct <= projector.cfg.t_thresh:
                x_denoised = projector.project(x_denoised, final_step=False)
            delta = (x_noisy - x_denoised) / t_hat_t[..., None, None]
            dt = c_tau.float() - t_hat_t
            x_l = x_noisy + float(step_scale_eta) * dt[..., None, None] * delta
        if projector is not None:
            x_l = projector.project(x_l, final_step=True)
        return x_l

    chunks: List[torch.Tensor] = []
    rem = int(n_sample)
    while rem > 0:
        kc = min(int(diff_chunk_size), rem)
        chunks.append(_run_chunk(kc))
        rem -= kc
    return torch.cat(chunks, dim=0).float(), 0, actual_sigma


def build_cluster_l1avg_from_trajs(
    coords_k: np.ndarray,  # (K, N_atom, 3)
    ca_gidx: np.ndarray,
    lig_gidx: np.ndarray,
    smiles: str,
    projector: ProtenixProjector2610,
    device: torch.device,
    sigma_kde: float = DEFAULT_KDE_SIGMA,
    radius: float = DEFAULT_CLUSTER_RADIUS,
) -> Dict[str, Any]:
    """Compute Cluster-L1avg [sigma_kde=0.75 A, r=1.50 A] and medoid / r=2.50 A references."""
    K = int(coords_k.shape[0])
    ref_ca = coords_k[0, ca_gidx]
    ref_lig = coords_k[0, lig_gidx]
    pmask = np.linalg.norm(ref_ca - ref_lig.mean(0), axis=1) <= 10.0
    if int(pmask.sum()) < 20:
        pmask = np.ones(len(ca_gidx), dtype=bool)

    base_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    mols = []
    for k in range(K):
        R, t = kabsch_np(coords_k[k, ca_gidx][pmask], ref_ca[pmask])
        al = coords_k[k, lig_gidx] @ R.T + t
        m = Chem.Mol(base_mol)
        m.RemoveAllConformers()
        conf = Chem.Conformer(m.GetNumAtoms())
        for i in range(m.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(float(al[i, 0]), float(al[i, 1]), float(al[i, 2])))
        m.AddConformer(conf, assignId=True)
        mols.append(m)

    D = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            d = float(rdMolAlign.CalcRMS(mols[i], mols[j]))
            D[i, j] = D[j, i] = d

    med_k = int(np.argmin(D.mean(axis=1)))
    kde_weights = np.exp(-0.5 * (D / float(sigma_kde)) ** 2).sum(axis=1)
    kde_k = int(np.argmax(kde_weights))

    syms = base_mol.GetSubstructMatches(base_mol, uniquify=False, maxMatches=64)
    sym_perms = [list(s) for s in syms if len(s) == base_mol.GetNumAtoms()] or [
        list(range(base_mol.GetNumAtoms()))
    ]

    def _avg_and_project(anchor_k: int, members: List[int]) -> Tuple[np.ndarray, float]:
        anc_ca = coords_k[anchor_k, ca_gidx]
        anc_lig = coords_k[anchor_k, lig_gidx]
        pmask_a = np.linalg.norm(anc_ca - anc_lig.mean(0), axis=1) <= 10.0
        if int(pmask_a.sum()) < 20:
            pmask_a = np.ones(len(ca_gidx), dtype=bool)

        aligned_list = []
        for k in members:
            R, t = kabsch_np(coords_k[k, ca_gidx][pmask_a], anc_ca[pmask_a])
            lk = coords_k[k, lig_gidx] @ R.T + t
            best_lk = lk
            best_d = 1e9
            for perm in sym_perms:
                cand = lk[perm]
                dd = float(np.sqrt(np.mean(np.sum((cand - anc_lig) ** 2, axis=-1))))
                if dd < best_d:
                    best_d = dd
                    best_lk = cand
            aligned_list.append(best_lk)

        avg_lig = np.mean(aligned_list, axis=0).astype(np.float64)
        pre_shift = float(np.sqrt(np.mean(np.sum((avg_lig - anc_lig) ** 2, axis=-1))))
        if len(members) == 1:
            return coords_k[anchor_k].copy().astype(np.float32), 0.0

        out_coords = coords_k[anchor_k].copy().astype(np.float32)
        out_coords[lig_gidx] = avg_lig.astype(np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(out_coords).unsqueeze(0).to(device=device, dtype=torch.float32)
            x_proj = projector.project(x_t, final_step=True)[0].cpu().numpy()
        return x_proj.astype(np.float32), pre_shift

    cl_members = sorted(k for k in range(K) if D[kde_k, k] <= float(radius))
    r250_members = sorted(k for k in range(K) if D[med_k, k] <= 2.50)

    x_cluster_l1avg, cl_pre_shift = _avg_and_project(kde_k, cl_members)
    x_l1avg_r250, r250_pre_shift = _avg_and_project(med_k, r250_members)

    return {
        "D": D,
        "med_k": med_k,
        "kde_k": kde_k,
        "cl_members": cl_members,
        "r250_members": r250_members,
        "x_cluster_l1avg": x_cluster_l1avg,
        "cl_pre_shift": cl_pre_shift,
        "x_l1avg_r250": x_l1avg_r250,
        "r250_pre_shift": r250_pre_shift,
        "x_kde_single": coords_k[kde_k].copy().astype(np.float32),
        "x_medoid": coords_k[med_k].copy().astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Structure Export Helpers
# ---------------------------------------------------------------------------
def write_ligand_sdf(smiles: str, coords_np: np.ndarray, out_sdf: Path) -> None:
    """Write heavy-atom ligand SDF with 3D stereochemistry assigned from coordinates."""
    mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    if mol is None or mol.GetNumAtoms() != len(coords_np):
        raise ValueError(f"Ligand atom count mismatch for {out_sdf}")
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = coords_np[i]
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_sdf.with_suffix(f".p{os.getpid()}.sdf.tmp")
    w = Chem.SDWriter(str(tmp))
    w.write(mol)
    w.close()
    os.replace(tmp, out_sdf)


def write_canonical_complex_pdb(
    st: gemmi.Structure,
    lig_mol: Chem.Mol,
    label: str,
    out_pdb: Path,
) -> List[str]:
    """Write canonical 3-chain OpenBind PDB (chains A/B protein + chain C LIG + CONECT + END)."""
    st_c = st.clone()
    st_c.remove_alternative_conformations()
    st_c.setup_entities()
    st_c.remove_hydrogens()
    for ch in list(st_c[0]):
        aa_res = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if ch.name not in ("A", "B") or len(aa_res) < 20:
            st_c[0].remove_chain(ch.name)
        else:
            for idx in range(len(ch) - 1, -1, -1):
                if not gemmi.find_tabulated_residue(ch[idx].name).is_amino_acid():
                    del ch[idx]
    fixes = sanitize_gemmi_protein_inplace(st_c)
    st_c.name = label

    prot_lines = [
        ln for ln in st_c.make_pdb_string().splitlines()
        if not ln.startswith(("END", "MASTER", "CONECT"))
    ]
    max_serial = 0
    for ln in prot_lines:
        if ln.startswith(("ATOM  ", "HETATM", "TER   ")):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except ValueError:
                pass

    lig = Chem.RemoveAllHs(Chem.Mol(lig_mol))
    conf = lig.GetConformer()
    elem_counts: Dict[str, int] = defaultdict(int)
    lig_serials: List[int] = []
    het_lines: List[str] = []
    cur_serial = max_serial + 1
    for ai, atom in enumerate(lig.GetAtoms()):
        el = atom.GetSymbol().upper()
        elem_counts[el] += 1
        raw_name = f"{el}{elem_counts[el]}"
        aname = f" {raw_name:<3s}" if (len(el) == 1 and len(raw_name) < 4) else f"{raw_name:<4s}"[:4]
        pos = conf.GetAtomPosition(ai)
        het_lines.append(
            f"HETATM{cur_serial:5d} {aname} LIG C   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00 20.00          {el:>2s}  "
        )
        lig_serials.append(cur_serial)
        cur_serial += 1

    conect_lines = [
        f"CONECT{lig_serials[b.GetBeginAtomIdx()]:5d}{lig_serials[b.GetEndAtomIdx()]:5d}" + " " * 64
        for b in lig.GetBonds()
    ]
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pdb.with_suffix(f".p{os.getpid()}.pdb.tmp")
    tmp.write_text("\n".join(prot_lines + het_lines + conect_lines + ["END" + " " * 77]) + "\n")
    os.replace(tmp, out_pdb)
    return fixes


def save_pose_bundle(
    atom_array: Any,
    entity_poly_type: Dict[str, str],
    coords_np: np.ndarray,
    lig_gidx: np.ndarray,
    smiles: str,
    label: str,
    out_cif: Path,
    out_pdb: Optional[Path],
    out_sdf: Path,
) -> None:
    """Atomically write mmCIF, heavy-atom SDF, and optional canonical 3-chain PDB."""
    from opendde.data.utils import save_structure_cif

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    tmp_cif = out_cif.with_suffix(f".p{os.getpid()}.cif.tmp")
    save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=torch.from_numpy(coords_np.astype(np.float32)),
        output_fpath=str(tmp_cif),
        entity_poly_type=entity_poly_type,
        pdb_id=label,
    )
    os.replace(tmp_cif, out_cif)
    write_ligand_sdf(smiles, coords_np[lig_gidx], out_sdf)
    if out_pdb is not None:
        st = gemmi.read_structure(str(out_cif))
        lig = Chem.MolFromMolFile(str(out_sdf), removeHs=True, sanitize=True)
        if lig is None:
            raise RuntimeError(f"Failed to read written ligand SDF: {out_sdf}")
        write_canonical_complex_pdb(st, lig, label, out_pdb)


# ---------------------------------------------------------------------------
# GPU VRAM Guard, Manifest Loading & Config-Hash Resume
# ---------------------------------------------------------------------------
def check_gpu_vram(min_free_mib: int = 15360) -> None:
    """Verify the first visible CUDA GPU has at least ``min_free_mib`` free VRAM."""
    if min_free_mib <= 0:
        return
    cvis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip()
    gpu_id = cvis.split(",")[0].strip() if cvis else "0"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used, free = [int(x.strip()) for x in out.split(",")]
        print(
            f"[VRAM GUARD] GPU {gpu_id}: used={used} MiB, free={free} MiB ({free / 1024:.2f} GiB) "
            f"(min required={min_free_mib} MiB)",
            flush=True,
        )
        if free < min_free_mib:
            raise RuntimeError(f"GPU {gpu_id} free VRAM {free} MiB < {min_free_mib} MiB")
    except FileNotFoundError:
        pass


def load_run_manifest(
    manifest_path: Path,
    anchor_dir: Optional[Path],
    anchor_zip: Optional[Path],
    extracted_anchor_dir: Path,
    target_filter: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load target specifications and stage anchor PDBs from ``anchor_dir`` or ``anchor_zip``."""
    raw = json.loads(manifest_path.read_text())
    if isinstance(raw, dict):
        entries = raw.get("targets") or raw.get("all_400") or raw.get("ligands") or []
        meta = dict(raw.get("meta", {}))
        for k in ("templates_clean_dir", "release_dates_k4_path"):
            if k in raw and k not in meta:
                meta[k] = raw[k]
    else:
        entries, meta = raw, {}

    want = set(target_filter) if target_filter else None
    z_handle = zipfile.ZipFile(anchor_zip, "r") if (anchor_zip is not None and anchor_zip.is_file()) else None
    specs: List[Dict[str, Any]] = []
    try:
        for idx, row in enumerate(entries):
            tid = str(row.get("target_id") or row.get("label") or row.get("name")).strip()
            if want is not None and tid not in want:
                continue
            ent = dict(row)
            ent["idx"] = idx
            ent["target_id"] = tid
            ent["smiles"] = str(ent.get("smiles") or ent.get("input_smiles"))
            ent["n_heavy"] = int(ent.get("n_heavy") or Chem.RemoveAllHs(Chem.MolFromSmiles(ent["smiles"])).GetNumAtoms())

            # Resolve anchor PDB path if running SDEdit
            anc_p: Optional[Path] = None
            if ent.get("anchor_pdb") and Path(ent["anchor_pdb"]).is_file():
                anc_p = Path(ent["anchor_pdb"])
            elif anchor_dir is not None and (anchor_dir / f"{tid}.pdb").is_file():
                anc_p = anchor_dir / f"{tid}.pdb"
            elif z_handle is not None and f"{tid}.pdb" in z_handle.namelist():
                extracted_anchor_dir.mkdir(parents=True, exist_ok=True)
                anc_p = extracted_anchor_dir / f"{tid}__anchor.pdb"
                anc_p.write_bytes(z_handle.read(f"{tid}.pdb"))
            if anc_p is not None:
                ent["anchor_pdb"] = str(anc_p)
                ent["anchor_sha256"] = sha256_file(anc_p)
            specs.append(ent)
    finally:
        if z_handle is not None:
            z_handle.close()
    return specs, meta


def compute_run_config_hash(
    ent: Dict[str, Any],
    mode: str,
    weights: Tuple[float, float, float],
    ckpt_path: Path,
    args: argparse.Namespace,
) -> str:
    cfg = {
        "pipeline": "soupfold_opendde_v2_fp32_cluster_l1avg",
        "mode": mode,
        "target_id": ent["target_id"],
        "anchor_sha256": ent.get("anchor_sha256", ""),
        "weights": list(weights),
        "ckpt_size": ckpt_path.stat().st_size if ckpt_path.is_file() else 0,
        "sigma": float(args.sigma) if mode == "sdedit" else 0.0,
        "kde_sigma": float(args.kde_sigma),
        "cluster_radius": float(args.cluster_radius),
        "n_step_full": int(args.n_step_full),
        "n_cycle": int(args.n_cycle),
        "k_samples": int(args.k_samples),
        "diff_chunk": int(args.diff_chunk),
        "trunk_seed": int(args.trunk_seed),
        "diff_bf16": False,
        "proj_2610": True,
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def is_completed(done_dir: Path, tid: str, expected_hash: str) -> bool:
    dp = done_dir / f"{tid}.json"
    if not dp.is_file() or dp.stat().st_size == 0:
        return False
    try:
        obj = json.loads(dp.read_text())
        if obj.get("run_config_hash") != expected_hash:
            return False
        for tag in ("cluster_l1avg", "kde_single", "l1avg_r250", "medoid"):
            p = Path(obj["poses"][tag]["pdb"])
            if not p.is_file() or p.stat().st_size == 0:
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    os.environ.setdefault("LAYERNORM_TYPE", "torch")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

    ap = argparse.ArgumentParser(
        description="Pair-blended OpenDDE v2 (40/30/30) fp32 diffusion & low-sigma SDEdit with Cluster-L1avg."
    )
    ap.add_argument("--config", type=Path, default=None, help="Optional pipeline config YAML/JSON.")
    ap.add_argument("--manifest", type=Path, required=True, help="Target manifest JSON.")
    ap.add_argument("--mode", choices=["sdedit", "denovo"], default="sdedit", help="Refinement (sdedit) or full de novo sampling.")
    ap.add_argument("--tpl-mode", choices=["k4", "notpl"], default="k4", help="Template conditioning mode.")
    ap.add_argument("--targets", type=str, default=None, help="Optional comma-separated target_id subset.")
    ap.add_argument("--anchor-dir", type=Path, default=None, help="Directory of <target_id>.pdb anchors for sdedit mode.")
    ap.add_argument("--anchor-zip", type=Path, default=None, help="ZIP archive of <target_id>.pdb anchors for sdedit mode.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="OpenDDE v2 checkpoint (.pt).")
    ap.add_argument("--pair-cache-dir", type=Path, default=None, help="Directory containing px2025/ and boltz2/ cached pair tensors.")
    ap.add_argument("--pairmaps-dir", type=Path, default=None, help="Directory containing trained PairMap checkpoints.")
    ap.add_argument("--templates-dir", type=Path, default=None, help="Directory of cleaned template mmCIF files.")
    ap.add_argument("--release-dates", type=Path, default=None, help="Template release dates JSON.")
    ap.add_argument("--kalign-bin", type=Path, default=None, help="Executable kalign binary or wrapper.")
    ap.add_argument("--reference-complete-cif", type=Path, default=None, help="Optional complete 214-res structure for missing atom imputation.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for poses and completion receipts.")
    ap.add_argument("--traj-dir", type=Path, default=None, help="Optional directory for bulk raw k00..k(K-1) trajectories.")
    ap.add_argument("--weights", type=str, default="0.40,0.30,0.30", help="Comma-separated blend weights (OpenDDE,Protenix,Boltz2).")
    ap.add_argument("--sigma", type=float, default=DEFAULT_SIGMA_SDEDIT, help="SDEdit starting noise sigma in Angstroms (e.g., 1.0 or 1.5).")
    ap.add_argument("--kde-sigma", type=float, default=DEFAULT_KDE_SIGMA, help="Gaussian KDE bandwidth for Cluster-L1avg.")
    ap.add_argument("--cluster-radius", type=float, default=DEFAULT_CLUSTER_RADIUS, help="Cluster averaging radius in Angstroms.")
    ap.add_argument("--k-samples", type=int, default=10, help="Number of diffusion trajectories per target.")
    ap.add_argument("--diff-chunk", type=int, default=5, help="Diffusion batch chunk size.")
    ap.add_argument("--n-cycle", type=int, default=4, help="Pairformer recycling iterations.")
    ap.add_argument("--n-step-full", type=int, default=200, help="Total steps in full EDM schedule.")
    ap.add_argument("--trunk-seed", type=int, default=69427, help="Seed for trunk recycling.")
    ap.add_argument("--diff-seed-base", type=int, default=20261215, help="Base seed for diffusion trajectories.")
    ap.add_argument("--min-free-mib", type=int, default=15360, help="Minimum free GPU VRAM required (0 to disable check).")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only verification of featurization, pair cache, and anchor mapping.")
    ap.add_argument("--overwrite", action="store_true", help="Re-run targets even if matching done receipts exist.")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()

    def _opt_cfg_path(*keys: str, default: Optional[str] = None) -> Optional[Path]:
        try:
            return resolve_path(cfg, *keys, default=default)
        except KeyError:
            return None

    ckpt_path = args.checkpoint or _opt_cfg_path("checkpoints", "opendde_v2")
    pairmap_px_path = (
        (args.pairmaps_dir / "best_px2025_to_opendde_v2.pt")
        if args.pairmaps_dir is not None
        else _opt_cfg_path("checkpoints", "pairmap_protenix")
    )
    pairmap_b2_path = (
        (args.pairmaps_dir / "best_boltz2_to_opendde_v2.pt")
        if args.pairmaps_dir is not None
        else _opt_cfg_path("checkpoints", "pairmap_boltz2")
    )
    work_dir = _opt_cfg_path("work_dir", default="work")
    pair_cache_dir = args.pair_cache_dir or _opt_cfg_path("refine", "pair_cache_dir") or (work_dir / "pair_cache" if work_dir else None)
    kalign_bin = args.kalign_bin or _opt_cfg_path("tools", "kalign_bin")
    ref_complete_cif = args.reference_complete_cif or _opt_cfg_path("inputs", "complete_reference_cif")
    msa_paths = {
        "ns2b_pair": str(_opt_cfg_path("msa", "ns2b_pair") or ZIKA_NS2B_PAIR_A3M),
        "ns2b_nonpair": str(_opt_cfg_path("msa", "ns2b_nonpair") or ZIKA_NS2B_NONPAIR_A3M),
        "ns3_pair": str(_opt_cfg_path("msa", "ns3_pair") or ZIKA_NS3_PAIR_A3M),
        "ns3_nonpair": str(_opt_cfg_path("msa", "ns3_nonpair") or ZIKA_NS3_NONPAIR_A3M),
    }

    if ckpt_path is None:
        ap.error("Provide --checkpoint or set checkpoints.opendde_v2 in config.")
    if pair_cache_dir is None:
        ap.error("Provide --pair-cache-dir or set refine.pair_cache_dir / work_dir in config.")

    w_parts = [float(x.strip()) for x in args.weights.split(",")]
    if len(w_parts) != 3:
        raise ValueError(f"--weights must have 3 comma-separated floats, got {args.weights!r}")
    alpha_od2, alpha_px, alpha_b2 = w_parts[0], w_parts[1], w_parts[2]

    out_dir: Path = args.out_dir.resolve()
    done_dir = out_dir / "done"
    pose_dir = out_dir / "poses"
    traj_root = args.traj_dir.resolve() if args.traj_dir else (out_dir / "trajs")
    for d in (out_dir, done_dir, pose_dir, traj_root):
        d.mkdir(parents=True, exist_ok=True)

    target_filter = [x.strip() for x in args.targets.split(",") if x.strip()] if args.targets else None
    specs, tpl_meta = load_run_manifest(
        args.manifest,
        args.anchor_dir,
        args.anchor_zip,
        out_dir / "anchors_staged",
        target_filter=target_filter,
    )
    templates_dir = args.templates_dir or (
        Path(tpl_meta["templates_clean_dir"]) if tpl_meta.get("templates_clean_dir") else _opt_cfg_path("templates_dir")
    )
    release_dates = args.release_dates or (
        Path(tpl_meta["release_dates_k4_path"]) if tpl_meta.get("release_dates_k4_path") else _opt_cfg_path("templates", "release_dates")
    )

    if args.mode == "sdedit":
        missing_anc = [e["target_id"] for e in specs if not e.get("anchor_pdb")]
        if missing_anc:
            raise ValueError(f"SDEdit mode requires anchor PDBs; missing for {missing_anc[:5]}")

    for ent in specs:
        ent["run_config_hash"] = compute_run_config_hash(ent, args.mode, (alpha_od2, alpha_px, alpha_b2), ckpt_path, args)

    todo = specs if args.overwrite else [
        e for e in specs if not is_completed(done_dir, e["target_id"], e["run_config_hash"])
    ]
    print(
        f"[SOUPFOLD-{args.mode.upper()}] total={len(specs)} | done={len(specs) - len(todo)} | todo={len(todo)} | "
        f"weights=({alpha_od2:.2f},{alpha_px:.2f},{alpha_b2:.2f}) sigma={args.sigma} K={args.k_samples} "
        f"Cluster-L1avg(kde={args.kde_sigma}, r={args.cluster_radius}) dry_run={args.dry_run}",
        flush=True,
    )
    if not todo and not args.dry_run:
        print("[RESUME] All targets already complete with matching run_config_hash.", flush=True)
        return

    from opendde.model.opendde import update_input_feature_dict
    from opendde.utils.seed import seed_everything
    from opendde.utils.torch_utils import disable_cudnn_benchmark, to_device
    from runner.inference import opendde_kernel_inference_context, update_inference_configs

    install_single_chain_template_patches()
    ref_atoms = load_complete_reference_atoms(ref_complete_cif)

    if args.dry_run:
        device = torch.device("cpu")
    else:
        check_gpu_vram(args.min_free_mib)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required when not running with --dry-run")
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    t_load0 = time.perf_counter()
    use_tpl = args.tpl_mode == "k4"
    model, configs = load_opendde_v2_model(
        ckpt_path=ckpt_path,
        device=device,
        triangle_multiplicative="torch" if args.dry_run else "cuequivariance",
        triangle_attention="torch" if args.dry_run else "cuequivariance",
        enable_efficient_fusion=True,
        enable_diffusion_shared_vars_cache=True,
        n_cycle=args.n_cycle,
        n_step=args.n_step_full,
        dtype="bf16",
        use_msa=True,
        use_template=use_tpl,
        move_to_device=False,
    )

    tpl_cache = Path(tempfile.mkdtemp(prefix=f"opendde_tpl_cache_{os.getpid()}_"))
    if use_tpl:
        configure_k4_templates(configs, templates_dir, release_dates, tpl_cache, kalign_bin=kalign_bin, enable_tfg=False)
        featurizer = build_holotpl_featurizer(configs, max_template_date=MAX_TEMPLATE_DATE)
        enable_same_seq_k4_templates(featurizer)
    else:
        from opendde.data.inference.featurizer import InferenceFeaturizer
        featurizer = InferenceFeaturizer(configs)

    if args.dry_run:
        try:
            for ii, ent in enumerate(specs, 1):
                tid = ent["target_id"]
                job = build_opendde_job(ent, args.tpl_mode, msa_paths)
                data, atom_array = featurizer.featurize(job)
                n_tok = int(data["N_token"])
                if ordered_unique_chains(atom_array) != ("A", "B", "L"):
                    raise AssertionError(f"{tid}: unexpected chains {ordered_unique_chains(atom_array)}")
                if use_tpl:
                    audit_k4_single_chain_strict(tid, data["input_feature_dict"])

                centre = atom_array[atom_array.centre_atom_mask.astype(bool)]
                tok_elems = [str(e).capitalize() for e in centre.element]
                od_lig_elems = [_PT.GetAtomicNumber(e) for e in tok_elems[214:]]
                px_d = torch.load(pair_cache_dir / "px2025" / f"{tid}.pt", map_location="cpu", weights_only=False)
                b2_d = torch.load(pair_cache_dir / "boltz2" / f"{tid}.pt", map_location="cpu", weights_only=False)
                assert px_d["z"].shape == (n_tok, n_tok, 128) and b2_d["z"].shape == (n_tok, n_tok, 128)
                assert px_d["lig_elems"] == od_lig_elems and b2_d["lig_elems"] == od_lig_elems
                assert torch.isfinite(px_d["z"]).all() and torch.isfinite(b2_d["z"]).all()

                rt_str = "denovo"
                if args.mode == "sdedit":
                    _, rt_diag = map_sanitized_anchor_to_opendde(
                        Path(ent["anchor_pdb"]), ent["smiles"], data["input_feature_dict"], tid, ref_atoms
                    )
                    rt_str = f"rt_bl={rt_diag['lig_bl_max_err']:.6f}A min_pl={rt_diag['min_pl_dist']:.3f}A"
                print(f"  [DRY-RUN {ii:3d}/{len(specs)}] {tid:20s} n_tok={n_tok:3d} {rt_str}", flush=True)
        finally:
            shutil.rmtree(tpl_cache, ignore_errors=True)
        print(f"[DRY-RUN PASS] {len(specs)}/{len(specs)} targets verified.", flush=True)
        return

    # Load PairMap projection networks & move OpenDDE v2 onto GPU
    if pairmap_px_path is None or pairmap_b2_path is None:
        raise ValueError("Provide --pairmaps-dir or set checkpoints.pairmap_protenix & pairmap_boltz2 in config.")
    pm_px, stat_px, stat_od_a = load_pairmap_ckpt(pairmap_px_path, device)
    pm_b2, stat_b2, stat_od_b = load_pairmap_ckpt(pairmap_b2_path, device)
    assert torch.allclose(stat_od_a["mean"], stat_od_b["mean"], atol=1e-4)
    assert torch.allclose(stat_od_a["std"], stat_od_b["std"], atol=1e-4)

    model.to(device)
    model.eval()
    print(f"[GPU READY] Loaded OpenDDE v2 + PairMaps in {time.perf_counter() - t_load0:.1f}s", flush=True)

    t_run0 = time.perf_counter()
    max_peak_vram = 0.0

    try:
        with opendde_kernel_inference_context(configs), disable_cudnn_benchmark(device):
            for ii, ent in enumerate(todo, 1):
                tid = ent["target_id"]
                smi = ent["smiles"]
                t0 = time.perf_counter()
                torch.cuda.reset_peak_memory_stats(0)

                # 1. Featurize + audit templates + load peer pair caches + map anchor
                job = build_opendde_job(ent, args.tpl_mode, msa_paths)
                data, atom_array = featurizer.featurize(job)
                n_tok = int(data["N_token"])
                n_l = int(ent["n_heavy"])
                assert ordered_unique_chains(atom_array) == ("A", "B", "L")
                k4_aud = audit_k4_single_chain_strict(tid, data["input_feature_dict"]) if use_tpl else {}

                centre = atom_array[atom_array.centre_atom_mask.astype(bool)]
                assert len(centre) == n_tok and n_tok == 214 + n_l
                tok_elems = [str(e).capitalize() for e in centre.element]
                od_lig_elems = [_PT.GetAtomicNumber(e) for e in tok_elems[214:]]

                px_dict = torch.load(pair_cache_dir / "px2025" / f"{tid}.pt", map_location="cpu", weights_only=False)
                b2_dict = torch.load(pair_cache_dir / "boltz2" / f"{tid}.pt", map_location="cpu", weights_only=False)
                z_px_raw, z_b2_raw = px_dict["z"], b2_dict["z"]
                assert z_px_raw.shape == (n_tok, n_tok, 128) and z_b2_raw.shape == (n_tok, n_tok, 128)
                assert px_dict["lig_elems"] == od_lig_elems and b2_dict["lig_elems"] == od_lig_elems
                assert torch.isfinite(z_px_raw).all() and torch.isfinite(z_b2_raw).all()

                fm_cpu = data["input_feature_dict"]
                x_anchor_np: Optional[np.ndarray] = None
                rt_diag: Dict[str, Any] = {}
                if args.mode == "sdedit":
                    x_anchor_np, rt_diag = map_sanitized_anchor_to_opendde(
                        Path(ent["anchor_pdb"]), smi, fm_cpu, tid, ref_atoms
                    )

                # 2. Build Proj2610 geometry projector & run OpenDDE v2 trunk
                update_inference_configs(model.configs, n_tok)
                model.configs.skip_amp.sample_diffusion = True  # fp32 diffusion
                model.configs.skip_amp.confidence_head = False

                prot_gidx = np.where(fm_cpu["is_protein"].numpy().astype(bool))[0]
                lig_gidx = np.where(fm_cpu["is_ligand"].numpy().astype(bool))[0]
                chars = fm_cpu["ref_atom_name_chars"].argmax(-1).numpy()
                anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
                ca_gidx = np.array([ai for ai in prot_gidx if anames[ai] == "CA"], dtype=np.int64)
                entity_poly_type = {k: v for k, v in data["entity_poly_type"].items() if v != "non-polymer"}

                ref_mol_2d = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
                mol_h = Chem.AddHs(ref_mol_2d)
                etk_opts = AllChem.ETKDGv3()
                etk_opts.randomSeed = 42
                if AllChem.EmbedMolecule(mol_h, etk_opts) != 0:
                    AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
                try:
                    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
                except Exception:
                    pass
                ref_mol_3d = Chem.RemoveAllHs(mol_h)
                all_elems = (fm_cpu["ref_element"].argmax(-1).numpy() + 1).astype(np.int64)
                projector = ProtenixProjector2610(
                    lig_mol_hfree=ref_mol_3d,
                    lig_gidx=lig_gidx,
                    prot_gidx=prot_gidx,
                    all_atomic_nums=all_elems,
                    device=device,
                    cfg=Proj2610Config(),
                )

                seed_everything(args.trunk_seed, deterministic=False)
                feat = to_device({k: v for k, v in fm_cpu.items()}, device)
                feat["inference_seed"] = torch.tensor(args.trunk_seed, dtype=torch.long, device=device)

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    feat = update_input_feature_dict(model.relative_position_encoding.generate_relp(feat))
                    dyn = hasattr(model.configs.infer_setting, "dynamic_chunk_size") and model.configs.infer_setting.dynamic_chunk_size
                    res_chunk = model._get_dynamic_chunk_size(n_tok) if dyn else model.configs.infer_setting.chunk_size
                    s_inputs, s, z_od2 = model.get_pairformer_output(
                        input_feature_dict=feat, N_cycle=args.n_cycle, chunk_size=res_chunk
                    )
                    for kdel in list(feat.keys()):
                        if "template_" in kdel or kdel in (
                            "msa", "has_deletion", "deletion_value", "msa_mask",
                            "profile", "deletion_mean", "token_bonds",
                        ):
                            del feat[kdel]
                    struct_chunk = res_chunk
                    if model.enable_structural_token_expansion and dyn:
                        struct_chunk = model._get_dynamic_chunk_size(feat["parent_residue_idx"].shape[-1])

                # 3. 3-way Pairformer blending in fp32 (PP + PL + LL)
                z_has_batch = z_od2.dim() == 4
                z_od2_2d = z_od2[0] if z_has_batch else z_od2
                assert z_od2_2d.shape == (n_tok, n_tok, 512)
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                    zo = z_od2_2d.float()
                    x_od2 = (zo - stat_od_a["mean"]) / stat_od_a["std"]
                    z_px_f = (z_px_raw.to(device=device, dtype=torch.float32) - stat_px["mean"]) / stat_px["std"]
                    x_px = pm_px(z_px_f.reshape(-1, 128)).reshape(n_tok, n_tok, 512)
                    z_b2_f = (z_b2_raw.to(device=device, dtype=torch.float32) - stat_b2["mean"]) / stat_b2["std"]
                    x_b2 = pm_b2(z_b2_f.reshape(-1, 128)).reshape(n_tok, n_tok, 512)
                    x_mix = alpha_od2 * x_od2 + alpha_px * x_px + alpha_b2 * x_b2
                    z_blend_2d = x_mix * stat_od_a["std"] + stat_od_a["mean"]
                    assert torch.isfinite(z_blend_2d).all()
                    z_blend = (z_blend_2d[None] if z_has_batch else z_blend_2d).to(dtype=z_od2.dtype)
                    del zo, z_px_f, z_b2_f, x_od2, x_px, x_b2, x_mix, z_blend_2d

                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    struct_feat, struct_s_inputs, struct_s, struct_z = model.expand_to_structural_tokens(
                        input_feature_dict=feat,
                        s_inputs=s_inputs,
                        s=s,
                        z=z_blend,
                        chunk_size=struct_chunk,
                    )
                    del s_inputs, s, z_od2, z_od2_2d, z_blend
                    diff_cache = model.prepare_diffusion_cache(input_feature_dict=struct_feat, z=struct_z)

                # 4. fp32 diffusion sampling (SDEdit or de novo) with Proj2610
                tail = tid.split("_")[-1]
                lig_num = int(tail) if tail.isdigit() else ii
                diff_seed = int(args.diff_seed_base) + lig_num * 100

                if args.mode == "sdedit":
                    assert x_anchor_np is not None
                    x_anc_gpu = torch.from_numpy(x_anchor_np).to(device=device, dtype=torch.float32)
                    x_k_gpu, step0, act_sig = run_sdedit_trajectories(
                        model=model,
                        struct_feat=struct_feat,
                        struct_s_inputs=struct_s_inputs,
                        struct_s=struct_s,
                        struct_z=struct_z,
                        diff_cache=diff_cache,
                        x_anchor_gpu=x_anc_gpu,
                        sigma_start=float(args.sigma),
                        n_sample=args.k_samples,
                        projector=projector,
                        seed=diff_seed,
                        n_step_full=args.n_step_full,
                        diff_chunk_size=args.diff_chunk,
                    )
                    del x_anc_gpu
                else:
                    x_k_gpu, step0, act_sig = run_denovo_trajectories(
                        model=model,
                        struct_feat=struct_feat,
                        struct_s_inputs=struct_s_inputs,
                        struct_s=struct_s,
                        struct_z=struct_z,
                        diff_cache=diff_cache,
                        n_sample=args.k_samples,
                        projector=projector,
                        seed=diff_seed,
                        n_step_full=args.n_step_full,
                        diff_chunk_size=args.diff_chunk,
                    )
                x_k_np = x_k_gpu.cpu().numpy()

                # 5. Cluster-L1avg [sigma_kde=0.75 A, r=1.50 A] + fallback candidates
                agg = build_cluster_l1avg_from_trajs(
                    x_k_np,
                    ca_gidx,
                    lig_gidx,
                    smi,
                    projector,
                    device,
                    sigma_kde=float(args.kde_sigma),
                    radius=float(args.cluster_radius),
                )
                pw_d = agg["D"]
                mean_pw = float(pw_d[np.triu_indices(args.k_samples, 1)].mean()) if args.k_samples > 1 else 0.0
                max_pw = float(pw_d[np.triu_indices(args.k_samples, 1)].max()) if args.k_samples > 1 else 0.0

                tdir = traj_root / tid
                tdir.mkdir(parents=True, exist_ok=True)
                for k in range(args.k_samples):
                    save_pose_bundle(
                        atom_array,
                        entity_poly_type,
                        x_k_np[k],
                        lig_gidx,
                        smi,
                        f"{tid}_k{k:02d}",
                        tdir / f"{tid}__k{k:02d}.cif",
                        None,
                        tdir / f"{tid}__k{k:02d}_heavy.sdf",
                    )
                np.savez_compressed(
                    tdir / f"{tid}__x_k{args.k_samples}.npz",
                    x_k=x_k_np.astype(np.float32),
                    pw_d=pw_d.astype(np.float32),
                )

                ldir = pose_dir / tid
                ldir.mkdir(parents=True, exist_ok=True)
                pose_paths: Dict[str, Dict[str, str]] = {}
                for tag, arr in (
                    ("cluster_l1avg", agg["x_cluster_l1avg"]),
                    ("kde_single", agg["x_kde_single"]),
                    ("l1avg_r250", agg["x_l1avg_r250"]),
                    ("medoid", agg["x_medoid"]),
                ):
                    c_p = ldir / f"{tid}__{tag}.cif"
                    p_p = ldir / f"{tid}__{tag}.pdb"
                    s_p = ldir / f"{tid}__{tag}_heavy.sdf"
                    save_pose_bundle(atom_array, entity_poly_type, arr, lig_gidx, smi, tid, c_p, p_p, s_p)
                    pose_paths[tag] = {"cif": str(c_p), "pdb": str(p_p), "sdf": str(s_p)}

                torch.cuda.synchronize(device)
                peak_vram_gib = torch.cuda.max_memory_allocated(0) / (1024**3)
                max_peak_vram = max(max_peak_vram, peak_vram_gib)
                wall_s = time.perf_counter() - t0

                done_rec = {
                    "target_id": tid,
                    "mode": args.mode,
                    "run_config_hash": ent["run_config_hash"],
                    "smiles": smi,
                    "n_heavy": n_l,
                    "weights": [alpha_od2, alpha_px, alpha_b2],
                    "sigma": float(args.sigma) if args.mode == "sdedit" else None,
                    "actual_sigma": round(float(act_sig), 5),
                    "step0": int(step0),
                    "n_steps_run": int(args.n_step_full - step0),
                    "k_samples": int(args.k_samples),
                    "kde_sigma": float(args.kde_sigma),
                    "cluster_radius": float(args.cluster_radius),
                    "kde_k": int(agg["kde_k"]),
                    "cl_members": list(agg["cl_members"]),
                    "n_cl_members": len(agg["cl_members"]),
                    "cl_pre_shift": round(float(agg["cl_pre_shift"]), 5),
                    "med_k": int(agg["med_k"]),
                    "r250_members": list(agg["r250_members"]),
                    "n_r250_members": len(agg["r250_members"]),
                    "mean_pwrmsd": round(mean_pw, 4),
                    "max_pwrmsd": round(max_pw, 4),
                    "anchor_pdb": ent.get("anchor_pdb"),
                    "poses": pose_paths,
                    "traj_dir": str(tdir),
                    "k4_audit": k4_aud,
                    "roundtrip_diag": rt_diag,
                    "peak_vram_gib": round(peak_vram_gib, 3),
                    "wall_s": round(wall_s, 2),
                    "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                dp = done_dir / f"{tid}.json"
                tmp_dp = dp.with_suffix(f".p{os.getpid()}.json.tmp")
                tmp_dp.write_text(json.dumps(done_rec, indent=2) + "\n")
                os.replace(tmp_dp, dp)

                del feat, struct_feat, struct_s_inputs, struct_s, struct_z, diff_cache
                del x_k_gpu, z_px_raw, z_b2_raw, px_dict, b2_dict
                gc.collect()
                torch.cuda.empty_cache()

                print(
                    f"  [{ii:3d}/{len(todo)}] {tid:20s} | kde=k{agg['kde_k']:02d} "
                    f"(n_cl={len(agg['cl_members']):2d}/{args.k_samples}, shift={agg['cl_pre_shift']:.3f}A) | "
                    f"pw={mean_pw:.3f}A | wall={wall_s:.1f}s VRAM={peak_vram_gib:.2f}GiB",
                    flush=True,
                )
    finally:
        del model, pm_px, pm_b2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(tpl_cache, ignore_errors=True)

    tot_wall = time.perf_counter() - t_run0
    print(
        f"\n[DONE] {len(todo)} targets completed | max_peak_vram={max_peak_vram:.2f} GiB | "
        f"wall={tot_wall:.1f}s ({tot_wall / 60:.2f}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
