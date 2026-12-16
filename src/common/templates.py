#!/usr/bin/env python3
"""Template conditioning, anchor coordinate mapping, and ensemble selection helpers
for OpenDDE v2 and coupled low-sigma SDEdit refinement.

Core invariants enforced:
  1. Single-chain protein templates only (``inter_AB == 0``, zero ligand template
     leakage, ``_zero_center_positions=False`` so crystal NS2B-NS3 separation is
     preserved, and ``max_template_date="2025-06-30"`` with ``fetch_remote=False``).
  2. Semi-global sequence alignment (``Bio.Align.PairwiseAligner`` with zero end-gap
     penalties) for residue mapping onto the canonical 214-residue Zika NS2B-NS3 construct.
  3. Non-tautological float32 round-trip verification and detached-atom checks
     (``<= 2.0 A``) when mapping PDB anchors into OpenDDE atom tensors.
  4. Symmetry-aware ligand RMSD medoid, L1-average, and KDE Cluster-L1-average
     selection followed by Proj2610 validity projection.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import types
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
import torch
from Bio.Align import PairwiseAligner
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D

from .config import REPO_ROOT
from .proj2610 import Proj2610Config, ProtenixProjector2610

RDLogger.DisableLog("rdApp.*")

MAX_TEMPLATE_DATE = "2025-06-30"
ZIKA_NS2B_SEQ = "SMGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEE"
ZIKA_NS3_SEQ = (
    "MKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAW"
    "DGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGK"
    "REEETPVE"
)

DEFAULT_MSA_DIR = REPO_ROOT / "data" / "msa" / "protenix_opendde"
ZIKA_NS2B_PAIR_A3M = str(DEFAULT_MSA_DIR / "1" / "pairing.a3m")
ZIKA_NS2B_NONPAIR_A3M = str(DEFAULT_MSA_DIR / "1" / "non_pairing.a3m")
ZIKA_NS3_PAIR_A3M = str(DEFAULT_MSA_DIR / "0" / "pairing.a3m")
ZIKA_NS3_NONPAIR_A3M = str(DEFAULT_MSA_DIR / "0" / "non_pairing.a3m")

DETACHED_CUTOFF_A = 2.0
KDE_SIGMA_DEFAULT = 0.75
CLUSTER_RADIUS_DEFAULT = 1.50
L1AVG_RADIUS_DEFAULT = 2.50

_ORIG_GEOM_MASK_FN: Any = None


def _get_opendde_orig_geom_mask() -> Any:
    global _ORIG_GEOM_MASK_FN
    from opendde.model.modules import pairformer as opendde_pairformer

    if _ORIG_GEOM_MASK_FN is None:
        _ORIG_GEOM_MASK_FN = opendde_pairformer._get_template_geometry_mask
    return _ORIG_GEOM_MASK_FN


# ---------------------------------------------------------------- hashing & seeds


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_run_config_hash(cfg: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a JSON-serializable run configuration dict."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def paired_diff_seed(cohort: str, tid: str, sigma: float) -> int:
    """Deterministic target-keyed diffusion seed shared across paired runs."""
    digest = hashlib.sha256(f"paired_sdedit_v1|{cohort}|{tid}|{sigma:.3f}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def is_completed_with_hash(done_path: Path, expected_hash: str, min_poses: int = 12) -> bool:
    """Check whether a target completion receipt matches ``expected_hash`` and has all outputs."""
    if not done_path.is_file():
        return False
    try:
        meta = json.loads(done_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("run_config_hash") != expected_hash:
        return False
    poses = meta.get("poses", [])
    if len(poses) < min_poses:
        return False
    for p in poses:
        for k in ("cif", "pdb", "sdf"):
            fp = Path(p[k])
            if (not fp.is_file()) or fp.stat().st_size == 0:
                return False
    return True


# ---------------------------------------------------------------- OpenDDE template patches


def install_single_chain_template_patches() -> None:
    """Allow local protein-only crystal templates without sequence/date prefilter rejection.

    Never patches ``_get_template_geometry_mask`` — enforces single-chain protein templates only.
    """
    from opendde.data.template import template_parser, template_utils
    from opendde.model.modules import pairformer as opendde_pairformer

    orig_fn = _get_opendde_orig_geom_mask()
    assert opendde_pairformer._get_template_geometry_mask is orig_fn, (
        "Invariant violation: _get_template_geometry_mask was modified; "
        "inter-chain template unmasking is forbidden."
    )

    template_utils.TemplateHitFilter.prefilter = (
        lambda self, q, h, d: template_utils.PrefilterResult(True)
    )

    def _flex_pdb_id_and_chain(hit: Any) -> Tuple[str, str]:
        m = re.match(r"([a-zA-Z\d]{4,16})_([a-zA-Z0-9.]+)", hit.name)
        if not m:
            raise ValueError(f"Invalid hit name format: {hit.name}")
        return m.group(1).lower(), m.group(2)

    template_parser.get_pdb_id_and_chain = _flex_pdb_id_and_chain
    template_utils.get_pdb_id_and_chain = _flex_pdb_id_and_chain


def configure_k4_templates(
    configs: Any,
    templates_dir: str | Path,
    rel_dates_path: str | Path,
    tpl_cache_dir: str | Path,
    *,
    kalign_bin: str | Path | None = None,
    enable_tfg: bool = False,
) -> None:
    """Configure OpenDDE for local single-chain K<=4 protein templates with ``fetch_remote=False``."""
    assert Path(templates_dir).is_dir(), f"Missing templates_dir: {templates_dir}"
    assert Path(rel_dates_path).is_file(), f"Missing release dates file: {rel_dates_path}"
    os.makedirs(str(tpl_cache_dir), exist_ok=True)

    configs.use_template = True
    configs.data.template.enable_prot_template = True
    configs.data.template.fetch_remote = False
    configs.data.template.prot_template_mmcif_dir = str(templates_dir)
    configs.data.template.prot_template_cache_dir = str(tpl_cache_dir)
    configs.data.template.release_dates_path = str(rel_dates_path)
    if kalign_bin is not None:
        assert Path(kalign_bin).exists() and os.access(str(kalign_bin), os.X_OK), (
            f"Missing executable kalign binary: {kalign_bin}"
        )
        configs.data.template.kalign_binary_path = str(kalign_bin)

    g = configs.sample_diffusion.guidance
    if isinstance(g, dict):
        g["enable"] = bool(enable_tfg)
        if enable_tfg and isinstance(g.get("rigid"), dict):
            g["rigid"]["contact"] = "off"
    else:
        g.enable = bool(enable_tfg)
        if enable_tfg and hasattr(g, "rigid"):
            g.rigid.contact = "off"


def enable_same_seq_k4_templates(featurizer: Any) -> None:
    """Allow K=4 distinct crystal templates sharing identical Zika NS2B/NS3 sequence
    by deduplicating hits on ``hit.name`` instead of amino-acid sequence.
    """
    from opendde.data.template.template_parser import TemplateSearchResult

    otf = featurizer.online_template_featurizer

    def _get_templates_by_hit_name(
        self: Any,
        sequence_uid: Any,
        query_sequence: str,
        hits: list[Any],
        max_template_date: Any = None,
    ) -> Tuple[Any, dict[str, Any]]:
        cutoff = self._max_template_date
        if max_template_date:
            cutoff = (
                datetime.strptime(max_template_date, "%Y-%m-%d")
                if isinstance(max_template_date, str)
                else max_template_date
            )
        valid_hits, errors, warnings = [], [], []
        for hit in hits:
            res = self._hit_filter.prefilter(query_sequence, hit, cutoff)
            if res.valid:
                valid_hits.append(hit)
            if res.error:
                errors.append(res.error)
            if res.warning:
                warnings.append(res.warning)

        deduped, seen_names = [], set()
        for hit in valid_hits:
            if hit.name not in seen_names:
                deduped.append(hit)
                seen_names.add(hit.name)

        max_to_collect = self._max_hits if self._max_hits is not None else 4
        features, final_hits = [], []
        last_track: dict[str, Any] = {}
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
                warnings.append(res.warning)
            if res.features:
                features.append(res.features)
                final_hits.append(res.hit)
        return TemplateSearchResult(features, final_hits, errors, warnings), last_track

    otf.get_templates = types.MethodType(_get_templates_by_hit_name, otf)


def build_holotpl_featurizer(
    configs: Any,
    *,
    max_template_date: str = MAX_TEMPLATE_DATE,
) -> Any:
    """Construct OpenDDE ``InferenceFeaturizer`` and enforce single-chain template invariants."""
    from opendde.data.inference.featurizer import InferenceFeaturizer

    assert configs.use_template is True
    assert configs.data.template.fetch_remote is False

    featurizer = InferenceFeaturizer(configs)
    otf = getattr(featurizer, "online_template_featurizer", None)
    assert otf is not None, "InferenceFeaturizer.online_template_featurizer is None"

    expected_dt = datetime.strptime(max_template_date, "%Y-%m-%d")
    otf._max_template_date = expected_dt
    otf._zero_center_positions = False
    assert hasattr(otf, "_hit_processor") and otf._hit_processor is not None, (
        "online_template_featurizer._hit_processor is missing"
    )
    otf._hit_processor._zero_center_positions = False

    assert otf._max_template_date == expected_dt
    assert otf._zero_center_positions is False
    assert otf._hit_processor._zero_center_positions is False
    assert getattr(otf, "_fetch_remote", False) is False
    return featurizer


def build_opendde_job(
    lbl: str,
    ns2b_a3m: str | Path,
    ns3_a3m: str | Path,
    blind_sdf: str | Path,
    *,
    use_msa: bool = True,
    msa_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Construct an OpenDDE NS2B-NS3-ligand job dictionary with single-chain templates."""
    assert Path(ns2b_a3m).is_file(), f"Missing ns2b_a3m: {ns2b_a3m}"
    assert Path(ns3_a3m).is_file(), f"Missing ns3_a3m: {ns3_a3m}"
    assert Path(blind_sdf).is_file(), f"Missing blind_sdf: {blind_sdf}"

    base_msa = Path(msa_dir) if msa_dir is not None else DEFAULT_MSA_DIR
    ns2b_entry: Dict[str, Any] = {
        "id": ["A"],
        "sequence": ZIKA_NS2B_SEQ,
        "count": 1,
        "templatesPath": str(ns2b_a3m),
    }
    ns3_entry: Dict[str, Any] = {
        "id": ["B"],
        "sequence": ZIKA_NS3_SEQ,
        "count": 1,
        "templatesPath": str(ns3_a3m),
    }
    if use_msa:
        ns2b_entry["pairedMsaPath"] = str(base_msa / "1" / "pairing.a3m")
        ns2b_entry["unpairedMsaPath"] = str(base_msa / "1" / "non_pairing.a3m")
        ns3_entry["pairedMsaPath"] = str(base_msa / "0" / "pairing.a3m")
        ns3_entry["unpairedMsaPath"] = str(base_msa / "0" / "non_pairing.a3m")

    return {
        "name": lbl,
        "covalent_bonds": [],
        "sequences": [
            {"proteinChain": ns2b_entry},
            {"proteinChain": ns3_entry},
            {
                "ligand": {
                    "id": ["L"],
                    "ligand": f"FILE_{blind_sdf}",
                    "count": 1,
                }
            },
        ],
    }


def assert_single_chain_template_invariants(
    lbl: str,
    feat_dict: Dict[str, Any],
    tpl_pdb: str,
) -> Dict[str, Any]:
    """Audit populated single-chain protein template tensors and assert zero inter-chain leakage."""
    from opendde.model.modules import pairformer as opendde_pairformer

    orig_fn = _get_opendde_orig_geom_mask()
    assert opendde_pairformer._get_template_geometry_mask is orig_fn, (
        f"{lbl}: _get_template_geometry_mask was modified"
    )

    asym = feat_dict["asym_id"]
    mask_A = asym == 0
    mask_B = asym == 1
    mask_L = asym == 2

    pb0 = feat_dict["template_pseudo_beta_mask"][0]
    dg0 = feat_dict["template_distogram"][0]
    uv0 = feat_dict["template_unit_vector"][0]
    bb0 = feat_dict["template_backbone_frame_mask"][0]

    pb_diag_A = int(pb0.diagonal()[mask_A].sum().item())
    pb_diag_B = int(pb0.diagonal()[mask_B].sum().item())
    pb_diag_L = int(pb0.diagonal()[mask_L].sum().item())
    dg_lig = int((dg0[mask_L] != 0).sum().item() + (dg0[:, mask_L] != 0).sum().item())

    assert pb_diag_A >= 25, f"{lbl} ({tpl_pdb}): NS2B template too sparse ({pb_diag_A})"
    assert pb_diag_B >= 120, f"{lbl} ({tpl_pdb}): NS3 template too sparse ({pb_diag_B})"
    assert pb_diag_L == 0 and dg_lig == 0, (
        f"{lbl} ({tpl_pdb}): ligand template leakage (pb_diag_L={pb_diag_L}, dg_lig={dg_lig})"
    )

    n_slots = int(feat_dict["template_aatype"].shape[0])
    for tid in range(n_slots):
        gm = opendde_pairformer._get_template_geometry_mask(feat_dict, tid, torch.float32)
        inter_ab = int(gm[mask_A][:, mask_B].sum().item())
        inter_ba = int(gm[mask_B][:, mask_A].sum().item())
        inter_al = int(gm[mask_A][:, mask_L].sum().item())
        inter_bl = int(gm[mask_B][:, mask_L].sum().item())
        assert inter_ab == 0 and inter_ba == 0 and inter_al == 0 and inter_bl == 0, (
            f"{lbl} ({tpl_pdb}) slot {tid}: forbidden inter-chain template pairs "
            f"(AB={inter_ab}, BA={inter_ba}, AL={inter_al}, BL={inter_bl})"
        )

    gmask0 = opendde_pairformer._get_template_geometry_mask(feat_dict, 0, torch.float32)
    intra_A = int((pb0[mask_A][:, mask_A] * gmask0[mask_A][:, mask_A]).sum().item())
    intra_B = int((pb0[mask_B][:, mask_B] * gmask0[mask_B][:, mask_B]).sum().item())
    assert intra_A > 0 and intra_B > 0, (
        f"{lbl} ({tpl_pdb}): empty intra-chain template masks (A={intra_A}, B={intra_B})"
    )

    ab_cent_dist = None
    if "template_atom_positions" in feat_dict and "template_atom_mask" in feat_dict:
        pos = feat_dict["template_atom_positions"][0].detach().cpu().float().numpy()
        msk = feat_dict["template_atom_mask"][0].detach().cpu().float().numpy()
        mA = mask_A.detach().cpu().numpy()
        mB = mask_B.detach().cpu().numpy()
        ca_A = pos[mA, 1][msk[mA, 1] > 0.5]
        ca_B = pos[mB, 1][msk[mB, 1] > 0.5]
        assert len(ca_A) >= 25 and len(ca_B) >= 120
        ab_cent_dist = float(np.linalg.norm(ca_A.mean(axis=0) - ca_B.mean(axis=0)))
        assert ab_cent_dist > 3.0, (
            f"{lbl} ({tpl_pdb}): ab_cent_dist={ab_cent_dist:.3f} A <= 3.0 A"
        )

    dg_intra_nz = int(((dg0 * gmask0[..., None]) != 0).sum().item())
    uv_intra_nz = int(((uv0 * gmask0[..., None]) != 0).sum().item())
    bb_intra_nz = int(((bb0 * gmask0) > 0.5).sum().item())
    assert dg_intra_nz > 0 and uv_intra_nz > 0 and bb_intra_nz > 0

    return {
        "tpl_pdb": tpl_pdb,
        "pb_diag_A": pb_diag_A,
        "pb_diag_B": pb_diag_B,
        "pb_diag_L": pb_diag_L,
        "gmask0_inter_AB": 0,
        "gmask0_intra_A_pb": intra_A,
        "gmask0_intra_B_pb": intra_B,
        "ab_cent_dist_A": round(ab_cent_dist, 4) if ab_cent_dist is not None else None,
        "dg_intra_nz": dg_intra_nz,
        "uv_intra_nz": uv_intra_nz,
    }


def apply_template_slice_and_audit(
    lbl: str,
    feat_dict: Dict[str, Any],
    expected_templates: List[str],
    slice_k: int,
) -> Dict[str, Any]:
    """Slice template tensors to ``slice_k`` (1 or 4) and verify single-chain invariants."""
    from opendde.model.modules import pairformer as opendde_pairformer

    orig_fn = _get_opendde_orig_geom_mask()
    assert opendde_pairformer._get_template_geometry_mask is orig_fn, (
        f"{lbl}: _get_template_geometry_mask was modified"
    )
    n_expected = len(expected_templates)
    assert slice_k in (1, 4), f"{lbl}: unsupported slice_k={slice_k}"
    if slice_k == 1:
        assert n_expected == 1, f"{lbl}: slice_k=1 requires 1 template, got {expected_templates}"
        for k in list(feat_dict.keys()):
            if k.startswith("template_") and isinstance(feat_dict[k], torch.Tensor) and feat_dict[k].ndim >= 2:
                feat_dict[k] = feat_dict[k][:1].contiguous()

    asym = feat_dict["asym_id"]
    mA, mB, mL = (asym == 0), (asym == 1), (asym == 2)
    n_slots = int(feat_dict["template_aatype"].shape[0])
    assert n_slots == slice_k, f"{lbl}: expected {slice_k} template slots, got {n_slots}"

    pb_a_slots, pb_b_slots = [], []
    for tid in range(n_slots):
        pb = feat_dict["template_pseudo_beta_mask"][tid]
        pb_a = int(pb.diagonal()[mA].sum().item())
        pb_b = int(pb.diagonal()[mB].sum().item())
        pb_l = int(pb.diagonal()[mL].sum().item())
        assert pb_l == 0, f"{lbl} slot {tid}: ligand template leakage pb_l={pb_l}"
        if tid < n_expected:
            assert pb_a >= 25 and pb_b >= 110, (
                f"{lbl} slot {tid} ({expected_templates[tid]}): sparse template pb_a={pb_a}, pb_b={pb_b}"
            )
        else:
            assert pb_a == 0 and pb_b == 0, f"{lbl} slot {tid}: expected empty slot, got A={pb_a}, B={pb_b}"

        gm = opendde_pairformer._get_template_geometry_mask(feat_dict, tid, torch.float32)
        inter_ab = int(gm[mA][:, mB].sum().item())
        inter_ba = int(gm[mB][:, mA].sum().item())
        inter_al = int(gm[mA][:, mL].sum().item())
        inter_bl = int(gm[mB][:, mL].sum().item())
        assert inter_ab == 0 and inter_ba == 0 and inter_al == 0 and inter_bl == 0, (
            f"{lbl} slot {tid}: forbidden inter-chain template leak"
        )
        pb_a_slots.append(pb_a)
        pb_b_slots.append(pb_b)

    ab_cent_dist = None
    if "template_atom_positions" in feat_dict and "template_atom_mask" in feat_dict:
        pos = feat_dict["template_atom_positions"][0].detach().cpu().float().numpy()
        msk = feat_dict["template_atom_mask"][0].detach().cpu().float().numpy()
        ca_A = pos[mA.numpy(), 1][msk[mA.numpy(), 1] > 0.5]
        ca_B = pos[mB.numpy(), 1][msk[mB.numpy(), 1] > 0.5]
        ab_cent_dist = float(np.linalg.norm(ca_A.mean(axis=0) - ca_B.mean(axis=0)))
        assert ab_cent_dist > 3.0, f"{lbl}: ab_cent_dist={ab_cent_dist:.3f} A <= 3.0 A"

    return {
        "templates": list(expected_templates),
        "slice_k": slice_k,
        "n_slots": n_slots,
        "n_active_slots": n_expected,
        "pb_a_slots": pb_a_slots,
        "pb_b_slots": pb_b_slots,
        "inter_ab": 0,
        "ab_cent_dist_A": round(ab_cent_dist, 4) if ab_cent_dist is not None else None,
    }


# ---------------------------------------------------------------- alignment & geometry


def _make_semiglobal_aligner() -> PairwiseAligner:
    aln = PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 2.0
    aln.mismatch_score = -4.0
    if hasattr(aln, "open_internal_gap_score"):
        aln.open_internal_gap_score = -10.0
        aln.extend_internal_gap_score = -1.0
        aln.open_end_gap_score = 0.0
        aln.extend_end_gap_score = 0.0
    else:
        aln.internal_open_gap_score = -10.0
        aln.internal_extend_gap_score = -1.0
        aln.end_open_gap_score = 0.0
        aln.end_extend_gap_score = 0.0
    return aln


_ALIGNER = _make_semiglobal_aligner()


def align_poly_to_canonical_semiglobal(poly: List[Any], canon_seq: str) -> Dict[int, int]:
    """Map observed polymer residue indices to canonical sequence indices via semi-global alignment."""
    obs_seq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code.upper() for r in poly)
    if obs_seq == canon_seq:
        return {i: i for i in range(len(poly))}
    best = _ALIGNER.align(obs_seq, canon_seq)[0]
    out: Dict[int, int] = {}
    for (os_, oe_), (cs_, ce_) in zip(*best.aligned):
        assert (oe_ - os_) == (ce_ - cs_)
        for k in range(oe_ - os_):
            oi, ci = int(os_ + k), int(cs_ + k)
            if obs_seq[oi] == canon_seq[ci]:
                out[oi] = ci
    return out


def find_detached_atoms_in_residue(
    res: gemmi.Residue,
    cutoff_a: float = DETACHED_CUTOFF_A,
) -> List[Tuple[str, float]]:
    """Return any heavy atoms whose nearest intra-residue heavy-atom neighbor exceeds ``cutoff_a``."""
    atoms = [
        (a.name.strip(), np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64))
        for a in res
        if not a.is_hydrogen()
    ]
    if len(atoms) < 2:
        return []
    coords = np.stack([p for _, p in atoms], axis=0)
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    md = dmat.min(axis=1)
    return [(atoms[i][0], float(md[i])) for i in range(len(atoms)) if float(md[i]) > cutoff_a]


def audit_structure_detached(
    st: gemmi.Structure,
    cutoff_a: float = DETACHED_CUTOFF_A,
) -> List[str]:
    """Audit all amino-acid residues in a structure for detached heavy atoms."""
    hits = []
    for ch in st[0]:
        for res in ch:
            if not gemmi.find_tabulated_residue(res.name).is_amino_acid():
                continue
            for an, d in find_detached_atoms_in_residue(res, cutoff_a):
                hits.append(f"{ch.name}:{res.seqid.num}:{res.name}:{an}({d:.2f}A)")
    return hits


def kabsch_np(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Proper rigid alignment ``(R, t)`` minimizing ``||P @ R.T + t - Q||_F``."""
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    cP, cQ = P64.mean(0), Q64.mean(0)
    H = (P64 - cP).T @ (Q64 - cQ)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R, cQ - cP @ R.T


def load_sanitized_ref214_atoms(cif_path: str | Path) -> Dict[Tuple[str, int, str], np.ndarray]:
    """Load heavy-atom coordinates from a sanitized canonical 214-residue receptor CIF/PDB."""
    st = gemmi.read_structure(str(cif_path))
    st.remove_alternative_conformations()
    det = audit_structure_detached(st)
    assert not det, f"Reference {cif_path} has detached atoms: {det}"
    out: Dict[Tuple[str, int, str], np.ndarray] = {}
    for ch_key in ("A", "B"):
        poly = [r for r in st[0][ch_key] if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        for ri0, res in enumerate(poly):
            for a in res:
                if not a.is_hydrogen():
                    out[(ch_key, ri0, a.name.strip())] = np.array(
                        [a.pos.x, a.pos.y, a.pos.z], dtype=np.float64
                    )
    return out


def extract_lig_from_pdb(pdb_path: str | Path, smiles: str) -> Tuple[Chem.Mol, np.ndarray]:
    """Extract ligand coordinates from a PDB file matched onto the canonical SMILES atom order."""
    pdb_text = Path(pdb_path).read_text(encoding="utf-8")
    het_lines = [ln for ln in pdb_text.splitlines() if ln.startswith(("HETATM", "CONECT"))]
    pdb_mol = Chem.MolFromPDBBlock("\n".join(het_lines) + "\nEND\n", removeHs=True, sanitize=False)
    ref = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    assert pdb_mol is not None and ref is not None
    assert pdb_mol.GetNumAtoms() == ref.GetNumAtoms(), (
        f"Atom count mismatch on {pdb_path}: pdb={pdb_mol.GetNumAtoms()} vs smi={ref.GetNumAtoms()}"
    )
    match = pdb_mol.GetSubstructMatch(ref)
    if not match or len(match) != ref.GetNumAtoms():
        q, t = Chem.RWMol(ref), Chem.RWMol(pdb_mol)
        for z in (q, t):
            for b in z.GetBonds():
                b.SetBondType(Chem.BondType.UNSPECIFIED)
                b.SetIsAromatic(False)
            for a in z.GetAtoms():
                a.SetFormalCharge(0)
                a.SetIsAromatic(False)
                a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        match = t.GetSubstructMatch(q)
    assert match and len(match) == ref.GetNumAtoms(), f"PDB->SMILES match failed on {pdb_path}"
    conf = pdb_mol.GetConformer()
    xyz = np.array(
        [
            [conf.GetAtomPosition(int(i)).x, conf.GetAtomPosition(int(i)).y, conf.GetAtomPosition(int(i)).z]
            for i in match
        ],
        dtype=np.float64,
    )
    mol = Chem.Mol(ref)
    mol.RemoveAllConformers()
    c = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        c.SetAtomPosition(i, Point3D(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
    mol.AddConformer(c, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    return mol, xyz


def _impute_second_carboxylate_oxygen(
    ca: np.ndarray,
    c: np.ndarray,
    o_known: np.ndarray,
    bond_len: float = 1.25,
) -> np.ndarray:
    v1 = c - ca
    v1 = v1 / max(float(np.linalg.norm(v1)), 1e-8)
    v2 = o_known - c
    v2 = v2 / max(float(np.linalg.norm(v2)), 1e-8)
    d = v1 - v2
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(v1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(v1, ref)
        perp = perp / max(float(np.linalg.norm(perp)), 1e-8)
        d = 0.5 * v1 + (np.sqrt(3.0) / 2.0) * perp
    else:
        d = d / n
    return c + bond_len * d


def map_sanitized_anchor_to_opendde_and_verify(
    anchor_pdb: str | Path,
    smiles: str,
    fm: Dict[str, torch.Tensor],
    lig_label: str,
    ref214_atoms: Dict[Tuple[str, int, str], np.ndarray],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Map a sanitized canonical PDB into an OpenDDE ``(N_atom, 3)`` float32 array with round-trip checks."""
    st = gemmi.read_structure(str(anchor_pdb))
    st.remove_alternative_conformations()
    raw_det = audit_structure_detached(st)
    assert not raw_det, f"{lig_label}: input anchor {anchor_pdb} has detached atoms: {raw_det}"

    ch_map: Dict[str, List[Any]] = {}
    for ch in st[0]:
        poly = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if len(poly) >= 20:
            ch_map["A" if len(poly) < 80 else "B"] = poly
    assert "A" in ch_map and "B" in ch_map, f"{lig_label}: missing A/B chains in {anchor_pdb}"

    o2c_a = align_poly_to_canonical_semiglobal(ch_map["A"], ZIKA_NS2B_SEQ)
    o2c_b = align_poly_to_canonical_semiglobal(ch_map["B"], ZIKA_NS3_SEQ)
    assert len(o2c_a) >= 35 and len(o2c_b) >= 145, (
        f"{lig_label}: bad semi-global alignment A={len(o2c_a)}, B={len(o2c_b)}"
    )

    atom_xyz: Dict[Tuple[str, int, str], np.ndarray] = {}
    for ch_key, poly, o2c in (("A", ch_map["A"], o2c_a), ("B", ch_map["B"], o2c_b)):
        for o_i, res in enumerate(poly):
            if o_i not in o2c:
                continue
            ri0 = o2c[o_i]
            for a in res:
                if not a.is_hydrogen():
                    atom_xyz[(ch_key, ri0, a.name.strip())] = np.array(
                        [a.pos.x, a.pos.y, a.pos.z], dtype=np.float64
                    )

    sup_ref214: Optional[Dict[Tuple[str, int, str], np.ndarray]] = None

    def _get_sup_ref214() -> Dict[Tuple[str, int, str], np.ndarray]:
        nonlocal sup_ref214
        if sup_ref214 is None:
            P, Q = [], []
            for k, p_ref in ref214_atoms.items():
                if k[2] == "CA" and k in atom_xyz:
                    P.append(p_ref)
                    Q.append(atom_xyz[k])
            assert len(P) >= 150, f"{lig_label}: too few common CAs ({len(P)})"
            R, t = kabsch_np(np.stack(P), np.stack(Q))
            sup_ref214 = {k: (v @ R.T + t) for k, v in ref214_atoms.items()}
        return sup_ref214

    n_atom = int(fm["atom_to_token_idx"].shape[0])
    a2t = fm["atom_to_token_idx"].numpy()
    asym_tok = fm["asym_id"].numpy()
    res_tok = fm["residue_index"].numpy()
    is_prot = fm["is_protein"].numpy().astype(bool)
    is_lig = fm["is_ligand"].numpy().astype(bool)
    chars = fm["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
    elems = (fm["ref_element"].argmax(-1).numpy() + 1).astype(np.int64)

    coords_f64 = np.zeros((n_atom, 3), dtype=np.float64)
    n_prot_direct = 0
    n_prot_imputed = 0
    prot_res_atoms: Dict[Tuple[str, int], List[int]] = defaultdict(list)

    prot_ri_base = int(res_tok[a2t[is_prot]].min())
    for ai in np.where(is_prot)[0]:
        ti = int(a2t[ai])
        ch_key = "A" if int(asym_tok[ti]) == 0 else "B"
        ri0 = int(res_tok[ti]) - prot_ri_base
        an = anames[ai]
        key = (ch_key, ri0, an)
        prot_res_atoms[(ch_key, ri0)].append(int(ai))
        if key in atom_xyz:
            coords_f64[ai] = atom_xyz[key]
            n_prot_direct += 1
        elif an == "OXT" and all((ch_key, ri0, x) in atom_xyz for x in ("CA", "C", "O")):
            coords_f64[ai] = _impute_second_carboxylate_oxygen(
                atom_xyz[(ch_key, ri0, "CA")],
                atom_xyz[(ch_key, ri0, "C")],
                atom_xyz[(ch_key, ri0, "O")],
            )
            n_prot_imputed += 1
        elif an == "O" and all((ch_key, ri0, x) in atom_xyz for x in ("CA", "C", "OXT")):
            coords_f64[ai] = _impute_second_carboxylate_oxygen(
                atom_xyz[(ch_key, ri0, "CA")],
                atom_xyz[(ch_key, ri0, "C")],
                atom_xyz[(ch_key, ri0, "OXT")],
            )
            n_prot_imputed += 1
        else:
            if all((ch_key, ri0, bb) in atom_xyz and (ch_key, ri0, bb) in ref214_atoms for bb in ("N", "CA", "C")):
                P_bb = np.stack([ref214_atoms[(ch_key, ri0, bb)] for bb in ("N", "CA", "C")])
                Q_bb = np.stack([atom_xyz[(ch_key, ri0, bb)] for bb in ("N", "CA", "C")])
                R_loc, t_loc = kabsch_np(P_bb, Q_bb)
                assert key in ref214_atoms, f"{lig_label}: missing {key} in reference receptor"
                coords_f64[ai] = ref214_atoms[key] @ R_loc.T + t_loc
            else:
                sr = _get_sup_ref214()
                assert key in sr, f"{lig_label}: missing protein atom {key} in reference receptor"
                coords_f64[ai] = sr[key]
            n_prot_imputed += 1

    lig_gidx = np.where(is_lig)[0]
    lig_mol, lig_xyz = extract_lig_from_pdb(anchor_pdb, smiles)
    assert len(lig_gidx) == lig_mol.GetNumAtoms(), (
        f"{lig_label}: fm lig atoms {len(lig_gidx)} != {lig_mol.GetNumAtoms()}"
    )

    mol_elems = np.array([a.GetAtomicNum() for a in lig_mol.GetAtoms()], dtype=np.int64)
    fm_lig_elems = elems[lig_gidx]
    if np.array_equal(mol_elems, fm_lig_elems):
        coords_f64[lig_gidx] = lig_xyz
        lig_map_mode = "direct_smiles_order"
        lig_order_map = list(range(len(lig_gidx)))
    else:
        ref_pos = fm["ref_pos"].numpy()[lig_gidx]
        d_ref = np.linalg.norm(ref_pos[:, None, :] - ref_pos[None, :, :], axis=-1)
        rw_fm = Chem.RWMol()
        for z in fm_lig_elems:
            rw_fm.AddAtom(Chem.Atom(int(z)))
        for i in range(len(lig_gidx)):
            for j in range(i + 1, len(lig_gidx)):
                if 0.4 < d_ref[i, j] < 1.95:
                    rw_fm.AddBond(i, j, Chem.BondType.SINGLE)
        q_mol = Chem.RWMol(lig_mol)
        for b in q_mol.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        for a in q_mol.GetAtoms():
            a.SetFormalCharge(0)
            a.SetIsAromatic(False)
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        m_idx = rw_fm.GetSubstructMatch(q_mol)
        assert m_idx and len(m_idx) == len(lig_gidx), f"{lig_label}: fm ligand graph match failed"
        for mol_i, fm_i in enumerate(m_idx):
            coords_f64[lig_gidx[fm_i]] = lig_xyz[mol_i]
        lig_map_mode = "graph_matched"
        lig_order_map = list(m_idx)

    coords_f32 = coords_f64.astype(np.float32)

    max_prot_intra_nn = 0.0
    n_mapped_detached = 0
    for (_ck, _ri0), aidxs in prot_res_atoms.items():
        if len(aidxs) < 2:
            continue
        sub_c = coords_f32[aidxs].astype(np.float64)
        dm = np.linalg.norm(sub_c[:, None, :] - sub_c[None, :, :], axis=-1)
        np.fill_diagonal(dm, np.inf)
        md = dm.min(axis=1)
        mx = float(md.max())
        if mx > max_prot_intra_nn:
            max_prot_intra_nn = mx
        if mx > DETACHED_CUTOFF_A:
            n_mapped_detached += int((md > DETACHED_CUTOFF_A).sum())
    assert n_mapped_detached == 0, (
        f"{lig_label}: mapped float32 coords have {n_mapped_detached} detached atoms "
        f"(max_nn={max_prot_intra_nn:.3f} A)"
    )

    mapped_lig = coords_f32[lig_gidx].astype(np.float64)
    mapped_in_mol_order = mapped_lig[lig_order_map]
    max_bl_err = 0.0
    for b in lig_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d_src = float(np.linalg.norm(lig_xyz[i] - lig_xyz[j]))
        d_map = float(np.linalg.norm(mapped_in_mol_order[i] - mapped_in_mol_order[j]))
        max_bl_err = max(max_bl_err, abs(d_src - d_map))
    lig_f32_err = float(np.sqrt(np.mean(np.sum((mapped_in_mol_order - lig_xyz) ** 2, axis=-1))))
    assert lig_f32_err < 1e-3 and max_bl_err < 1e-3, (
        f"{lig_label}: lig RT err={lig_f32_err:.6f}, bl_err={max_bl_err:.6f}"
    )

    prot_f32_max = 0.0
    for ai in np.where(is_prot)[0]:
        ti = int(a2t[ai])
        key = ("A" if int(asym_tok[ti]) == 0 else "B", int(res_tok[ti]) - prot_ri_base, anames[ai])
        if key in atom_xyz:
            prot_f32_max = max(
                prot_f32_max,
                float(np.linalg.norm(coords_f32[ai].astype(np.float64) - atom_xyz[key])),
            )
    assert prot_f32_max < 1e-3, f"{lig_label}: prot f32 RT err={prot_f32_max:.6f}"

    return coords_f32, {
        "n_atom": n_atom,
        "n_prot_direct": n_prot_direct,
        "n_prot_imputed": n_prot_imputed,
        "lig_map_mode": lig_map_mode,
        "prot_f32_max_err": round(prot_f32_max, 7),
        "lig_f32_rmsd": round(lig_f32_err, 7),
        "lig_bl_max_err": round(max_bl_err, 7),
        "max_prot_intra_nn": round(max_prot_intra_nn, 4),
        "n_mapped_detached": n_mapped_detached,
    }


# ---------------------------------------------------------------- projection & selection


def make_projector(
    smi: str,
    lig_gidx: np.ndarray,
    prot_gidx: np.ndarray,
    all_elems: np.ndarray,
    device: torch.device,
) -> ProtenixProjector2610:
    """Build a blind RDKit ETKDGv3 reference conformer and return a ``ProtenixProjector2610``."""
    ref_mol_2d = Chem.RemoveAllHs(Chem.MolFromSmiles(smi))
    mol_h = Chem.AddHs(ref_mol_2d)
    etk = AllChem.ETKDGv3()
    etk.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, etk) != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:
        pass
    ref_mol = Chem.RemoveAllHs(mol_h)
    return ProtenixProjector2610(
        lig_mol_hfree=ref_mol,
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
    kde_sigma: float = KDE_SIGMA_DEFAULT,
    cluster_radius: float = CLUSTER_RADIUS_DEFAULT,
    l1_radius: float = L1AVG_RADIUS_DEFAULT,
) -> Dict[str, Any]:
    """Compute symmetry-aware pairwise ligand RMSD matrix, medoid, L1avg, and Cluster-L1avg."""
    K = x_k_np.shape[0]
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    n_lig = ref_mol.GetNumAtoms()
    assert len(lig_gidx) == n_lig

    ref_ca = x_k_np[0, ca_gidx].astype(np.float64)
    ref_lig = x_k_np[0, lig_gidx].astype(np.float64)
    pmask = np.linalg.norm(ref_ca - ref_lig.mean(0), axis=1) <= 10.0
    if int(pmask.sum()) < 20:
        pmask = np.ones(len(ref_ca), dtype=bool)

    mols = []
    for k in range(K):
        ca_k = x_k_np[k, ca_gidx].astype(np.float64)
        lig_k = x_k_np[k, lig_gidx].astype(np.float64)
        R, t = kabsch_np(ca_k[pmask], ref_ca[pmask])
        al = lig_k @ R.T + t
        m = Chem.Mol(ref_mol)
        m.RemoveAllConformers()
        c = Chem.Conformer(n_lig)
        for i in range(n_lig):
            c.SetAtomPosition(i, Point3D(float(al[i, 0]), float(al[i, 1]), float(al[i, 2])))
        m.AddConformer(c, assignId=True)
        mols.append(m)

    D = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            d = float(rdMolAlign.CalcRMS(mols[i], mols[j]))
            D[i, j] = D[j, i] = d

    mean_d = D.mean(axis=1)
    med_k = int(np.argmin(mean_d))
    kde_scores = np.exp(-0.5 * (D / kde_sigma) ** 2).sum(axis=1)
    kde_k = int(max(range(K), key=lambda k: (round(float(kde_scores[k]), 8), -float(mean_d[k]))))

    syms = ref_mol.GetSubstructMatches(ref_mol, uniquify=False, maxMatches=256)
    sym_perms = [list(s) for s in syms if len(s) == n_lig] or [list(range(n_lig))]

    def _avg_cluster(anchor_k: int, radius: float) -> Tuple[np.ndarray, List[int]]:
        mems = [k for k in range(K) if D[anchor_k, k] <= radius]
        if not mems:
            mems = [anchor_k]
        if len(mems) == 1:
            return x_k_np[mems[0]].copy().astype(np.float32), mems
        anc_ca = x_k_np[anchor_k, ca_gidx].astype(np.float64)
        anc_lig = x_k_np[anchor_k, lig_gidx].astype(np.float64)
        pm = np.linalg.norm(anc_ca - anc_lig.mean(0), axis=1) <= 10.0
        if int(pm.sum()) < 20:
            pm = np.ones(len(anc_ca), dtype=bool)
        aligned = []
        for k in mems:
            R, t = kabsch_np(x_k_np[k, ca_gidx].astype(np.float64)[pm], anc_ca[pm])
            lk = x_k_np[k, lig_gidx].astype(np.float64) @ R.T + t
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
            x_t = torch.from_numpy(x_out).unsqueeze(0).to(device=device, dtype=torch.float32)
            x_proj = projector.project(x_t, final_step=True)[0].cpu().numpy().astype(np.float32)
        return x_proj, mems

    x_l1_np, l1_mems = _avg_cluster(med_k, l1_radius)
    x_cl1_np, cl1_mems = _avg_cluster(kde_k, cluster_radius)
    iu = np.triu_indices(K, 1)
    return {
        "D": D,
        "med_k": med_k,
        "kde_k": kde_k,
        "mean_pwrmsd": round(float(D[iu].mean()), 4),
        "max_pwrmsd": round(float(D[iu].max()), 4),
        "x_l1_np": x_l1_np,
        "l1_members": l1_mems,
        "x_cl1_np": x_cl1_np,
        "cl1_members": cl1_mems,
    }


def write_canonical_pose_trio(
    coords_np: np.ndarray,
    fm_cpu: Dict[str, torch.Tensor],
    lig_gidx: np.ndarray,
    smiles: str,
    name: str,
    out_stem: Path,
    tpl_st: gemmi.Structure,
    atom_array: Any = None,
    entity_poly_type: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Write canonical 3-chain (A/B/C) PDB + SDF + mmCIF from OpenDDE float32 coordinates."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    a2t = fm_cpu["atom_to_token_idx"].numpy()
    asym_tok = fm_cpu["asym_id"].numpy()
    res_tok = fm_cpu["residue_index"].numpy()
    is_prot = fm_cpu["is_protein"].numpy().astype(bool)
    chars = fm_cpu["ref_atom_name_chars"].argmax(-1).numpy()
    anames = ["".join(chr(int(c) + 32) for c in row if int(c) > 0).strip() for row in chars]
    prot_ri_base = int(res_tok[a2t[is_prot]].min())

    prot_xyz: Dict[Tuple[str, int, str], np.ndarray] = {}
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
            for a in res:
                key = (ck, ri0, a.name.strip())
                if key in prot_xyz:
                    p = prot_xyz[key]
                    a.pos = gemmi.Position(float(p[0]), float(p[1]), float(p[2]))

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
        ln
        for ln in st.make_pdb_string().splitlines()
        if not ln.startswith(("END", "MASTER", "CONECT"))
    ]
    max_serial = 0
    for ln in prot_lines:
        if ln.startswith(("ATOM  ", "HETATM", "TER   ")):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except Exception:
                pass
    elem_counts: Dict[str, int] = defaultdict(int)
    lig_serials: List[int] = []
    het_lines: List[str] = []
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
    tmp.write_text("\n".join(prot_lines + het_lines + conect_lines + ["END" + " " * 77]) + "\n", encoding="utf-8")
    os.replace(tmp, out_pdb)
    return {"cif": str(out_cif), "pdb": str(out_pdb), "sdf": str(out_sdf)}
