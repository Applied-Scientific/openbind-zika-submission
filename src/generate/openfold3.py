#!/usr/bin/env python3
"""OpenFold3 co-folding generator for Zika NS2B-NS3 complexes with strictly in-memory
runtime extensions (never modifies installed site-packages):
  1. Closed-form validity projection (`ProtenixProjector2610`) injected into
     `SampleDiffusion._sample_rollout` for low-noise tail steps (`c_tau <= proj_t_thresh`)
     and a final pass, using blind heavy-atom RDKit ETKDGv3 reference conformers.
  2. Trunk-reused two-regime diffusion sampling: half exploitation (`exploit_eta=1.5`)
     and half exploration (`explore_eta=1.1`) within a single batched rollout per seed.
  3. Optional multi-chain protein-protein template unmasking in
     `TemplatePairEmbedderAllAtom._embed_feats` so NS2B-NS3 inter-chain template
     distogram and unit-vector features are preserved, with runtime cross-chain audit.
  4. Canonical output conversion to `complex/`, `poses/*_heavy.sdf`,
     `receptors/*_receptor.pdb`, and `done/<target>.json` with full SDF readback checks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("CUEQ_DEFAULT_CONFIG", "1")
os.environ.setdefault("CUEQ_DISABLE_AOT_TUNING", "1")
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "2")

import gemmi
import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.common.proj2610 import Proj2610Config, ProtenixProjector2610

RDLogger.DisableLog("rdApp.*")

NS2B_SEQ_DEFAULT = "SMGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEE"
NS3_SEQ_DEFAULT = (
    "MKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAW"
    "DGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGK"
    "REEETPVE"
)


# ---------------------------------------------------------------------------
# Manifest, MSA pairing, and blind RDKit conformer helpers
# ---------------------------------------------------------------------------

def parse_a3m(path: Path) -> list[tuple[str, str]]:
    """Parse an A3M file into `(header, sequence)` tuples."""
    records: list[tuple[str, str]] = []
    hdr: str | None = None
    seq_parts: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(seq_parts)))
            hdr = line[1:]
            seq_parts = []
        else:
            seq_parts.append(line)
    if hdr is not None:
        records.append((hdr, "".join(seq_parts)))
    return records


def extract_acc_tax(hdr: str) -> tuple[str | None, str | None]:
    """Extract `(accession, taxid)` from UniRef-style A3M headers."""
    tok = hdr.split()[0].rstrip("/")
    match = re.match(r"^(?:UniRef\d+_)?([A-Za-z0-9]+)_(\d+)$", tok)
    if match:
        return match.group(1), match.group(2)
    return None, None


def prepare_openfold3_msas(
    msa_dir: Path,
    work_msa_dir: Path,
    ns2b_seq: str,
    ns3_seq: str,
    protein_chains: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Resolve or construct row-aligned main and paired A3Ms for OpenFold3."""
    pre_ns2b_main = msa_dir / "ns2b" / "colabfold_main.a3m"
    pre_ns2b_paired = msa_dir / "ns2b" / "colabfold_paired.a3m"
    pre_ns3_main = msa_dir / "ns3" / "colabfold_main.a3m"
    pre_ns3_paired = msa_dir / "ns3" / "colabfold_paired.a3m"
    if all(p.is_file() for p in (pre_ns2b_main, pre_ns2b_paired, pre_ns3_main, pre_ns3_paired)):
        return {
            "ns2b_main": pre_ns2b_main,
            "ns3_main": pre_ns3_main,
            "ns2b_paired": pre_ns2b_paired,
            "ns3_paired": pre_ns3_paired,
        }

    src_ns2b_unpaired = msa_dir / "ns2b" / "non_pairing.a3m"
    src_ns2b_paired = msa_dir / "ns2b" / "pairing.a3m"
    src_ns3_unpaired = msa_dir / "ns3" / "non_pairing.a3m"
    src_ns3_paired = msa_dir / "ns3" / "pairing.a3m"

    if protein_chains:
        by_name = {str(c.get("name", "")).upper(): c for c in protein_chains}
        if "NS2B" in by_name:
            if not src_ns2b_unpaired.is_file() and by_name["NS2B"].get("unpairedMsaPath"):
                src_ns2b_unpaired = Path(by_name["NS2B"]["unpairedMsaPath"])
            if not src_ns2b_paired.is_file() and by_name["NS2B"].get("pairedMsaPath"):
                src_ns2b_paired = Path(by_name["NS2B"]["pairedMsaPath"])
        if "NS3" in by_name:
            if not src_ns3_unpaired.is_file() and by_name["NS3"].get("unpairedMsaPath"):
                src_ns3_unpaired = Path(by_name["NS3"]["unpairedMsaPath"])
            if not src_ns3_paired.is_file() and by_name["NS3"].get("pairedMsaPath"):
                src_ns3_paired = Path(by_name["NS3"]["pairedMsaPath"])

    for req in (src_ns2b_unpaired, src_ns2b_paired, src_ns3_unpaired, src_ns3_paired):
        if not req.is_file():
            raise FileNotFoundError(f"Required MSA file not found: {req}")

    (work_msa_dir / "ns2b").mkdir(parents=True, exist_ok=True)
    (work_msa_dir / "ns3").mkdir(parents=True, exist_ok=True)

    ns2b_main = work_msa_dir / "ns2b" / "colabfold_main.a3m"
    ns3_main = work_msa_dir / "ns3" / "colabfold_main.a3m"
    ns2b_main.write_text(src_ns2b_unpaired.read_text(encoding="utf-8"), encoding="utf-8")
    ns3_main.write_text(src_ns3_unpaired.read_text(encoding="utf-8"), encoding="utf-8")

    rec_a = parse_a3m(src_ns2b_paired)
    rec_b = parse_a3m(src_ns3_paired)
    if not rec_a or not rec_b:
        raise ValueError("Empty paired A3M file encountered while preparing OpenFold3 MSAs")
    if rec_a[0][1] != ns2b_seq:
        raise ValueError(f"NS2B query sequence mismatch in {src_ns2b_paired}")
    if rec_b[0][1] != ns3_seq:
        raise ValueError(f"NS3 query sequence mismatch in {src_ns3_paired}")

    b_by_acc: dict[str, list[int]] = defaultdict(list)
    b_by_tax: dict[str, list[int]] = defaultdict(list)
    for idx, (hdr, _seq) in enumerate(rec_b[1:], start=1):
        acc, tax = extract_acc_tax(hdr)
        if acc:
            b_by_acc[acc].append(idx)
        if tax:
            b_by_tax[tax].append(idx)

    used_b: set[int] = set()
    paired_a: list[tuple[str, str]] = [rec_a[0]]
    paired_b: list[tuple[str, str]] = [rec_b[0]]
    n_exact_acc = 0
    n_tax_match = 0

    unmatched_a: list[tuple[int, str, str, str | None]] = []
    for idx, (hdr, seq) in enumerate(rec_a[1:], start=1):
        acc, tax = extract_acc_tax(hdr)
        matched_b_idx: int | None = None
        if acc and acc in b_by_acc:
            for bi in b_by_acc[acc]:
                if bi not in used_b:
                    matched_b_idx = bi
                    break
        if matched_b_idx is not None:
            used_b.add(matched_b_idx)
            paired_a.append((hdr, seq))
            paired_b.append(rec_b[matched_b_idx])
            n_exact_acc += 1
        else:
            unmatched_a.append((idx, hdr, seq, tax))

    for _idx, hdr, seq, tax in unmatched_a:
        if tax and tax in b_by_tax:
            for bi in b_by_tax[tax]:
                if bi not in used_b:
                    used_b.add(bi)
                    paired_a.append((hdr, seq))
                    paired_b.append(rec_b[bi])
                    n_tax_match += 1
                    break

    ns2b_paired = work_msa_dir / "ns2b" / "colabfold_paired.a3m"
    ns3_paired = work_msa_dir / "ns3" / "colabfold_paired.a3m"
    ns2b_paired.write_text("".join(f">{h}\n{s}\n" for h, s in paired_a), encoding="utf-8")
    ns3_paired.write_text("".join(f">{h}\n{s}\n" for h, s in paired_b), encoding="utf-8")

    print(
        f"[MSA] Built OpenFold3 MSAs -> {work_msa_dir} | "
        f"main: ns2b={len(parse_a3m(ns2b_main))}, ns3={len(parse_a3m(ns3_main))} | "
        f"paired={len(paired_a)} rows (exact_acc={n_exact_acc}, taxid={n_tax_match})",
        flush=True,
    )
    return {
        "ns2b_main": ns2b_main,
        "ns3_main": ns3_main,
        "ns2b_paired": ns2b_paired,
        "ns3_paired": ns3_paired,
    }


def build_rdkit_hfree_conformer(smiles: str, seed: int = 42) -> Chem.Mol:
    """Build a blind heavy-atom RDKit ETKDGv3 reference conformer from SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)
    cid = -1
    for attempt_seed in (seed, seed + 1, seed + 2, seed + 59, seed + 160, seed + 261):
        params = AllChem.ETKDGv3()
        params.randomSeed = int(attempt_seed)
        params.useSmallRingTorsions = True
        params.useMacrocycleTorsions = True
        params.maxIterations = 2000
        if attempt_seed >= seed + 59:
            params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid >= 0:
            break
    if cid < 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = True
        params.ignoreSmoothingFailures = True
        params.maxIterations = 5000
        cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        raise RuntimeError(f"ETKDGv3 conformer embedding failed for SMILES: {smiles}")
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
    except Exception:
        pass
    return Chem.RemoveHs(mol_h)


def load_manifest_records(
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load target records, protein chain definitions, and template metadata from manifest."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    protein_chains: list[dict[str, Any]] = []
    template_info: dict[str, Any] = {}
    records: list[dict[str, Any]] = []

    if isinstance(raw, list):
        records = list(raw)
    elif isinstance(raw, dict):
        protein_chains = list(raw.get("protein_chains", []))
        template_info = dict(raw.get("template_info", {}))
        if isinstance(raw.get("targets"), list):
            records = list(raw["targets"])
        else:
            for key, val in raw.items():
                if isinstance(val, dict) and "smiles" in val:
                    entry = dict(val)
                    entry.setdefault("name", key)
                    records.append(entry)
    else:
        raise ValueError(f"Unsupported manifest structure in {manifest_path}")

    normalized: list[dict[str, Any]] = []
    for rec in records:
        tid = str(rec.get("target_id") or rec.get("label") or rec["name"])
        item = dict(rec)
        item["target_id"] = tid
        normalized.append(item)
    return normalized, protein_chains, template_info


def build_query_dict(
    records: list[dict[str, Any]],
    msas: dict[str, Path],
    ns2b_seq: str,
    ns3_seq: str,
    seeds: list[int],
    template_cif: Path | None = None,
) -> dict[str, Any]:
    """Build an OpenFold3 `InferenceQuerySet` JSON dictionary for NS2B + NS3 + ligand."""
    queries: dict[str, Any] = {}
    for rec in records:
        tid = rec["target_id"]
        smi = rec["smiles"]
        chain_a: dict[str, Any] = {
            "molecule_type": "protein",
            "chain_ids": ["A"],
            "sequence": ns2b_seq,
            "main_msa_file_paths": [str(msas["ns2b_main"])],
            "paired_msa_file_paths": [str(msas["ns2b_paired"])],
        }
        chain_b: dict[str, Any] = {
            "molecule_type": "protein",
            "chain_ids": ["B"],
            "sequence": ns3_seq,
            "main_msa_file_paths": [str(msas["ns3_main"])],
            "paired_msa_file_paths": [str(msas["ns3_paired"])],
        }
        if template_cif is not None:
            chain_a["template_cif_paths"] = [str(template_cif)]
            chain_a["template_cif_chain_ids"] = ["A"]
            chain_b["template_cif_paths"] = [str(template_cif)]
            chain_b["template_cif_chain_ids"] = ["B"]
        chain_c: dict[str, Any] = {
            "molecule_type": "ligand",
            "chain_ids": ["C"],
            "smiles": smi,
            "ligand_name": "LIG",
        }
        queries[tid] = {
            "chains": [chain_a, chain_b, chain_c],
            "use_msas": True,
            "use_paired_msas": True,
            "use_main_msas": True,
        }
    return {"seeds": seeds, "queries": queries}


# ---------------------------------------------------------------------------
# In-memory Monkeypatch 1: Multi-chain template unmask + runtime audit
# ---------------------------------------------------------------------------

def install_multichain_template_unmask(audit_log: dict[str, Any]) -> None:
    """Unmask inter-chain protein-protein template pairs in `TemplatePairEmbedderAllAtom`."""
    from openfold3.core.data.resources.residues import STANDARD_RESIDUES_WITH_GAP_3
    from openfold3.core.model.feature_embedders.template_embedders import (
        TemplatePairEmbedderAllAtom,
        dgram_from_positions,
        unit_vector_from_frame_atom_coords,
    )

    seen_queries: set[str] = set()

    def _patched_embed_feats(self: Any, batch: dict[str, Any]) -> torch.Tensor:
        dtype = self.dgram_linear.weight.dtype
        same_chain = batch["asym_id"][..., None] == batch["asym_id"][..., None, :]
        is_prot = batch["is_protein"] > 0.5
        prot_pair = is_prot[..., None] & is_prot[..., None, :]
        # Preserve inter-chain protein-protein template geometry across NS2B and NS3.
        multichain_pair_mask = (same_chain | prot_pair)[..., None, :, :, None]

        pseudo_beta_pair_mask = (
            batch["template_pseudo_beta_mask"][..., None]
            * batch["template_pseudo_beta_mask"][..., None, :]
        )[..., None] * multichain_pair_mask

        template_distogram = dgram_from_positions(
            batch["template_pseudo_beta_coords"].to(torch.float32),
            min_bin=self.distogram.min_bin,
            max_bin=self.distogram.max_bin,
            num_bins=self.distogram.n_bins,
        )
        template_distogram = template_distogram * pseudo_beta_pair_mask

        qid = str(batch["query_id"][0]) if "query_id" in batch else "unknown"
        if qid not in seen_queries:
            seen_queries.add(qid)
            asym = batch["asym_id"][0]
            cross_ab = (asym[:, None] == 1) & (asym[None, :] == 2)
            cross_mask = pseudo_beta_pair_mask[0, 0, :, :, 0][cross_ab]
            cross_dgram_nz = template_distogram[0, 0, :, :, :].sum(dim=-1)[cross_ab] > 0.5
            n_tot = int(cross_ab.sum().item())
            n_m = int((cross_mask > 0.5).sum().item())
            n_dg = int(cross_dgram_nz.sum().item())
            audit_log[qid] = {
                "cross_ab_pairs": n_tot,
                "cross_ab_pb_mask_active": n_m,
                "cross_ab_dgram_nonzero": n_dg,
            }
            if len(seen_queries) <= 3:
                print(
                    f"[MC-TEMPLATE AUDIT] {qid}: NS2B-NS3 cross pairs={n_tot}, "
                    f"active_mask={n_m}, nonzero_dgram={n_dg}",
                    flush=True,
                )

        backbone_frame_pair_mask = (
            batch["template_backbone_frame_mask"][..., None]
            * batch["template_backbone_frame_mask"][..., None, :]
        )[..., None] * multichain_pair_mask

        x, y, z = unit_vector_from_frame_atom_coords(
            batch["template_frame_atom_coords"].to(torch.float32)
        )
        backbone_frame_2d = (
            batch["template_backbone_frame_mask"][..., None]
            * batch["template_backbone_frame_mask"][..., None, :]
        )
        x = (x * backbone_frame_2d)[..., None] * multichain_pair_mask
        y = (y * backbone_frame_2d)[..., None] * multichain_pair_mask
        z = (z * backbone_frame_2d)[..., None] * multichain_pair_mask

        template_restype_onehot = F.one_hot(
            batch["template_restype"].long(),
            num_classes=len(STANDARD_RESIDUES_WITH_GAP_3),
        ).to(dtype)
        n_token = template_restype_onehot.shape[-2]
        template_restype_ti = template_restype_onehot[..., None, :].expand(
            *template_restype_onehot.shape[:-2], -1, n_token, -1
        )
        template_restype_tj = template_restype_onehot[..., None, :, :].expand(
            *template_restype_onehot.shape[:-2], n_token, -1, -1
        )

        a = self.dgram_linear(template_distogram.to(dtype))
        a = a + self.pseudo_beta_mask_linear(pseudo_beta_pair_mask.to(dtype))
        a = a + self.aatype_linear_1(template_restype_ti)
        a = a + self.aatype_linear_2(template_restype_tj)
        a = a + self.x_linear(x.to(dtype))
        a = a + self.y_linear(y.to(dtype))
        a = a + self.z_linear(z.to(dtype))
        a = a + self.backbone_mask_linear(backbone_frame_pair_mask.to(dtype))
        return a

    TemplatePairEmbedderAllAtom._embed_feats = _patched_embed_feats
    print(
        "[PATCH] Installed in-memory multi-chain template unmask on "
        "TemplatePairEmbedderAllAtom._embed_feats",
        flush=True,
    )


# ---------------------------------------------------------------------------
# In-memory Monkeypatch 2: Proj2610 + two-regime diffusion rollout
# ---------------------------------------------------------------------------

def install_diffusion_upgrades(
    rec_by_id: dict[str, dict[str, Any]],
    use_proj2610: bool,
    two_regime: bool,
    exploit_eta: float,
    explore_eta: float,
    proj_t_thresh: float,
    vdw_scale: float,
    proj_stats: dict[str, Any],
) -> None:
    """Inject runtime `ProtenixProjector2610` and two-regime step-scale sampling."""
    from openfold3.core.model.structure.diffusion_module import (
        SampleDiffusion,
        centre_random_augmentation,
    )

    proj_cfg = Proj2610Config(t_thresh=proj_t_thresh, vdw_scale=vdw_scale)

    def _load_reference_mol(qid: str) -> Chem.Mol:
        if qid not in rec_by_id:
            raise KeyError(f"Query {qid} missing from target manifest")
        rec = rec_by_id[qid]
        sdf_raw = rec.get("blind_sdf")
        if sdf_raw:
            sdf_path = Path(sdf_raw)
            if sdf_path.is_file():
                mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=True)
                if mol is not None and mol.GetNumConformers() > 0:
                    return mol
        return build_rdkit_hfree_conformer(rec["smiles"], seed=42)

    def _build_projector(batch: dict[str, Any], device: torch.device) -> ProtenixProjector2610:
        qid = str(batch["query_id"][0])
        mol = _load_reference_mol(qid)

        is_lig_tok = batch["is_ligand"].reshape(-1).detach().cpu().numpy()
        is_prot_tok = batch["is_protein"].reshape(-1).detach().cpu().numpy()
        atom_to_tok = batch["atom_to_token_index"].reshape(-1).detach().cpu().numpy()
        atom_mask = batch["atom_mask"].reshape(-1).detach().cpu().numpy() > 0.5
        lig_gidx = np.where((is_lig_tok[atom_to_tok] > 0.5) & atom_mask)[0]
        prot_gidx = np.where((is_prot_tok[atom_to_tok] > 0.5) & atom_mask)[0]
        all_z = (
            batch["ref_element"]
            .reshape(-1, batch["ref_element"].shape[-1])
            .detach()
            .cpu()
            .numpy()
            .argmax(axis=-1)
            + 1
        )
        rd_z = [a.GetAtomicNum() for a in mol.GetAtoms()]
        if list(all_z[lig_gidx]) != rd_z:
            raise ValueError(
                f"Atom-order mismatch for {qid}: OpenFold3={list(all_z[lig_gidx])} vs RDKit={rd_z}"
            )
        return ProtenixProjector2610(
            lig_mol_hfree=mol,
            lig_gidx=lig_gidx,
            prot_gidx=prot_gidx,
            all_atomic_nums=all_z,
            device=device,
            cfg=proj_cfg,
        )

    def _patched_sample_rollout(
        self: Any,
        batch: dict[str, Any],
        xl: torch.Tensor,
        atom_mask: torch.Tensor,
        si_input: torch.Tensor,
        si_trunk: torch.Tensor,
        zij_trunk: torch.Tensor,
        noise_schedule: torch.Tensor,
        start_step: int,
        use_conditioning: bool,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
        _mask_trans: bool = True,
    ) -> torch.Tensor:
        qid = str(batch["query_id"][0]) if "query_id" in batch else "unknown"
        k_samples = xl.shape[1]

        if two_regime and k_samples >= 2:
            n_exp = k_samples // 2
            scales = [exploit_eta] * n_exp + [explore_eta] * (k_samples - n_exp)
            step_scale_t: torch.Tensor | float = torch.tensor(
                scales, device=xl.device, dtype=xl.dtype
            ).view(1, k_samples, 1, 1)
        else:
            step_scale_t = self.step_scale

        projector = _build_projector(batch, xl.device) if use_proj2610 else None
        n_tail_calls = 0

        for tau, c_tau in enumerate(noise_schedule[1:]):
            if tau < start_step:
                continue
            xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask)

            gamma = self.gamma_0 if c_tau > self.gamma_min else 0
            t = noise_schedule[tau] * (gamma + 1)
            noise = (
                self.noise_scale
                * torch.sqrt(t**2 - noise_schedule[tau] ** 2)
                * torch.randn_like(xl)
            )
            xl_noisy = xl + noise

            xl_denoised = self.diffusion_module(
                batch=batch,
                xl_noisy=xl_noisy,
                token_mask=batch["token_mask"],
                atom_mask=atom_mask,
                t=t.to(xl_noisy.device),
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
                use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                use_cueq_triangle_kernels=use_cueq_triangle_kernels,
                use_triton_triangle_kernels=use_triton_triangle_kernels,
                use_lma=use_lma,
                use_high_precision_attention=use_high_precision_attention,
                _mask_trans=_mask_trans,
            )

            if projector is not None and float(c_tau.item()) <= proj_cfg.t_thresh:
                xl_denoised = projector.project(xl_denoised, final_step=False)
                n_tail_calls += 1

            delta = (xl_noisy - xl_denoised) / t
            dt = c_tau - t
            xl = xl_noisy + step_scale_t * dt * delta

        if projector is not None:
            xl = projector.project(xl, final_step=True)
            proj_stats[qid] = {
                "tail_calls": n_tail_calls,
                "n_chiral_ops": len(projector.c_iso_ops),
                "n_nonflat_rings": len(projector.nonflat_rings),
                "k_samples": k_samples,
                "two_regime": bool(two_regime and k_samples >= 2),
            }
            if len(proj_stats) <= 4:
                print(
                    f"[PROJ2610] {qid}: tail_calls={n_tail_calls}, "
                    f"chiral_ops={len(projector.c_iso_ops)}, "
                    f"nonflat_rings={len(projector.nonflat_rings)}, "
                    f"K={k_samples}, two_regime={two_regime}",
                    flush=True,
                )

        return xl

    SampleDiffusion._sample_rollout = _patched_sample_rollout
    print(
        f"[PATCH] Installed SampleDiffusion._sample_rollout upgrades: "
        f"proj2610={use_proj2610} (t<={proj_t_thresh}, vdw={vdw_scale}), "
        f"two_regime={two_regime} (exploit={exploit_eta}, explore={explore_eta})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Post-processing: OpenFold3 raw CIFs -> canonical layout
# ---------------------------------------------------------------------------

def write_ost_cif_with_seqres(src_cif: Path, dst_cif: Path) -> None:
    """Rewrite mmCIF with populated polymer entity full_sequence and label_seq_id."""
    st = gemmi.read_structure(str(src_cif))
    st.setup_entities()
    for ent in st.entities:
        if ent.entity_type == gemmi.EntityType.Polymer and not ent.full_sequence:
            for ch in st[0]:
                poly = ch.get_polymer()
                if ch.name in ent.subchains or (poly and poly.subchain_id() in ent.subchains):
                    ent.full_sequence = [r.name for r in poly]
                    break
    st.assign_label_seq_id()
    tmp = dst_cif.with_suffix(".cif.tmp")
    st.make_mmcif_document().write_file(str(tmp))
    os.replace(tmp, dst_cif)


def write_receptor_pdb_from_cif(cif_path: Path, dst_pdb: Path) -> None:
    """Extract heavy-atom protein chains A and B into a receptor PDB."""
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    model = st[0]
    for ch_name in [c.name for c in model]:
        if ch_name not in ("A", "B"):
            model.remove_chain(ch_name)
    st.remove_hydrogens()
    tmp = dst_pdb.with_suffix(".pdb.tmp")
    st.write_pdb(str(tmp))
    os.replace(tmp, dst_pdb)


def write_ligand_sdf_from_cif(cif_path: Path, smiles: str, dst_sdf: Path) -> None:
    """Extract chain C heavy-atom coordinates into a verified RDKit SDF."""
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    lig_atoms: list[tuple[str, float, float, float]] = []
    for ch in st[0]:
        if ch.name != "C":
            continue
        for res in ch:
            for atom in res:
                if atom.element == gemmi.Element("H"):
                    continue
                lig_atoms.append((atom.element.name, atom.pos.x, atom.pos.y, atom.pos.z))
    mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    if len(lig_atoms) != mol.GetNumAtoms():
        raise ValueError(
            f"Atom count mismatch in {cif_path}: cif={len(lig_atoms)} vs smi={mol.GetNumAtoms()}"
        )
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (el, x, y, z) in enumerate(lig_atoms):
        rd_el = mol.GetAtomWithIdx(i).GetSymbol()
        if el.upper() != rd_el.upper():
            raise ValueError(
                f"Element mismatch at idx {i} in {cif_path}: cif={el} vs rdkit={rd_el}"
            )
        if not np.isfinite([x, y, z]).all():
            raise ValueError(f"Non-finite coordinates in {cif_path}")
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    tmp = dst_sdf.with_suffix(".sdf.tmp")
    writer = Chem.SDWriter(str(tmp))
    writer.write(mol)
    writer.close()
    os.replace(tmp, dst_sdf)


def convert_outputs_to_canonical(
    raw_dir: Path,
    out_dir: Path,
    query_names: list[str],
    seeds: list[int],
    num_samples: int,
    two_regime: bool,
    rec_by_id: dict[str, dict[str, Any]],
) -> int:
    """Convert raw OpenFold3 predictions into canonical CIF/SDF/PDB outputs and done JSONs."""
    done_dir = out_dir / "done"
    cif_dir = out_dir / "complex"
    pose_dir = out_dir / "poses"
    rec_dir = out_dir / "receptors"
    for directory in (done_dir, cif_dir, pose_dir, rec_dir):
        directory.mkdir(parents=True, exist_ok=True)

    n_exp = num_samples // 2
    n_total_poses = 0
    for lig in query_names:
        smi = rec_by_id[lig]["smiles"]
        lig_cif_dir = cif_dir / lig
        lig_cif_dir.mkdir(parents=True, exist_ok=True)
        poses_meta: list[dict[str, Any]] = []
        for seed in seeds:
            seed_dir = raw_dir / lig / f"seed_{seed}"
            for s in range(num_samples):
                raw_cif = seed_dir / f"{lig}_seed_{seed}_sample_{s + 1}_model.cif"
                raw_conf = seed_dir / f"{lig}_seed_{seed}_sample_{s + 1}_confidences_aggregated.json"
                if not raw_cif.is_file():
                    raise FileNotFoundError(f"Missing predicted CIF: {raw_cif}")
                arm = (
                    ("E15" if s < n_exp else "E11")
                    if (two_regime and num_samples >= 2)
                    else "default"
                )
                pose_id = f"{lig}__s{seed}_{arm}_{s}"
                dst_cif = lig_cif_dir / f"{pose_id}.cif"
                dst_sdf = pose_dir / f"{pose_id}_heavy.sdf"
                dst_rec = rec_dir / f"{pose_id}_receptor.pdb"

                write_ost_cif_with_seqres(raw_cif, dst_cif)
                write_receptor_pdb_from_cif(dst_cif, dst_rec)
                write_ligand_sdf_from_cif(dst_cif, smi, dst_sdf)

                conf_data = json.loads(raw_conf.read_text(encoding="utf-8")) if raw_conf.is_file() else {}
                cp_iptm = conf_data.get("chain_pair_iptm", {})
                iptm_ac = float(cp_iptm.get("(A, C)", cp_iptm.get("(C, A)", float("nan"))))
                iptm_bc = float(cp_iptm.get("(B, C)", cp_iptm.get("(C, B)", float("nan"))))
                poses_meta.append(
                    {
                        "pose_id": pose_id,
                        "ligand": lig,
                        "seed": seed,
                        "arm": arm,
                        "sample": s,
                        "cif": str(dst_cif),
                        "sdf_heavy": str(dst_sdf),
                        "receptor_pdb": str(dst_rec),
                        "input_smiles": smi,
                        "of3_sample_ranking_score": float(
                            conf_data.get("sample_ranking_score", float("nan"))
                        ),
                        "of3_iptm": float(conf_data.get("iptm", float("nan"))),
                        "of3_ptm": float(conf_data.get("ptm", float("nan"))),
                        "of3_avg_plddt": float(conf_data.get("avg_plddt", float("nan"))),
                        "of3_gpde": float(conf_data.get("gpde", float("nan"))),
                        "of3_has_clash": float(conf_data.get("has_clash", float("nan"))),
                        "of3_iptm_ac": iptm_ac,
                        "of3_iptm_bc": iptm_bc,
                    }
                )
                n_total_poses += 1

        # Readback-verify every generated ligand SDF before marking target done.
        for p in poses_meta:
            m = Chem.MolFromMolFile(p["sdf_heavy"], removeHs=False, sanitize=True)
            if m is None or m.GetNumAtoms() <= 0:
                raise RuntimeError(f"Readback failed for {p['sdf_heavy']}")
            xyz = m.GetConformer().GetPositions()
            if not np.isfinite(xyz).all() or not (np.abs(xyz) > 0).any():
                raise RuntimeError(f"Invalid coordinates in {p['sdf_heavy']}")

        payload = {
            "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ligand": lig,
            "input_smiles": smi,
            "n_poses": len(poses_meta),
            "poses": poses_meta,
        }
        tmp_json = done_dir / f"{lig}.json.tmp"
        tmp_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_json, done_dir / f"{lig}.json")

    print(
        f"[CONVERT] Converted & readback-verified {n_total_poses} poses across "
        f"{len(query_names)} ligands -> {out_dir}",
        flush=True,
    )
    return n_total_poses


# ---------------------------------------------------------------------------
# CLI & main entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="OpenFold3 co-folding generator with Proj2610 and two-regime diffusion."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML pipeline config.")
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared targets manifest JSON.")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to OpenFold3 checkpoint (.pt).")
    ap.add_argument(
        "--msa-dir",
        type=Path,
        default=None,
        help="Directory containing NS2B/NS3 paired & unpaired A3M files.",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated poses.")
    ap.add_argument(
        "--k-samples",
        type=int,
        default=10,
        help="Number of diffusion samples per trunk seed (default: 10).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for trunk/diffusion inference (default: 42).",
    )
    ap.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated list of trunk seeds (overrides --seed, e.g. '42,101').",
    )
    ap.add_argument(
        "--only-targets",
        type=str,
        default=None,
        help="Optional comma-separated subset of target IDs to run.",
    )
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index (default: 0).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards (default: 1).")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run targets even if done/<target>.json already exists.",
    )
    ap.add_argument(
        "--of3-cache",
        type=Path,
        default=None,
        help="Directory containing OpenFold3 CCD cache (components.bcif).",
    )
    ap.add_argument(
        "--use-templates",
        action="store_true",
        help="Enable protein-only closed-conformation template conditioning.",
    )
    ap.add_argument(
        "--template-cif",
        type=Path,
        default=None,
        help="Optional protein-only template mmCIF (auto-resolved from manifest if omitted).",
    )
    ap.add_argument(
        "--no-unmask-mc-template",
        action="store_true",
        help="Disable inter-chain protein-protein template pair unmasking.",
    )
    ap.add_argument(
        "--no-proj2610",
        action="store_true",
        help="Disable runtime ProtenixProjector2610 chirality/ring-pucker projection.",
    )
    ap.add_argument(
        "--no-two-regime",
        action="store_true",
        help="Disable two-regime exploit/explore step-scale splitting.",
    )
    ap.add_argument("--exploit-eta", type=float, default=1.5, help="Exploitation step scale (default: 1.5).")
    ap.add_argument("--explore-eta", type=float, default=1.1, help="Exploration step scale (default: 1.1).")
    ap.add_argument(
        "--proj-t-thresh",
        type=float,
        default=0.40,
        help="Low-noise threshold for per-step Proj2610 projection (default: 0.40).",
    )
    ap.add_argument("--vdw-scale", type=float, default=0.80, help="Inter-chain vdW clash margin (default: 0.80).")
    ap.add_argument("--use-cueq", action="store_true", help="Enable cuEquivariance triangle kernels.")
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count (default: 2).")
    return ap.parse_args()


def _resolve_checkpoint(args: argparse.Namespace, cfg: dict[str, Any]) -> Path:
    if args.checkpoint is not None:
        return args.checkpoint
    if isinstance(cfg.get("checkpoints"), dict) and "openfold3" in cfg["checkpoints"]:
        return resolve_path(cfg, "checkpoints", "openfold3")
    if isinstance(cfg.get("models"), dict) and "openfold3_ckpt" in cfg["models"]:
        return resolve_path(cfg, "models", "openfold3_ckpt")
    return resolve_path(
        cfg,
        "checkpoints",
        "openfold3",
        default="checkpoints/openfold3/of3-ob-2025-06-30-174k.pt",
    )


def _resolve_template_cif(
    args: argparse.Namespace, template_info: dict[str, Any]
) -> Path | None:
    if not args.use_templates:
        return None
    if args.template_cif is not None:
        if not args.template_cif.is_file():
            raise FileNotFoundError(f"Template mmCIF not found: {args.template_cif}")
        return args.template_cif
    mmcif_dir_raw = template_info.get("mmcif_dir")
    primary_pdb = template_info.get("primary_pdb")
    if mmcif_dir_raw and primary_pdb:
        cand = Path(mmcif_dir_raw) / f"{str(primary_pdb).lower()}.cif"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Template conditioning requested (--use-templates), but no template mmCIF was provided "
        "via --template-cif or found in manifest template_info."
    )


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    manifest_path = args.manifest or resolve_path(
        cfg,
        "paths",
        "prepared_manifest",
        default=str(REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"),
    )
    msa_dir = args.msa_dir or resolve_path(
        cfg,
        "paths",
        "msa_dir",
        default=str(REPO_ROOT / "data" / "inputs" / "msa"),
    )
    ckpt_path = _resolve_checkpoint(args, cfg)

    of3_cache = (
        args.of3_cache
        or (Path(os.environ["OPENFOLD_CACHE"]) if os.environ.get("OPENFOLD_CACHE") else None)
        or (
            resolve_path(cfg, "models", "openfold3_cache")
            if isinstance(cfg.get("models"), dict) and "openfold3_cache" in cfg["models"]
            else ckpt_path.parent
        )
    )
    os.environ["OPENFOLD_CACHE"] = str(of3_cache)
    ccd_bcif = of3_cache / "components.bcif"
    if ccd_bcif.is_file():
        import biotite.structure.info as binfo

        binfo.set_ccd_path(str(ccd_bcif))

    records_all, protein_chains, template_info = load_manifest_records(manifest_path)
    rec_by_id = {r["target_id"]: r for r in records_all}

    if args.only_targets:
        wanted = [t.strip() for t in args.only_targets.split(",") if t.strip()]
        selected = [rec_by_id[t] for t in wanted if t in rec_by_id]
        missing = [t for t in wanted if t not in rec_by_id]
        if missing:
            print(f"[WARN] Targets not found in manifest: {missing}", flush=True)
    else:
        if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
            raise ValueError(
                f"Invalid shard arguments: shard_idx={args.shard_idx}, num_shards={args.num_shards}"
            )
        selected = [
            r for i, r in enumerate(records_all) if i % args.num_shards == args.shard_idx
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done_dir = args.out_dir / "done"
    done_dir.mkdir(parents=True, exist_ok=True)

    todo = [
        r
        for r in selected
        if args.overwrite or not (done_dir / f"{r['target_id']}.json").is_file()
    ]

    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [int(args.seed)]

    use_proj2610 = not args.no_proj2610
    two_regime = not args.no_two_regime
    unmask_mc_template = args.use_templates and not args.no_unmask_mc_template

    print(
        f"[OpenFold3] shard={args.shard_idx}/{args.num_shards} selected={len(selected)} "
        f"todo={len(todo)} seeds={seeds} k_samples={args.k_samples} "
        f"templates={args.use_templates} proj2610={use_proj2610} two_regime={two_regime}",
        flush=True,
    )
    if not todo:
        print("[OpenFold3] All selected targets already complete.", flush=True)
        return 0

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"OpenFold3 checkpoint not found: {ckpt_path}")

    chain_seq_by_name = {
        str(c.get("name", "")).upper(): str(c.get("sequence", ""))
        for c in protein_chains
        if isinstance(c, dict)
    }
    ns2b_seq = chain_seq_by_name.get("NS2B") or NS2B_SEQ_DEFAULT
    ns3_seq = chain_seq_by_name.get("NS3") or NS3_SEQ_DEFAULT

    msas = prepare_openfold3_msas(
        msa_dir=msa_dir,
        work_msa_dir=args.out_dir / "of3_msa",
        ns2b_seq=ns2b_seq,
        ns3_seq=ns3_seq,
        protein_chains=protein_chains,
    )
    template_cif = _resolve_template_cif(args, template_info)

    query_dict = build_query_dict(
        records=todo,
        msas=msas,
        ns2b_seq=ns2b_seq,
        ns3_seq=ns3_seq,
        seeds=seeds,
        template_cif=template_cif,
    )
    query_json_path = args.out_dir / f"of3_queries_s{args.shard_idx}.json"
    query_json_path.write_text(json.dumps(query_dict, indent=2) + "\n", encoding="utf-8")

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    audit_log: dict[str, Any] = {}
    proj_stats: dict[str, Any] = {}

    if unmask_mc_template:
        install_multichain_template_unmask(audit_log)
    if use_proj2610 or two_regime:
        install_diffusion_upgrades(
            rec_by_id=rec_by_id,
            use_proj2610=use_proj2610,
            two_regime=two_regime,
            exploit_eta=args.exploit_eta,
            explore_eta=args.explore_eta,
            proj_t_thresh=args.proj_t_thresh,
            vdw_scale=args.vdw_scale,
            proj_stats=proj_stats,
        )

    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig
    from openfold3.projects.of3_all_atom.config.inference_query_format import InferenceQuerySet

    qs = InferenceQuerySet.from_json(query_json_path)
    qs.seeds = seeds

    raw_dir = args.out_dir / "raw_of3"
    raw_dir.mkdir(parents=True, exist_ok=True)

    exp_cfg = InferenceExperimentConfig(
        inference_ckpt_path=ckpt_path,
        experiment_settings={
            "seeds": seeds,
            "skip_existing": not args.overwrite,
            "use_msa_server": False,
            "use_templates": args.use_templates,
        },
        output_writer_settings={
            "structure_format": "cif",
            "write_full_confidence_scores": False,
        },
        data_module_args={"num_workers": args.num_workers},
    )
    runner = InferenceExperimentRunner(
        experiment_config=exp_cfg,
        num_diffusion_samples=args.k_samples,
        num_model_seeds=None,
        use_msa_server=False,
        use_templates=args.use_templates,
        output_dir=raw_dir,
    )
    runner.seeds = seeds
    if args.use_cueq:
        runner.model_config.settings.memory.eval.use_cueq_triangle_kernels = True
        runner.model_config.settings.memory.eval.use_triton_triangle_kernels = False
        print("[CONFIG] Enabled cuEquivariance triangle kernels", flush=True)
    else:
        runner.model_config.settings.memory.eval.use_cueq_triangle_kernels = False
        runner.model_config.settings.memory.eval.use_triton_triangle_kernels = False
        print("[CONFIG] Using native PyTorch triangle kernels (CUDA/TF32)", flush=True)

    t0 = time.perf_counter()
    runner.setup()
    t_setup = time.perf_counter() - t0
    print(
        f"[SETUP] Loaded {ckpt_path.name} in {t_setup:.1f}s | "
        f"queries={len(qs.queries)} seeds={seeds} k_samples={args.k_samples}",
        flush=True,
    )

    t1 = time.perf_counter()
    runner.run(qs)
    t_run = time.perf_counter() - t1
    print(
        f"[RUN] Finished inference in {t_run:.1f}s "
        f"({t_run / max(len(qs.queries), 1):.1f}s/query)",
        flush=True,
    )

    convert_outputs_to_canonical(
        raw_dir=raw_dir,
        out_dir=args.out_dir,
        query_names=sorted(qs.queries.keys()),
        seeds=seeds,
        num_samples=args.k_samples,
        two_regime=two_regime,
        rec_by_id=rec_by_id,
    )

    meta_name = (
        f"run_meta_s{args.shard_idx}.json" if args.num_shards > 1 else "run_meta.json"
    )
    meta = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(ckpt_path),
        "n_queries": len(qs.queries),
        "seeds": seeds,
        "k_samples": args.k_samples,
        "total_poses_per_query": len(seeds) * args.k_samples,
        "use_templates": args.use_templates,
        "template_cif": str(template_cif) if template_cif is not None else None,
        "unmask_mc_template": unmask_mc_template,
        "use_proj2610": use_proj2610,
        "two_regime": two_regime,
        "exploit_eta": args.exploit_eta,
        "explore_eta": args.explore_eta,
        "proj_t_thresh": args.proj_t_thresh,
        "vdw_scale": args.vdw_scale,
        "use_cueq": args.use_cueq,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "setup_s": round(t_setup, 2),
        "run_s": round(t_run, 2),
        "sec_per_query": round(t_run / max(len(qs.queries), 1), 2),
        "mc_template_audit": audit_log,
        "proj2610_stats": proj_stats,
    }
    meta_path = args.out_dir / meta_name
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    print(f"[DONE] Saved {meta_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
