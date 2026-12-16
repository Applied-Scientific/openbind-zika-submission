#!/usr/bin/env python3
"""ESMFold2.1-Cutoff2025 co-folding generator with paired NS2B-NS3 MSA conditioning,
one-shot ESMC-6B embedding precomputation & CPU offload, 2-regime trunk-reuse diffusion
(E15 exploitation + X10 exploration), runtime ProtenixProjector2610 chirality/ring-pucker
projection, and atomic lock-file concurrency for multi-worker execution.
"""
from __future__ import annotations

import argparse
import errno
import io
import json
import math
import os
import re
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.common.proj2610 import Proj2610Config, ProtenixProjector2610

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# MSA construction, RDKit conformer, and SDF I/O helpers
# ---------------------------------------------------------------------------

def read_a3m_records(path: Path) -> list[tuple[str, str]]:
    """Parse an A3M file into (header, sequence) tuples."""
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    seq_parts: list[str] = []
    with path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(seq_parts)))
                hdr = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)
        if hdr is not None:
            recs.append((hdr, "".join(seq_parts)))
    return recs


def build_keyed_zika_msa(pair_path: Path, nonpair_path: Path) -> tuple[str, Any]:
    """Build an ESMFold2 MSA with `key=<taxid>` headers for cross-chain NS2B-NS3 pairing."""
    from esm.models.esmfold2 import MSA

    pair_recs = read_a3m_records(pair_path)
    nonpair_recs = read_a3m_records(nonpair_path)
    query_seq = pair_recs[0][1]
    buf = [f">query key=0\n{query_seq}\n"]
    for h, seq in pair_recs[1:]:
        m = re.search(r"_(\d+)/", h)
        key = int(m.group(1)) if m else -1
        buf.append(f">{h} key={key}\n{seq}\n")
    for h, seq in nonpair_recs[1:]:
        buf.append(f">{h} key=-1\n{seq}\n")
    return query_seq, MSA.from_a3m(io.StringIO("".join(buf)))


def build_rdkit_hfree_conformer(smiles: str, seed: int = 0) -> Chem.Mol:
    """Build a blind heavy-atom RDKit ETKDGv3 + UFF reference conformer."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)
    opts = AllChem.ETKDGv3()
    opts.randomSeed = int(seed)
    cid = AllChem.EmbedMolecule(mol_h, opts)
    if cid == -1:
        opts.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, opts)
    if cid != -1:
        try:
            AllChem.UFFOptimizeMolecule(mol_h, confId=cid, maxIters=500)
        except Exception:
            pass
    return Chem.RemoveHs(mol_h)


def write_ligand_sdf(mol_template: Chem.Mol, coords_np: np.ndarray, out_sdf: Path) -> None:
    """Write heavy-atom ligand SDF with 3D-assigned stereochemistry."""
    mol = Chem.Mol(mol_template)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        x, y, z = coords_np[i]
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_sdf.with_suffix(".sdf.tmp")
    w = Chem.SDWriter(str(tmp))
    w.write(mol)
    w.close()
    os.replace(tmp, out_sdf)


def try_claim(claim_path: Path) -> bool:
    """Atomically create a claim lock file; return True iff this worker claimed the target."""
    try:
        fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w") as fh:
            fh.write(f"pid={os.getpid()} host={socket.gethostname()} ts={time.time():.1f}\n")
        return True
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            return False
        raise


# ---------------------------------------------------------------------------
# ESMC-6B precomputation, proj2610 forward hook, and 2-regime trunk-reuse fold
# ---------------------------------------------------------------------------

@torch.inference_mode()
def precompute_zika_esmc_hidden_states(
    model: Any,
    builder: Any,
    ns2b_seq: str,
    ns3_seq: str,
    device: torch.device,
) -> torch.Tensor:
    """Compute protein-only ESMC-6B hidden states once and offload model.esmc to CPU."""
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput

    spi_prot = StructurePredictionInput(
        sequences=[
            ProteinInput(id="A", sequence=ns2b_seq),
            ProteinInput(id="B", sequence=ns3_seq),
        ]
    )
    feats, _ = builder.prepare_input(spi_prot, seed=0, device=device)
    hs = model._compute_lm_hidden_states(
        input_ids=feats["input_ids"],
        asym_id=feats["asym_id"],
        residue_index=feats["residue_index"],
        mol_type=feats["mol_type"],
        tok_mask=feats["token_attention_mask"],
        lm_mask_pct=0.0,
    )
    if model.esmc is not None:
        model.esmc.to("cpu")
        model._esmc_parked = True
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return hs.detach()


def make_proj2610_hook(projector: ProtenixProjector2610, stats: dict[str, int]):
    """Forward hook on `model.structure_head.diffusion_module` applying proj2610 to x_denoised."""

    def _hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
        t_hat = kwargs.get("t_hat", None)
        if t_hat is None and len(args) >= 2:
            t_hat = args[1]
        if t_hat is None or not isinstance(output, dict) or "x_denoised" not in output:
            return output
        t_val = float(t_hat.reshape(-1)[0].item())
        if t_val <= projector.cfg.t_thresh:
            output["x_denoised"] = projector.project(output["x_denoised"], final_step=False)
            stats["step_projs"] += 1
        return output

    return _hook


@torch.inference_mode()
def fold_ligand_2regime_trunk_reuse(
    model: Any,
    builder: Any,
    spi: Any,
    prot_lm_hs: torch.Tensor,
    mol_hfree: Chem.Mol,
    *,
    trunk_seed: int,
    num_loops: int,
    num_sampling_steps: int,
    k_exploit: int,
    k_explore: int,
    lm_dropout: float,
    msa_max_depth: int,
    msa_column_mask_rate: float,
    use_proj2610: bool,
    device: torch.device,
) -> tuple[list[dict[str, Any]], float, float]:
    """Run trunk once per trunk_seed, then fan out E15 (eta=1.5) + X10 (eta=1.0) sampling."""
    from esm.models.esmfold2.processor import _lm_dropout_context, _seed_context

    t0 = time.time()
    feats, chain_infos = builder.prepare_input(spi, seed=trunk_seed, device=device)

    tok_mask = feats["token_attention_mask"]
    atm_mask = feats["atom_attention_mask"]
    disto_idx = feats["distogram_atom_idx"]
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

    atom_mt = mol_type[0][atom_to_token[0]]
    atm_mask_b = atm_mask[0].bool()
    ref_elem_np = ref_element[0].detach().cpu().numpy()
    prot_gidx = ((atom_mt == 0) & atm_mask_b).nonzero(as_tuple=True)[0].detach().cpu().numpy()
    lig_gidx = ((atom_mt == 3) & atm_mask_b).nonzero(as_tuple=True)[0].detach().cpu().numpy()
    lig_z = np.array([a.GetAtomicNum() for a in mol_hfree.GetAtoms()], dtype=np.int64)
    if len(lig_gidx) != len(lig_z) or not np.array_equal(ref_elem_np[lig_gidx], lig_z):
        raise RuntimeError(f"Ligand atom mismatch: n_esm={len(lig_gidx)} vs n_rdkit={len(lig_z)}")

    projector = (
        ProtenixProjector2610(
            lig_mol_hfree=mol_hfree,
            lig_gidx=lig_gidx,
            prot_gidx=prot_gidx,
            all_atomic_nums=ref_elem_np,
            device=device,
            cfg=Proj2610Config(),
        )
        if use_proj2610
        else None
    )

    bsz, n_tok = tok_mask.shape
    l_prot = prot_lm_hs.shape[1]
    assert n_tok >= l_prot and bool((mol_type[0, :l_prot] == 0).all().item())
    lm_hs = torch.zeros(
        (bsz, n_tok, prot_lm_hs.shape[2], prot_lm_hs.shape[3]),
        device=device,
        dtype=prot_lm_hs.dtype,
    )
    lm_hs[:, :l_prot] = prot_lm_hs

    with _seed_context(trunk_seed), _lm_dropout_context(model, lm_dropout):
        total_steps = max(1, num_loops + 1)
        num_res_types = int(model.config.num_res_types)
        max_atomic_num = int(model.config.max_atomic_number)
        char_vocab_size = int(model.config.char_vocab_size)

        res_type_oh = F.one_hot(res_type.long(), num_classes=num_res_types).float()
        res_type_oh = res_type_oh * tok_mask.unsqueeze(-1).float()

        msa = feats.get("msa")
        msa_mask = feats.get("msa_attention_mask")
        has_deletion = feats.get("has_deletion")
        deletion_value = feats.get("deletion_value")
        deletion_mean = feats.get("deletion_mean")
        if msa is not None:
            msa_oh_profile = F.one_hot(msa.long(), num_classes=num_res_types).float()
            if msa_mask is not None:
                mf = msa_mask.float().unsqueeze(-1)
                msa_oh_profile = msa_oh_profile * mf
                valid_cnt = msa_mask.float().sum(dim=1).clamp(min=1)
                profile = msa_oh_profile.sum(dim=1) / valid_cnt.unsqueeze(-1)
            else:
                profile = msa_oh_profile.mean(dim=1)
        else:
            profile = res_type_oh

        if deletion_mean is None:
            deletion_mean = torch.zeros(bsz, n_tok, device=device)

        ref_element_oh = F.one_hot(ref_element.long(), num_classes=max_atomic_num).float()
        ref_atom_name_chars_oh = F.one_hot(
            ref_atom_name_chars.long(), num_classes=char_vocab_size
        ).float()
        atm_mask_f = atm_mask.float()
        ref_element_oh = ref_element_oh * atm_mask_f.unsqueeze(-1)
        ref_atom_name_chars_oh = ref_atom_name_chars_oh * atm_mask_f.unsqueeze(-1).unsqueeze(-1)
        atom_to_token_m = atom_to_token * atm_mask.long()

        use_amp = device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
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
                msa,
                msa_mask,
                has_deletion,
                deletion_value,
                x_inputs,
                msa_max_depth,
                msa_column_mask_rate,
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
            z = model.parcae_coda(z, pair_attention_mask=pair_mask)
            z = z.float()

    trunk_s = time.time() - t0
    t_diff0 = time.time()

    regimes: list[tuple[str, int, float, float]] = []
    if k_exploit > 0:
        regimes.append(("E15", k_exploit, 1.5, 1.003))
    if k_explore > 0:
        regimes.append(("X10", k_explore, 1.0, 1.003))

    pose_records: list[dict[str, Any]] = []
    for r_idx, (arm_name, k_samp, eta, lam) in enumerate(regimes):
        hook_stats = {"step_projs": 0}
        handle = (
            model.structure_head.diffusion_module.register_forward_hook(
                make_proj2610_hook(projector, hook_stats), with_kwargs=True
            )
            if projector is not None
            else None
        )
        try:
            with _seed_context(trunk_seed * 100 + r_idx + 1):
                struct_out = model.structure_head.sample(
                    z_trunk=z,
                    s_inputs=x_inputs,
                    s_trunk=None,
                    relative_position_encoding=rel_pos,
                    ref_pos=ref_pos,
                    ref_charge=ref_charge,
                    ref_mask=atm_mask,
                    ref_element=ref_element_oh,
                    ref_atom_name_chars=ref_atom_name_chars_oh,
                    ref_space_uid=ref_space_uid,
                    tok_idx=atom_to_token_m,
                    asym_id=asym_id,
                    residue_index=residue_index,
                    entity_id=entity_id,
                    token_index=token_index,
                    sym_id=sym_id,
                    token_attention_mask=tok_mask,
                    num_diffusion_samples=k_samp,
                    num_sampling_steps=num_sampling_steps,
                    noise_scale=lam,
                    step_scale=eta,
                    max_inference_sigma=256.0,
                    return_atom_repr=False,
                )
        finally:
            if handle is not None:
                handle.remove()

        sample_coords = struct_out["sample_atom_coords"]
        assert sample_coords is not None
        if projector is not None:
            sample_coords = projector.project(sample_coords, final_step=True)

        conf_out = model.confidence_head(
            s_inputs=x_inputs.detach(),
            z=z.detach().float(),
            x_pred=sample_coords.detach(),
            distogram_atom_idx=disto_idx,
            token_attention_mask=tok_mask,
            atom_to_token=atom_to_token_m,
            atom_attention_mask=atm_mask,
            asym_id=asym_id,
            mol_type=mol_type,
            num_diffusion_samples=k_samp,
            relative_position_encoding=rel_pos.detach(),
            token_bonds_encoding=token_bonds_enc.detach(),
        )

        out_bundle = {"sample_atom_coords": sample_coords, **conf_out}
        decoded = builder.decode(
            out_bundle, feats, chain_infos, num_diffusion_samples=k_samp, complex_id="pred"
        )
        results = decoded if isinstance(decoded, list) else [decoded]
        coords_cpu = sample_coords.detach().cpu().numpy()

        tok_mask_np = tok_mask[0].bool().detach().cpu().numpy()
        lig_tok_mask_np = ((mol_type[0] == 3) & tok_mask[0].bool()).detach().cpu().numpy()
        atm_mask_np = atm_mask_b.detach().cpu().numpy()

        for s_i, res in enumerate(results):
            plddt_np = res.plddt.numpy() if res.plddt is not None else None
            if plddt_np is None:
                plddt_mean = plddt_lig = None
            elif plddt_np.shape[0] == atm_mask_np.shape[0]:
                plddt_mean = float(plddt_np[atm_mask_np].mean())
                plddt_lig = float(plddt_np[lig_gidx].mean())
            elif plddt_np.shape[0] == tok_mask_np.shape[0]:
                plddt_mean = float(plddt_np[tok_mask_np].mean())
                plddt_lig = float(plddt_np[lig_tok_mask_np].mean())
            else:
                plddt_mean = float(plddt_np.mean())
                plddt_lig = None

            pc_mat = res.pair_chains_iptm.numpy() if res.pair_chains_iptm is not None else None
            iptm_al = iptm_bl = None
            if pc_mat is not None and pc_mat.ndim == 2 and pc_mat.shape[0] >= 3:
                iptm_al = float(0.5 * (pc_mat[0, 2] + pc_mat[2, 0]))
                iptm_bl = float(0.5 * (pc_mat[1, 2] + pc_mat[2, 1]))

            pose_records.append(
                {
                    "arm": arm_name,
                    "sample_idx": s_i,
                    "step_scale": eta,
                    "noise_scale": lam,
                    "iptm": float(res.iptm) if res.iptm is not None else None,
                    "ptm": float(res.ptm) if res.ptm is not None else None,
                    "plddt_mean": plddt_mean,
                    "plddt_lig": plddt_lig,
                    "iptm_AL": iptm_al,
                    "iptm_BL": iptm_bl,
                    "step_projs": hook_stats["step_projs"],
                    "mmcif_str": res.complex.to_mmcif(),
                    "lig_coords": coords_cpu[s_i, lig_gidx],
                }
            )

    diff_s = time.time() - t_diff0
    return pose_records, trunk_s, diff_s


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ESMFold2.1-Cutoff2025 co-folding generator with proj2610.")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, default=None, help="Prepared targets manifest JSON.")
    ap.add_argument("--snapshot", type=Path, default=None, help="Local ESMFold2.1 model snapshot directory.")
    ap.add_argument("--msa-dir", type=Path, default=None, help="Directory containing NS2B/NS3 paired & unpaired A3Ms.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--msa-mode", choices=["paired", "none"], default="paired")
    ap.add_argument("--trunk-seeds", type=str, default="0,1")
    ap.add_argument("--k-exploit", type=int, default=8)
    ap.add_argument("--k-explore", type=int, default=2)
    ap.add_argument("--num-loops", type=int, default=20)
    ap.add_argument("--num-steps", type=int, default=100)
    ap.add_argument("--lm-dropout", type=float, default=0.3)
    ap.add_argument("--msa-max-depth", type=int, default=1024)
    ap.add_argument("--msa-column-mask-rate", type=float, default=0.1)
    ap.add_argument("--esmc-precision", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--kernel-backend", choices=["fast", "fused", "none"], default="fused")
    ap.add_argument("--no-proj2610", action="store_true")
    ap.add_argument("--max-targets", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--worker-id", type=str, default="w0")
    ap.add_argument("--dry-run-cpu", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    manifest_path = args.manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    snapshot = args.snapshot or resolve_path(
        cfg, "models", "esmfold21_snapshot", default="checkpoints/esmfold21_cutoff2025"
    )
    msa_dir = args.msa_dir or resolve_path(
        cfg, "paths", "msa_dir", default=REPO_ROOT / "data" / "inputs" / "msa"
    )

    raw_man = json.loads(manifest_path.read_text())
    if isinstance(raw_man, list):
        ligands = raw_man
    else:
        ligands = raw_man.get("targets", raw_man.get("blind_400", []))
    if args.num_shards > 1:
        ligands = [r for i, r in enumerate(ligands) if i % args.num_shards == args.shard_idx]

    trunk_seeds = [int(x.strip()) for x in args.trunk_seeds.split(",") if x.strip()]
    print(
        f"[ESMFold2.1 | {args.worker_id}] n_targets={len(ligands)} msa={args.msa_mode} "
        f"seeds={trunk_seeds} K={args.k_exploit}E15+{args.k_explore}X10/seed out={args.out_dir}",
        flush=True,
    )

    from esm.models.esmfold2 import (
        EsmFold2Config,
        EsmFold2Model,
        ESMFold2InputBuilder,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )

    ns2b_seq, ns2b_msa = build_keyed_zika_msa(
        msa_dir / "ns2b" / "pairing.a3m", msa_dir / "ns2b" / "non_pairing.a3m"
    )
    ns3_seq, ns3_msa = build_keyed_zika_msa(
        msa_dir / "ns3" / "pairing.a3m", msa_dir / "ns3" / "non_pairing.a3m"
    )
    builder = ESMFold2InputBuilder(ccd_cache=snapshot)

    if args.dry_run_cpu:
        model_cfg = EsmFold2Config.from_pretrained(snapshot)
        with torch.device("meta"):
            meta_model = EsmFold2Model(model_cfg)
        for row in ligands[:5]:
            lbl = row.get("label", row.get("target_id", row["name"]))
            mol_hfree = build_rdkit_hfree_conformer(row["smiles"], seed=0)
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=ns2b_seq, msa=ns2b_msa if args.msa_mode == "paired" else None),
                    ProteinInput(id="B", sequence=ns3_seq, msa=ns3_msa if args.msa_mode == "paired" else None),
                    LigandInput(id="L", smiles=row["smiles"]),
                ]
            )
            feats, _ = builder.prepare_input(spi, seed=0)
            atom_mt = feats["mol_type"][0][feats["atom_to_token"][0]]
            atm_mask_b = feats["atom_attention_mask"][0].bool()
            ref_elem_np = feats["ref_element"][0].numpy()
            prot_gidx = ((atom_mt == 0) & atm_mask_b).nonzero(as_tuple=True)[0].numpy()
            lig_gidx = ((atom_mt == 3) & atm_mask_b).nonzero(as_tuple=True)[0].numpy()
            lig_z = np.array([a.GetAtomicNum() for a in mol_hfree.GetAtoms()], dtype=np.int64)
            assert len(lig_gidx) == len(lig_z) and np.array_equal(ref_elem_np[lig_gidx], lig_z), lbl
            proj = ProtenixProjector2610(
                mol_hfree, lig_gidx, prot_gidx, ref_elem_np, torch.device("cpu"), Proj2610Config()
            )
            handle = meta_model.structure_head.diffusion_module.register_forward_hook(
                make_proj2610_hook(proj, {"step_projs": 0}), with_kwargs=True
            )
            handle.remove()
        print(f"[DRY-RUN CPU PASS] Verified paired MSA, atom alignment, and proj2610 hook.", flush=True)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (or pass --dry-run-cpu).")
    device = torch.device("cuda")

    for sub in ("complex", "poses", "done", "claims"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    model = EsmFold2Model.from_pretrained(
        snapshot, esmc_precision=args.esmc_precision, device=device
    ).eval()
    if args.kernel_backend != "none":
        model.set_kernel_backend(args.kernel_backend)

    hs_cache_path = args.out_dir / "zika_esmc6b_hs.pt"
    if hs_cache_path.is_file():
        prot_lm_hs = torch.load(hs_cache_path, map_location=device, weights_only=True)
        if model.esmc is not None:
            model.esmc.to("cpu")
            model._esmc_parked = True
            torch.cuda.empty_cache()
    else:
        prot_lm_hs = precompute_zika_esmc_hidden_states(model, builder, ns2b_seq, ns3_seq, device)
        tmp_hs = hs_cache_path.with_suffix(".pt.tmp")
        torch.save(prot_lm_hs.detach().cpu(), tmp_hs)
        os.replace(tmp_hs, hs_cache_path)

    n_processed = 0
    for idx, row in enumerate(ligands, 1):
        if args.max_targets > 0 and n_processed >= args.max_targets:
            break
        lbl = row.get("label", row.get("target_id", row["name"]))
        done_file = args.out_dir / "done" / f"{lbl}.json"
        if done_file.is_file():
            continue
        claim_file = args.out_dir / "claims" / f"{lbl}.lock"
        if not try_claim(claim_file):
            continue

        smi = row["smiles"]
        t_lig0 = time.time()
        try:
            mol_hfree = build_rdkit_hfree_conformer(smi, seed=0)
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=ns2b_seq, msa=ns2b_msa if args.msa_mode == "paired" else None),
                    ProteinInput(id="B", sequence=ns3_seq, msa=ns3_msa if args.msa_mode == "paired" else None),
                    LigandInput(id="L", smiles=smi),
                ]
            )

            cdir = args.out_dir / "complex" / lbl
            pdir = args.out_dir / "poses" / lbl
            cdir.mkdir(parents=True, exist_ok=True)
            pdir.mkdir(parents=True, exist_ok=True)

            all_poses: list[dict[str, Any]] = []
            total_trunk_s = total_diff_s = 0.0
            n_nan = 0

            for s_idx, tseed in enumerate(trunk_seeds):
                recs, tr_s, df_s = fold_ligand_2regime_trunk_reuse(
                    model=model,
                    builder=builder,
                    spi=spi,
                    prot_lm_hs=prot_lm_hs,
                    mol_hfree=mol_hfree,
                    trunk_seed=tseed,
                    num_loops=args.num_loops,
                    num_sampling_steps=args.num_steps,
                    k_exploit=args.k_exploit,
                    k_explore=args.k_explore,
                    lm_dropout=args.lm_dropout,
                    msa_max_depth=args.msa_max_depth,
                    msa_column_mask_rate=args.msa_column_mask_rate,
                    use_proj2610=not args.no_proj2610,
                    device=device,
                )
                total_trunk_s += tr_s
                total_diff_s += df_s
                for r in recs:
                    coords = np.asarray(r["lig_coords"], dtype=np.float64)
                    if not np.all(np.isfinite(coords)):
                        n_nan += 1
                    pid = f"{lbl}__s{s_idx}_{r['arm']}_{r['sample_idx']}"
                    cif_p = cdir / f"{pid}.cif"
                    sdf_p = pdir / f"{pid}.sdf"
                    cif_p.write_text(r["mmcif_str"])
                    write_ligand_sdf(mol_hfree, coords, sdf_p)
                    all_poses.append(
                        {
                            "pose_id": pid,
                            "ligand": lbl,
                            "trunk_seed": tseed,
                            "arm": r["arm"],
                            "sample": r["sample_idx"],
                            "step_scale": r["step_scale"],
                            "noise_scale": r["noise_scale"],
                            "iptm": r["iptm"],
                            "ptm": r["ptm"],
                            "plddt_mean": r["plddt_mean"],
                            "plddt_lig": r["plddt_lig"],
                            "iptm_AL": r["iptm_AL"],
                            "iptm_BL": r["iptm_BL"],
                            "step_projs": r["step_projs"],
                            "cif": str(cif_p),
                            "sdf_heavy": str(sdf_p),
                        }
                    )

            if n_nan > 0:
                raise RuntimeError(f"Non-finite coordinates detected in {n_nan} poses for {lbl}")

            wall_s = time.time() - t_lig0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()

            best_iptm = max((p["iptm"] for p in all_poses if p["iptm"] is not None), default=math.nan)
            payload = {
                "ligand": lbl,
                "smiles": smi,
                "msa_mode": args.msa_mode,
                "proj2610": not args.no_proj2610,
                "n_poses": len(all_poses),
                "wall_s": round(wall_s, 2),
                "trunk_s": round(total_trunk_s, 2),
                "diff_s": round(total_diff_s, 2),
                "peak_vram_gb": round(peak_gb, 2),
                "poses": all_poses,
            }
            tmp_done = done_file.with_suffix(".json.tmp")
            tmp_done.write_text(json.dumps(payload, indent=2) + "\n")
            os.replace(tmp_done, done_file)
            n_processed += 1
            print(
                f"[{args.worker_id} | {idx:3d}/{len(ligands)}] {lbl:20s} "
                f"{len(all_poses)} poses in {wall_s:.1f}s | peak={peak_gb:.1f}GB | top ipTM={best_iptm:.4f}",
                flush=True,
            )
        except Exception as exc:
            print(f"[{args.worker_id}] ERROR on {lbl}: {type(exc).__name__}: {exc}", flush=True)
            claim_file.unlink(missing_ok=True)
            raise

    print(f"[ESMFold2.1 | {args.worker_id}] COMPLETE (processed {n_processed}) -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
