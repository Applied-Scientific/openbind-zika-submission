#!/usr/bin/env python3
"""Prepare blind RDKit ETKDGv3 ligand conformers, protein-only closed-conformation
mmCIF templates, A3M template alignments, and the verified challenge input manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import gemmi
from posebusters.modules.identity import check_identity
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from src.common.config import REPO_ROOT, load_config, resolve_path

RDLogger.DisableLog("rdApp.*")

NS2B_SEQ = "SMGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEE"
NS3_SEQ = (
    "MKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAW"
    "DGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGK"
    "REEETPVE"
)


def parse_fasta_sequences(fasta_path: Path) -> list[str]:
    """Read all sequences from a FASTA file."""
    seqs: list[str] = []
    cur: list[str] = []
    for raw in fasta_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def verify_construct_fasta(fasta_path: Path) -> None:
    """Assert that the challenge FASTA exactly matches the canonical NS2B + NS3 construct."""
    seqs = parse_fasta_sequences(fasta_path)
    if set(seqs) != {NS2B_SEQ, NS3_SEQ}:
        raise ValueError(f"FASTA mismatch in {fasta_path}: found {len(seqs)} sequences")
    print(
        f"[FASTA] Verified exact NS2B ({len(NS2B_SEQ)} aa) + NS3 ({len(NS3_SEQ)} aa) match: {fasta_path}"
    )


def resolve_kalign_bin(cli_kalign: str | None, cfg: dict[str, Any]) -> str:
    """Resolve the kalign executable from CLI, config, environment, or PATH."""
    candidates = [
        cli_kalign,
        cfg.get("tools", {}).get("kalign_bin") if isinstance(cfg.get("tools"), dict) else None,
        os.environ.get("KALIGN_BIN"),
        shutil.which("kalign"),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise FileNotFoundError(
        "Could not locate an executable kalign binary. Pass --kalign-bin or set KALIGN_BIN."
    )


def kalign_pair(seq_query: str, seq_template: str, kalign_bin: str) -> tuple[str, str]:
    """Align query and template protein sequences using kalign."""
    with tempfile.TemporaryDirectory() as td:
        fin = os.path.join(td, "in.fa")
        fout = os.path.join(td, "out.fa")
        with open(fin, "w") as fh:
            fh.write(f">q\n{seq_query}\n>t\n{seq_template}\n")
        subprocess.run(
            [kalign_bin, "-i", fin, "-o", fout, "-format", "fasta"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seqs: dict[str, str] = {}
        cur: list[str] = []
        name: str | None = None
        with open(fout) as fh:
            for line in fh:
                if line.startswith(">"):
                    if name is not None:
                        seqs[name] = "".join(cur)
                    name = line[1:].strip()
                    cur = []
                else:
                    cur.append(line.strip())
        if name is not None:
            seqs[name] = "".join(cur)
    return seqs["q"], seqs["t"]


def make_a3m_hit(query: str, tseq: str, pdb_code: str, chain: str, kalign_bin: str) -> str:
    """Format a pairwise alignment as a single-hit A3M template entry."""
    q_aln, t_aln = kalign_pair(query, tseq, kalign_bin)
    out: list[str] = []
    t_start: int | None = None
    t_idx = 0
    for qa, ta in zip(q_aln, t_aln):
        if ta != "-":
            t_idx += 1
        if qa == "-":
            if ta != "-":
                out.append(ta.lower())
            continue
        if ta == "-":
            out.append("-")
        else:
            out.append(ta.upper())
            if t_start is None:
                t_start = t_idx
    hit = "".join(out)
    if t_start is None:
        raise RuntimeError(f"Empty alignment for template {pdb_code}_{chain}")
    t_end = t_start + sum(1 for c in hit if c != "-" and not c.islower()) - 1
    desc = f"{pdb_code.lower()}_{chain}/{t_start}-{t_end} protein length:{len(tseq)} mol:protein"
    return f">{desc}\n{hit}\n"


def load_closed_template_ids(templates_txt: Path) -> list[str]:
    """Load pre-cutoff closed-conformation PDB IDs from a text file (one per line)."""
    if not templates_txt.is_file():
        return ["8a15"]
    ids: list[str] = []
    for raw in templates_txt.read_text().splitlines():
        tok = raw.split("#", 1)[0].strip().lower()
        if tok and tok not in ids:
            ids.append(tok)
    return ids or ["8a15"]


def _extract_chain_seqres(blk: gemmi.cif.Block) -> dict[str, str]:
    chain_seqres: dict[str, str] = {}
    ep = blk.find_mmcif_category("_entity_poly.")
    strands_col = [i for i, t in enumerate(ep.tags) if t == "_entity_poly.pdbx_strand_id"][0]
    seq_col = [
        i for i, t in enumerate(ep.tags) if t == "_entity_poly.pdbx_seq_one_letter_code_can"
    ][0]
    for row in ep:
        seq = gemmi.cif.as_string(row[seq_col]).replace("\n", "").replace(" ", "").strip()
        for ch_id in gemmi.cif.as_string(row[strands_col]).split(","):
            chain_seqres[ch_id.strip()] = seq
    return chain_seqres


def prepare_protein_only_templates(
    template_ids: list[str],
    raw_mmcif_dir: Path,
    out_root: Path,
    kalign_bin: str,
    release_date_default: str = "2020-01-01",
) -> dict[str, Any]:
    """Strip ligands/waters from closed-conformation mmCIFs and build NS2B/NS3 A3M hits."""
    mmcif_dir = out_root / "mmcif_clean"
    tpl_dir = out_root / "templates"
    mmcif_dir.mkdir(parents=True, exist_ok=True)
    tpl_dir.mkdir(parents=True, exist_ok=True)

    prepared: dict[str, dict[str, str]] = {}
    release_dates: dict[str, dict[str, str]] = {}

    for pdb_id in template_ids:
        src_candidates = [
            raw_mmcif_dir / f"{pdb_id.lower()}.cif",
            raw_mmcif_dir / f"{pdb_id.upper()}.cif",
        ]
        src_cif = next((p for p in src_candidates if p.is_file()), None)
        if src_cif is None:
            print(f"[Template] Skipping {pdb_id}: mmCIF not found in {raw_mmcif_dir}")
            continue

        doc = gemmi.cif.read(str(src_cif))
        blk = doc.sole_block()
        atom_site = blk.find_mmcif_category("_atom_site.")
        grp_col = [i for i, t in enumerate(atom_site.tags) if t == "_atom_site.group_PDB"][0]
        n_before = len(atom_site)
        for idx in reversed(range(len(atom_site))):
            if atom_site[idx][grp_col] != "ATOM":
                del atom_site[idx]
        n_after = len(atom_site)

        dst_cif = mmcif_dir / f"{pdb_id.lower()}.cif"
        tmp_cif = dst_cif.with_suffix(".cif.tmp")
        tmp_cif.write_text(doc.as_string())
        os.replace(tmp_cif, dst_cif)

        st = gemmi.read_structure(str(dst_cif))
        for ch in st[0]:
            if len(ch.get_ligands()) != 0 or len(ch.get_waters()) != 0:
                raise RuntimeError(f"Template {pdb_id} chain {ch.name} retained HETATM records")

        chain_seqres = _extract_chain_seqres(blk)
        if "A" not in chain_seqres or "B" not in chain_seqres:
            print(f"[Template] Skipping {pdb_id}: chains A/B not both present in _entity_poly")
            continue

        a3m_ns2b = tpl_dir / f"ns2b_{pdb_id.lower()}.a3m"
        a3m_ns3 = tpl_dir / f"ns3_{pdb_id.lower()}.a3m"
        a3m_ns2b.write_text(make_a3m_hit(NS2B_SEQ, chain_seqres["A"], pdb_id, "A", kalign_bin))
        a3m_ns3.write_text(make_a3m_hit(NS3_SEQ, chain_seqres["B"], pdb_id, "B", kalign_bin))

        release_dates[pdb_id.lower()] = {"release_date": release_date_default}
        prepared[pdb_id.lower()] = {
            "pdb_id": pdb_id.lower(),
            "cif": str(dst_cif),
            "ns2b_a3m": str(a3m_ns2b),
            "ns3_a3m": str(a3m_ns3),
        }
        print(
            f"[Template] {pdb_id.lower()} protein-only CIF ({n_before}->{n_after} atoms), "
            f"A={len(chain_seqres['A'])} aa, B={len(chain_seqres['B'])} aa"
        )

    if not prepared:
        raise RuntimeError(f"No closed-conformation templates could be prepared from {raw_mmcif_dir}")

    rel_cache = tpl_dir / "release_date_cache.json"
    tmp_rel = rel_cache.with_suffix(".json.tmp")
    tmp_rel.write_text(json.dumps(release_dates, indent=2) + "\n")
    os.replace(tmp_rel, rel_cache)

    primary_id = "8a15" if "8a15" in prepared else next(iter(prepared.keys()))
    return {
        "primary_pdb": primary_id,
        "mmcif_dir": str(mmcif_dir),
        "release_date_cache": str(rel_cache),
        "templates": prepared,
        **prepared[primary_id],
    }


def build_verified_blind_sdf(name: str, smi: str, out_sdf: Path) -> dict[str, Any]:
    """Generate a 100% blind RDKit ETKDGv3 SDF verified against exact InChI stereochemistry."""
    tpl = Chem.MolFromSmiles(smi)
    if tpl is None:
        raise ValueError(f"Unparseable SMILES for {name}: {smi}")
    base_hfree = Chem.RemoveAllHs(tpl)

    last_err = ""
    for attempt, seed in enumerate((42, 101, 202, 303, 404, 505)):
        mol_h = Chem.AddHs(base_hfree)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useRandomCoords = attempt >= 2
        if attempt >= 2:
            params.ignoreSmoothingFailures = True
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid == -1:
            last_err = f"EmbedMolecule failed (seed={seed})"
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, confId=cid, maxIters=300)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, confId=cid, maxIters=300)
            except Exception:
                pass

        out_sdf.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_sdf.with_suffix(".sdf.tmp")
        writer = Chem.SDWriter(str(tmp))
        writer.write(mol_h, confId=cid)
        writer.close()

        rb = Chem.SDMolSupplier(str(tmp), removeHs=True, sanitize=True)[0]
        if rb is None:
            last_err = f"SDMolSupplier readback None (seed={seed})"
            tmp.unlink(missing_ok=True)
            continue
        rb = Chem.RemoveAllHs(rb)
        Chem.AssignStereochemistryFrom3D(rb)
        if rb.GetNumAtoms() != base_hfree.GetNumAtoms():
            last_err = f"atom count {rb.GetNumAtoms()} != {base_hfree.GetNumAtoms()}"
            tmp.unlink(missing_ok=True)
            continue
        if [a.GetAtomicNum() for a in rb.GetAtoms()] != [
            a.GetAtomicNum() for a in base_hfree.GetAtoms()
        ]:
            last_err = "element order mismatch"
            tmp.unlink(missing_ok=True)
            continue
        ident = check_identity(mol_pred=rb, mol_true=tpl)["results"]
        bad_id = [k for k, v in ident.items() if v is False]
        if bad_id:
            last_err = f"InChI identity mismatch (seed={seed}): {bad_id}"
            tmp.unlink(missing_ok=True)
            continue

        os.replace(tmp, out_sdf)
        n_chiral = sum(
            1
            for a in rb.GetAtoms()
            if a.GetChiralTag()
            in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        )
        n_ez = sum(
            1
            for b in rb.GetBonds()
            if b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ)
        )
        return {
            "n_heavy": rb.GetNumAtoms(),
            "n_chiral_tags": n_chiral,
            "n_ez_bonds": n_ez,
            "etkdg_seed": seed,
            "inchi_verified": True,
        }

    raise RuntimeError(f"Failed to build InChI-verified blind SDF for {name}: {last_err}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Prepare challenge manifest, blind ETKDGv3 SDFs, and closed-conformation templates."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML/JSON pipeline config.")
    ap.add_argument("--challenge-csv", type=Path, default=None, help="Challenge ligand CSV file.")
    ap.add_argument("--fasta", type=Path, default=None, help="NS2B-NS3 construct FASTA file.")
    ap.add_argument(
        "--templates-list",
        type=Path,
        default=None,
        help="File listing closed-conformation pre-cutoff PDB IDs (default: config/closed_templates.txt).",
    )
    ap.add_argument(
        "--template-mmcif-dir",
        type=Path,
        default=None,
        help="Directory containing source closed-conformation mmCIF files.",
    )
    ap.add_argument("--msa-dir", type=Path, default=None, help="Directory with paired/unpaired A3Ms.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for prepared inputs.")
    ap.add_argument("--kalign-bin", type=str, default=None, help="Path to kalign binary.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    challenge_csv = args.challenge_csv or resolve_path(
        cfg, "paths", "challenge_csv", default=REPO_ROOT / "data" / "inputs" / "openbind-blind-challenge-1-TEST-BLINDED.csv"
    )
    fasta_path = args.fasta or resolve_path(
        cfg, "paths", "construct_fasta", default=REPO_ROOT / "data" / "inputs" / "NS2B-NS3_construct.fasta"
    )
    templates_list = args.templates_list or resolve_path(
        cfg, "paths", "closed_templates_txt", default=REPO_ROOT / "config" / "closed_templates.txt"
    )
    raw_mmcif_dir = args.template_mmcif_dir or resolve_path(
        cfg, "paths", "raw_template_mmcif_dir", default=REPO_ROOT / "data" / "inputs" / "templates"
    )
    msa_dir = args.msa_dir or resolve_path(
        cfg, "paths", "msa_dir", default=REPO_ROOT / "data" / "inputs" / "msa"
    )
    out_dir = args.out_dir or resolve_path(
        cfg, "paths", "prepared_inputs_dir", default=REPO_ROOT / "work" / "prepared_inputs"
    )

    kalign_bin = resolve_kalign_bin(args.kalign_bin, cfg)
    verify_construct_fasta(fasta_path)

    template_ids = load_closed_template_ids(templates_list)
    tpl_info = prepare_protein_only_templates(
        template_ids=template_ids,
        raw_mmcif_dir=raw_mmcif_dir,
        out_root=out_dir,
        kalign_bin=kalign_bin,
    )

    with open(challenge_csv) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No ligand rows found in {challenge_csv}")

    sdf_dir = out_dir / "blind_sdf"
    sdf_dir.mkdir(parents=True, exist_ok=True)

    target_records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        name = row["Molecule_Name"].strip()
        smi = row["SMILES"].strip()
        sdf_p = sdf_dir / f"{name}.sdf"
        meta = build_verified_blind_sdf(name, smi, sdf_p)
        target_records.append(
            {
                "name": name,
                "smiles": smi,
                "blind_sdf": str(sdf_p),
                "template_pdb": tpl_info["primary_pdb"],
                "ns2b_a3m": tpl_info["ns2b_a3m"],
                "ns3_a3m": tpl_info["ns3_a3m"],
                **meta,
            }
        )
        if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
            print(f"[Blind SDF] {idx + 1}/{len(rows)} InChI-verified", flush=True)

    manifest = {
        "protein_chains": [
            {
                "name": "NS2B",
                "sequence": NS2B_SEQ,
                "unpairedMsaPath": str(msa_dir / "ns2b" / "non_pairing.a3m"),
                "pairedMsaPath": str(msa_dir / "ns2b" / "pairing.a3m"),
            },
            {
                "name": "NS3",
                "sequence": NS3_SEQ,
                "unpairedMsaPath": str(msa_dir / "ns3" / "non_pairing.a3m"),
                "pairedMsaPath": str(msa_dir / "ns3" / "pairing.a3m"),
            },
        ],
        "template_info": tpl_info,
        "targets": target_records,
    }

    out_manifest = out_dir / "manifest.json"
    tmp_manifest = out_manifest.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp_manifest, out_manifest)

    n_ch = sum(1 for r in target_records if r["n_chiral_tags"] > 0)
    n_ez = sum(1 for r in target_records if r["n_ez_bonds"] > 0)
    print(
        f"[DONE] Wrote {out_manifest} ({len(target_records)} InChI-verified blind SDFs; "
        f"chiral={n_ch}, ez={n_ez}, templates={len(tpl_info['templates'])})"
    )


if __name__ == "__main__":
    main()
