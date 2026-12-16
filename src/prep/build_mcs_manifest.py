#!/usr/bin/env python3
"""Build ring-complete, multi-donor crystal-consensus MCS conditioning manifests
strictly from pre-cutoff closed-conformation Zika NS2B-NS3 crystal templates.

Enforces non-tautological chemical and geometric invariants:
  1. Ring-complete exact-element/exact-bond-order MCS with heteroatom cap == 0
     and zero broken internal bonds.
  2. Strict pre-cutoff closed-conformation donor filtering (plus optional LOO
     exclusion on PDB ID, InChIKey-14, canonical non-isomeric SMILES, and Tc < 0.9999).
  3. Multi-donor crystal-consensus donor selection (Rule S: singleton-outlier switch
     when Donor-1 has 0 neighbors within 1.25 A and a >=2-crystal consensus cluster
     exists within the Tanimoto window).
  4. Non-tautological bond-length check in [0.95, 2.25] A for all mapped MCS atoms.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFMCS, rdFingerprintGenerator

from src.common.config import REPO_ROOT, load_config, resolve_path

RDLogger.DisableLog("rdApp.*")
MFGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_closed_template_set(path: Path | None) -> set[str] | None:
    """Load an optional allowlist of pre-cutoff closed-conformation PDB IDs."""
    if path is None or not path.is_file():
        return None
    out: set[str] = set()
    for raw in path.read_text().splitlines():
        tok = raw.split("#", 1)[0].strip().upper()
        if tok:
            out.add(tok)
    return out or None


def check_hetero_cap(
    mol_target: Chem.Mol, mol_donor: Chem.Mol, mapping: list[tuple[int, int]]
) -> int:
    """Return 1 if a protonated N/O donor atom increases heavy-atom degree in the target."""
    for ti, di in mapping:
        ad = mol_donor.GetAtomWithIdx(di)
        at = mol_target.GetAtomWithIdx(ti)
        if ad.GetAtomicNum() in (7, 8) and ad.GetTotalNumHs() > 0 and at.GetDegree() > ad.GetDegree():
            return 1
    return 0


def count_broken_internal_bonds(
    mol_target: Chem.Mol, mol_donor: Chem.Mol, mapping: list[tuple[int, int]]
) -> int:
    """Count target covalent bonds between mapped atoms that are absent in the donor."""
    mp = dict(mapping)
    broken = 0
    for bond in mol_target.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in mp and v in mp:
            if mol_donor.GetBondBetweenAtoms(mp[u], mp[v]) is None:
                broken += 1
    return broken


def enumerate_unique_mcs_mappings(
    mol_target: Chem.Mol,
    mol_donor: Chem.Mol,
    min_atoms: int = 6,
    max_unique: int = 12,
    timeout_s: int = 3,
) -> tuple[int, list[list[tuple[int, int]]]]:
    """Enumerate ring-complete MCS mappings deduplicated up to target automorphisms."""
    mcs = rdFMCS.FindMCS(
        [mol_target, mol_donor],
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrderExact,
        timeout=timeout_s,
    )
    if mcs.canceled or mcs.numAtoms < min_atoms:
        return 0, []
    patt = Chem.MolFromSmarts(mcs.smartsString)
    if patt is None:
        return 0, []
    ms_t = list(mol_target.GetSubstructMatches(patt, uniquify=False, maxMatches=128))
    ms_d = list(mol_donor.GetSubstructMatches(patt, uniquify=False, maxMatches=128))
    if not ms_t or not ms_d:
        return 0, []

    pair_sets = {tuple(sorted(zip(mt, md))) for mt in ms_t for md in ms_d}
    aut_t = list(
        mol_target.GetSubstructMatches(mol_target, uniquify=False, useChirality=True, maxMatches=128)
    )
    if not aut_t:
        aut_t = [tuple(range(mol_target.GetNumAtoms()))]

    seen: set[tuple[tuple[int, int], ...]] = set()
    umaps: list[list[tuple[int, int]]] = []
    for ps in sorted(pair_sets):
        canon = min(tuple(sorted((g[t_i], d_i) for t_i, d_i in ps)) for g in aut_t)
        if canon not in seen:
            seen.add(canon)
            umaps.append([(int(t_i), int(d_i)) for t_i, d_i in ps])
            if len(umaps) >= max_unique:
                break
    return int(mcs.numAtoms), umaps


def best_pair_rmsd(
    maps_a: list[dict[int, np.ndarray]], maps_b: list[dict[int, np.ndarray]], min_common: int = 6
) -> float:
    """Minimum coordinate RMSD over shared target atoms between two donor MCS map sets."""
    best = 999.0
    for ma in maps_a[:12]:
        ka = set(ma.keys())
        for mb in maps_b[:12]:
            common = sorted(ka & set(mb.keys()))
            if len(common) < min_common:
                continue
            xa = np.array([ma[i] for i in common], dtype=np.float64)
            xb = np.array([mb[i] for i in common], dtype=np.float64)
            rmsd = float(np.sqrt(np.mean(np.sum((xa - xb) ** 2, axis=1))))
            if rmsd < best:
                best = rmsd
    return best


def verify_mcs_bond_lengths(
    ref_mol: Chem.Mol, pos_map: dict[int, np.ndarray], target_id: str
) -> None:
    """Assert physically valid covalent bond lengths among mapped MCS atoms."""
    for bond in ref_mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if u in pos_map and v in pos_map:
            bl = float(np.linalg.norm(pos_map[u] - pos_map[v]))
            if not (0.95 <= bl <= 2.25):
                raise ValueError(
                    f"{target_id}: invalid MCS bond length {bl:.3f} A between atoms {u}-{v}"
                )


def compute_pocket_ca_anchors(
    ref_cif: Path, donor_xyz_list: list[np.ndarray], radius_a: float = 12.5
) -> tuple[np.ndarray, list[int], list[list[float]]]:
    """Compute canonical active-site NS3 (chain B) CA anchor indices and coordinates."""
    coms = [xyz.mean(axis=0) for xyz in donor_xyz_list]
    pocket_center = np.mean(coms, axis=0)
    st = gemmi.read_structure(str(ref_cif))
    st.remove_alternative_conformations()
    ns3_pocket_ri0: list[int] = []
    ns3_pocket_ca_xyz: list[list[float]] = []
    for ri0, res in enumerate(st[0]["B"].get_polymer()):
        p = res["CA"][0].pos
        xyz = np.array([p.x, p.y, p.z], dtype=np.float64)
        if float(np.linalg.norm(xyz - pocket_center)) <= radius_a:
            ns3_pocket_ri0.append(ri0)
            ns3_pocket_ca_xyz.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
    return pocket_center, ns3_pocket_ri0, ns3_pocket_ca_xyz


def load_donor_pool(
    donor_library_path: Path, closed_pdbs: set[str] | None
) -> dict[str, dict[str, Any]]:
    """Load pre-cutoff active-site closed-conformation crystal donor library."""
    if donor_library_path.suffix == ".pkl":
        with open(donor_library_path, "rb") as fh:
            raw = pickle.load(fh)
    else:
        raw = json.loads(donor_library_path.read_text())

    donors_pool: dict[str, dict[str, Any]] = {}
    for key, entry in raw.items():
        if not entry.get("is_precutoff", True) or not entry.get("active_core", True):
            continue
        pdb = str(entry.get("pdb", key.split("_")[0])).upper()
        if closed_pdbs is not None and pdb not in closed_pdbs:
            continue

        mol = None
        if entry.get("lig_sdf") and Path(entry["lig_sdf"]).is_file():
            suppl = Chem.SDMolSupplier(str(entry["lig_sdf"]), removeHs=True, sanitize=True)
            mol = suppl[0] if len(suppl) > 0 else None
        if mol is None and entry.get("smiles"):
            mol = Chem.RemoveAllHs(Chem.MolFromSmiles(entry["smiles"]))
        xyz_key = "xyz_ref" if "xyz_ref" in entry else "xyz_8a15"
        if mol is None or xyz_key not in entry:
            continue
        xyz = np.asarray(entry[xyz_key], dtype=np.float64)
        if mol.GetNumHeavyAtoms() != len(xyz):
            continue

        donors_pool[key] = {
            "label": key,
            "mol": mol,
            "fp": MFGEN.GetFingerprint(mol),
            "xyz": xyz,
            "pdb": pdb,
            "ik14": str(entry.get("ik14", "")),
            "canon_ns": str(entry.get("canon_ns", "")),
        }
    return donors_pool


def build_target_mcs_entry(
    target_id: str,
    smiles: str,
    donors_pool: dict[str, dict[str, Any]],
    *,
    target_pdb: str = "",
    target_ik14: str = "",
    target_canon_ns: str = "",
    enforce_loo: bool = False,
    min_mcs_atoms: int = 6,
    max_donors: int = 5,
    consensus_rmsd: float = 1.25,
    tc_floor: float = 0.35,
    tc_window: float = 0.12,
) -> dict[str, Any]:
    """Select ring-complete cap=0 multi-donor crystal MCS and apply Rule-S consensus switch."""
    ref_mol = Chem.RemoveAllHs(Chem.MolFromSmiles(smiles))
    if ref_mol is None:
        raise ValueError(f"Unparseable SMILES for {target_id}: {smiles}")
    n_heavy = ref_mol.GetNumHeavyAtoms()
    t_fp = MFGEN.GetFingerprint(ref_mol)

    scored: list[tuple[float, str]] = []
    for dk, dv in donors_pool.items():
        if enforce_loo:
            if dk == target_id:
                continue
            if target_pdb and dv["pdb"] == target_pdb.upper():
                continue
            if target_ik14 and dv["ik14"] and dv["ik14"] == target_ik14:
                continue
            if target_canon_ns and dv["canon_ns"] and dv["canon_ns"] == target_canon_ns:
                continue
        tc = float(DataStructs.TanimotoSimilarity(t_fp, dv["fp"]))
        if enforce_loo and tc >= 0.9999:
            continue
        scored.append((tc, dk))
    scored.sort(reverse=True)

    seen_pdb: set[str] = set()
    top_donors: list[dict[str, Any]] = []
    for tc, dk in scored:
        dv = donors_pool[dk]
        pdb = dv["pdb"]
        if pdb in seen_pdb:
            continue
        if tc < tc_floor and len(top_donors) >= 1:
            break
        n_mcs, umaps = enumerate_unique_mcs_mappings(
            ref_mol, dv["mol"], min_atoms=min_mcs_atoms, max_unique=8
        )
        if n_mcs < min_mcs_atoms or not umaps:
            continue
        valid_umaps = [
            mp
            for mp in umaps
            if check_hetero_cap(ref_mol, dv["mol"], mp) == 0
            and count_broken_internal_bonds(ref_mol, dv["mol"], mp) == 0
        ]
        if not valid_umaps:
            continue

        coord_maps: list[dict[int, np.ndarray]] = []
        for mp in valid_umaps:
            pos_map = {int(ti): dv["xyz"][int(di)] for ti, di in mp}
            try:
                verify_mcs_bond_lengths(ref_mol, pos_map, target_id)
            except ValueError:
                continue
            coord_maps.append(pos_map)
        if not coord_maps:
            continue

        top_donors.append(
            {
                "donor_label": dk,
                "donor_pdb": pdb,
                "donor_tc": round(tc, 4),
                "n_mcs": int(n_mcs),
                "cov": round(float(n_mcs) / max(1, n_heavy), 4),
                "maps": coord_maps,
            }
        )
        seen_pdb.add(pdb)
        if len(top_donors) >= max_donors:
            break

    k_found = len(top_donors)
    if k_found == 0:
        return {
            "target_id": target_id,
            "smiles": smiles,
            "n_heavy": n_heavy,
            "is_frag": n_heavy < 18,
            "donor_label": None,
            "donor_pdb": None,
            "donor_tc": 0.0,
            "n_mcs": 0,
            "cov": 0.0,
            "d1_cov": 0.0,
            "d1_nbrs": 0,
            "dc_nbrs": 0,
            "dcons_switched": False,
            "mcs_ref_idx": [],
            "mcs_xyz_8a15": [],
            "top3_distinct_pdb_donors": [],
        }

    dmat = np.zeros((k_found, k_found), dtype=np.float64)
    for i in range(k_found):
        for j in range(i + 1, k_found):
            dmat[i, j] = dmat[j, i] = best_pair_rmsd(
                top_donors[i]["maps"], top_donors[j]["maps"], min_common=min_mcs_atoms
            )

    eff_floor = max(tc_floor, top_donors[0]["donor_tc"] - tc_window)
    eligible = [i for i in range(k_found) if top_donors[i]["donor_tc"] >= eff_floor]
    d1_nbrs = sum(1 for j in eligible if dmat[0, j] <= consensus_rmsd)

    best_i = 0
    best_nbrs = d1_nbrs
    if d1_nbrs == 1:
        scores: list[tuple[int, float, float, int, int]] = []
        for i in eligible:
            nbrs = [j for j in eligible if dmat[i, j] <= consensus_rmsd]
            if len(nbrs) >= 2:
                w_sum = sum(top_donors[j]["donor_tc"] ** 2 for j in nbrs)
                scores.append((len(nbrs), w_sum, top_donors[i]["donor_tc"], -i, i))
        if scores:
            best_s = max(scores)
            best_i = best_s[4]
            best_nbrs = best_s[0]

    switched = best_i != 0
    chosen_donor = top_donors[best_i]
    nbrs = [j for j in eligible if j != best_i and dmat[best_i, j] <= consensus_rmsd]

    chosen_map = chosen_donor["maps"][0]
    if nbrs and len(chosen_donor["maps"]) > 1:
        best_score = 999.0
        for cand_map in chosen_donor["maps"]:
            sc = float(
                np.mean(
                    [
                        best_pair_rmsd([cand_map], top_donors[j]["maps"], min_common=min_mcs_atoms)
                        for j in nbrs
                    ]
                )
            )
            if sc < best_score:
                best_score = sc
                chosen_map = cand_map

    verify_mcs_bond_lengths(ref_mol, chosen_map, target_id)
    mcs_ref_idx = sorted(chosen_map.keys())
    mcs_xyz = [chosen_map[i].tolist() for i in mcs_ref_idx]

    top3_out: list[dict[str, Any]] = []
    ordered_indices = [best_i] + [i for i in range(k_found) if i != best_i]
    for rank_idx in ordered_indices[:3]:
        dn = top_donors[rank_idx]
        mp0 = chosen_map if rank_idx == best_i else dn["maps"][0]
        r_idx = sorted(mp0.keys())
        top3_out.append(
            {
                "donor_label": dn["donor_label"],
                "donor_pdb": dn["donor_pdb"],
                "donor_tc": dn["donor_tc"],
                "n_mcs": len(r_idx),
                "cov": round(len(r_idx) / max(1, n_heavy), 4),
                "mcs_ref_idx": r_idx,
                "mcs_xyz_8a15": [mp0[i].tolist() for i in r_idx],
            }
        )

    return {
        "target_id": target_id,
        "smiles": smiles,
        "n_heavy": n_heavy,
        "is_frag": n_heavy < 18,
        "d1_orig_donor_label": top_donors[0]["donor_label"],
        "d1_orig_tc": top_donors[0]["donor_tc"],
        "d1_nbrs": int(d1_nbrs),
        "dc_nbrs": int(best_nbrs),
        "dcons_switched": bool(switched),
        "donor_label": chosen_donor["donor_label"],
        "donor_pdb": chosen_donor["donor_pdb"],
        "donor_tc": chosen_donor["donor_tc"],
        "n_mcs": len(mcs_ref_idx),
        "cov": round(len(mcs_ref_idx) / max(1, n_heavy), 4),
        "d1_cov": round(len(mcs_ref_idx) / max(1, n_heavy), 4),
        "mcs_ref_idx": mcs_ref_idx,
        "mcs_xyz_8a15": mcs_xyz,
        "top3_distinct_pdb_donors": top3_out,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build ring-complete multi-donor crystal-consensus MCS conditioning manifest."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to YAML/JSON pipeline config.")
    ap.add_argument(
        "--targets-manifest",
        type=Path,
        default=None,
        help="Prepared targets manifest JSON (from prepare_inputs.py).",
    )
    ap.add_argument(
        "--donor-library",
        type=Path,
        default=None,
        help="Aligned pre-cutoff crystal donor library (.pkl or .json).",
    )
    ap.add_argument(
        "--closed-templates",
        type=Path,
        default=None,
        help="Closed-conformation pre-cutoff PDB ID allowlist (default: config/closed_templates.txt).",
    )
    ap.add_argument(
        "--ref-cif",
        type=Path,
        default=None,
        help="Reference closed-conformation mmCIF for active-site NS3 CA anchors.",
    )
    ap.add_argument("--out-json", type=Path, default=None, help="Output MCS manifest JSON path.")
    ap.add_argument("--loo", action="store_true", help="Enable strict leave-one-out donor exclusion.")
    ap.add_argument("--min-mcs-atoms", type=int, default=6)
    ap.add_argument("--max-donors", type=int, default=5)
    ap.add_argument("--consensus-rmsd", type=float, default=1.25)
    ap.add_argument("--tc-floor", type=float, default=0.35)
    ap.add_argument("--tc-window", type=float, default=0.12)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    targets_manifest = args.targets_manifest or resolve_path(
        cfg, "paths", "prepared_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "manifest.json"
    )
    donor_library = args.donor_library or resolve_path(
        cfg, "paths", "donor_library", default=REPO_ROOT / "data" / "inputs" / "xtal_aligned_8a15.pkl"
    )
    closed_templates_txt = args.closed_templates or resolve_path(
        cfg, "paths", "closed_templates_txt", default=REPO_ROOT / "config" / "closed_templates.txt"
    )
    ref_cif = args.ref_cif or resolve_path(
        cfg, "paths", "reference_closed_cif", default=REPO_ROOT / "work" / "prepared_inputs" / "mmcif_clean" / "8a15.cif"
    )
    out_json = args.out_json or resolve_path(
        cfg, "paths", "mcs_manifest", default=REPO_ROOT / "work" / "prepared_inputs" / "mcs_manifest.json"
    )

    closed_pdbs = load_closed_template_set(closed_templates_txt)
    donors_pool = load_donor_pool(donor_library, closed_pdbs=closed_pdbs)
    if not donors_pool:
        raise RuntimeError(f"No valid pre-cutoff closed-conformation donors loaded from {donor_library}")

    pocket_center, ns3_pocket_ri0, ns3_pocket_ca_xyz = compute_pocket_ca_anchors(
        ref_cif, [dv["xyz"] for dv in donors_pool.values()], radius_a=12.5
    )

    raw_targets = json.loads(targets_manifest.read_text())
    target_list = raw_targets.get("targets", raw_targets.get("blind_400", raw_targets))
    if isinstance(target_list, dict):
        target_list = [{"name": k, **v} for k, v in target_list.items()]

    records: list[dict[str, Any]] = []
    n_switched = 0
    for rec in target_list:
        tid = str(rec.get("target_id", rec.get("name", rec.get("label"))))
        smi = str(rec.get("smiles_opendde", rec.get("smiles")))
        entry = build_target_mcs_entry(
            target_id=tid,
            smiles=smi,
            donors_pool=donors_pool,
            target_pdb=str(rec.get("pdb", "")),
            target_ik14=str(rec.get("ik14", "")),
            target_canon_ns=str(rec.get("canon_ns", "")),
            enforce_loo=args.loo,
            min_mcs_atoms=args.min_mcs_atoms,
            max_donors=args.max_donors,
            consensus_rmsd=args.consensus_rmsd,
            tc_floor=args.tc_floor,
            tc_window=args.tc_window,
        )
        if rec.get("blind_sdf"):
            entry["blind_sdf"] = str(rec["blind_sdf"])
        if entry["dcons_switched"]:
            n_switched += 1
        records.append(entry)

    out_obj = {
        "meta": {
            "n_targets": len(records),
            "n_donors_pool": len(donors_pool),
            "n_dcons_switched": n_switched,
            "enforce_loo": bool(args.loo),
            "dcons_rule": "singleton_outlier_d1_nbrs1_dc_nbrs2",
            "consensus_rmsd_A": float(args.consensus_rmsd),
            "ref_cif": str(ref_cif),
            "pocket_center_8a15": pocket_center.tolist(),
            "ns3_pocket_ri0": ns3_pocket_ri0,
            "ns3_pocket_ca_xyz_8a15": ns3_pocket_ca_xyz,
        },
        "targets": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_json.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(out_obj, indent=2) + "\n")
    os.replace(tmp_out, out_json)
    print(
        f"[DONE] Saved {out_json}: {len(records)} targets | donors={len(donors_pool)} | "
        f"pocket_CAs={len(ns3_pocket_ri0)} | dcons_switched={n_switched}"
    )


if __name__ == "__main__":
    main()
