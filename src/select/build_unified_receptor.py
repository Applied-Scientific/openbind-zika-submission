#!/usr/bin/env python3
"""Build a frozen, sequence-aligned unified reference receptor for Mode-U scoring.

Constructs a complete 214-residue ligand-free Zika NS2B-NS3 receptor (Chain A: 46 aa
NS2B cofactor; Chain B: 168 aa NS3 protease; 1,626 heavy atoms including terminal OXT)
from a chosen crystal reference (e.g., 8A15 for drug-like ligands or 5H4I for fragments):
  1. Preserves exact crystal heavy-atom coordinates for every resolved residue/atom.
  2. Grafts any missing surface sidechain atoms or distal terminal/loop residues ONCE
     from a complete 214-residue closed-NS2B reference structure:
       - Partially resolved residues: local residue backbone (N, CA, C, O, CB) Kabsch
         alignment so grafted sidechain tips keep exact covalent geometry.
       - Distal unresolved loop segments (e.g. B:19-22): local flanking-anchor backbone
         Kabsch alignment for smooth peptide closure.
       - N/C-terminal overhangs: global chain CA Kabsch alignment.
  3. Verifies zero NaN/Inf/zero coordinates and audits active-site 10 A and 12 A crystal
     atom coverage around the catalytic triad and S1/S2/S3 subsites.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np

from src.common.config import load_config, resolve_path

try:
    from src.common.templates import ZIKA_NS2B_SEQ, ZIKA_NS3_SEQ
except Exception:
    ZIKA_NS2B_SEQ = "SMGKSVDMYIERAGDITWEKDAEVTGNSPRLDVALDESGDFSLVEE"
    ZIKA_NS3_SEQ = (
        "MKEVKKGETTDGVYRVMTRRLLGSTQVGVGVMQEGVFHTMWHVTKGAALRSGEGRLDPYWGDVKQDLVSYCGPWKLDAAW"
        "DGLSEVQLLAVPPGERAKNIQTLPGIFKTKDGDIGAVALDYPAGTSGSPILDKCGRVIGLYGNGVVIKNGSYVSAITQGK"
        "REEETPVE"
    )

AA1_TO_3: Dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

# Active-site core residues in canonical 0-based indexing:
# NS3 (B): His51(41), Asp75(65), Asp129-Ala131(119-121), Ser135(125), Gly151(141), Asn152(142), Tyr161(151)
# NS2B (A): Gly82-Asp83-Phe84 (37-39)
ACTIVE_SITE_CORE_B = (41, 65, 119, 120, 121, 125, 141, 142, 151)
ACTIVE_SITE_CORE_A = (37, 38, 39)


def kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute proper rotation R and translation t mapping P -> Q (P @ R.T + t ~ Q)."""
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    pm, qm = P64.mean(axis=0), Q64.mean(axis=0)
    H = (P64 - pm).T @ (Q64 - qm)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1.0
        R = Vt.T @ U.T
    t = qm - R @ pm
    return R, t


def _chain_amino_acids(model: gemmi.Model, chain_name: str) -> List[gemmi.Residue]:
    if chain_name in [c.name for c in model]:
        return [
            r
            for r in model[chain_name]
            if gemmi.find_tabulated_residue(r.name).is_amino_acid()
        ]
    return []


def _match_best_chain(model: gemmi.Model, target_seq3: Sequence[str], preferred_name: str) -> List[gemmi.Residue]:
    """Find the polymer chain best matching `target_seq3` by sequence alignment."""
    best_score = -1
    best_res: List[gemmi.Residue] = []
    for ch in model:
        aas = [r for r in ch if gemmi.find_tabulated_residue(r.name).is_amino_acid()]
        if not aas:
            continue
        tseq = [r.name.strip().upper() for r in aas]
        sm = difflib.SequenceMatcher(None, list(target_seq3), tseq, autojunk=False)
        matches = sum(b.size for b in sm.get_matching_blocks())
        bonus = 1 if ch.name == preferred_name else 0
        score = matches * 10 + bonus
        if score > best_score:
            best_score = score
            best_res = aas
    return best_res


def _find_internal_loop_transforms(
    ri_to_cryst: Dict[int, int],
    n_res: int,
    donor_res: Sequence[gemmi.Residue],
    cryst_res: Sequence[gemmi.Residue],
    default_R: np.ndarray,
    default_t: np.ndarray,
    flank_width: int = 4,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Build local flanking-anchor Kabsch transforms for any internal missing loop spans."""
    loop_xf: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    i = 0
    while i < n_res:
        if i in ri_to_cryst:
            i += 1
            continue
        j = i
        while j < n_res and j not in ri_to_cryst:
            j += 1
        # Only internal gaps (both flanks present) get local flanking alignment
        if i > 0 and j < n_res:
            flank_ris = [r for r in range(max(0, i - flank_width), i) if r in ri_to_cryst] + [
                r for r in range(j, min(n_res, j + flank_width)) if r in ri_to_cryst
            ]
            P_fl, Q_fl = [], []
            for ri in flank_ris:
                for an in ("N", "CA", "C"):
                    ad = donor_res[ri].find_atom(an, "*")
                    ac = cryst_res[ri_to_cryst[ri]].find_atom(an, "*")
                    if ad is not None and ac is not None:
                        P_fl.append([ad.pos.x, ad.pos.y, ad.pos.z])
                        Q_fl.append([ac.pos.x, ac.pos.y, ac.pos.z])
            if len(P_fl) >= 6:
                R_fl, t_fl = kabsch(np.asarray(P_fl), np.asarray(Q_fl))
                for k in range(i, j):
                    loop_xf[k] = (R_fl, t_fl)
            else:
                for k in range(i, j):
                    loop_xf[k] = (default_R, default_t)
        i = j
    return loop_xf


def build_unified_receptor(
    crystal_cif: Path,
    donor_cif: Path,
    out_dir: Path,
    receptor_name: str = "U_8A15_complete214",
    ns2b_seq: str = ZIKA_NS2B_SEQ,
    ns3_seq: str = ZIKA_NS3_SEQ,
    require_full_pocket_cov: bool = True,
) -> Dict[str, Any]:
    """Build and audit a unified 214-aa reference receptor from `crystal_cif` + `donor_cif`."""
    st_cryst = gemmi.read_structure(str(crystal_cif))
    st_cryst.remove_alternative_conformations()
    st_cryst.remove_hydrogens()

    st_donor = gemmi.read_structure(str(donor_cif))
    st_donor.remove_alternative_conformations()
    st_donor.remove_hydrogens()

    chain_specs = [
        ("A", [AA1_TO_3[c] for c in ns2b_seq]),
        ("B", [AA1_TO_3[c] for c in ns3_seq]),
    ]

    st_out = gemmi.Structure()
    st_out.name = receptor_name
    mdl = gemmi.Model("1")

    atom_records: List[Tuple[str, int, str, str, float, float, float, bool]] = []
    chain_ca_rmsd: Dict[str, float] = {}

    for ch_name, bseq in chain_specs:
        cryst_aas = _match_best_chain(st_cryst[0], bseq, ch_name)
        donor_aas = _match_best_chain(st_donor[0], bseq, ch_name)
        if not cryst_aas:
            raise ValueError(f"Crystal structure {crystal_cif} has no polymer chain matching {ch_name}.")
        if len(donor_aas) != len(bseq):
            raise ValueError(
                f"Donor chain {ch_name} length {len(donor_aas)} != canonical {len(bseq)} in {donor_cif}."
            )
        if [r.name.strip().upper() for r in donor_aas] != bseq:
            raise ValueError(f"Donor chain {ch_name} sequence does not match canonical Zika sequence.")

        tseq = [r.name.strip().upper() for r in cryst_aas]
        sm = difflib.SequenceMatcher(None, bseq, tseq, autojunk=False)
        ri_to_cryst: Dict[int, int] = {}
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace") and (i2 - i1) == (j2 - j1):
                for k in range(i2 - i1):
                    ri_to_cryst[i1 + k] = j1 + k

        # Global chain CA alignment: donor -> crystal
        P_ca, Q_ca = [], []
        for ri, ti in sorted(ri_to_cryst.items()):
            ad = donor_aas[ri].find_atom("CA", "*")
            ac = cryst_aas[ti].find_atom("CA", "*")
            if ad is not None and ac is not None:
                P_ca.append([ad.pos.x, ad.pos.y, ad.pos.z])
                Q_ca.append([ac.pos.x, ac.pos.y, ac.pos.z])
        P_ca_arr, Q_ca_arr = np.asarray(P_ca, dtype=np.float64), np.asarray(Q_ca, dtype=np.float64)
        R_ch, t_ch = kabsch(P_ca_arr, Q_ca_arr)
        ca_rmsd = float(np.sqrt(np.mean(np.sum((P_ca_arr @ R_ch.T + t_ch - Q_ca_arr) ** 2, axis=-1))))
        chain_ca_rmsd[ch_name] = round(ca_rmsd, 4)

        loop_xf = _find_internal_loop_transforms(
            ri_to_cryst=ri_to_cryst,
            n_res=len(bseq),
            donor_res=donor_aas,
            cryst_res=cryst_aas,
            default_R=R_ch,
            default_t=t_ch,
        )

        ch_new = gemmi.Chain(ch_name)
        for ri, rname in enumerate(bseq):
            rd = donor_aas[ri]
            r_new = gemmi.Residue()
            r_new.name = rname
            r_new.seqid = gemmi.SeqId(ri + 1, " ")

            d_atoms = {a.name.strip(): a for a in rd if a.element.atomic_number > 1}
            if ri in ri_to_cryst:
                rc = cryst_aas[ri_to_cryst[ri]]
                c_atoms = {a.name.strip(): a for a in rc if a.element.atomic_number > 1}

                shared_bb = [an for an in ("N", "CA", "C", "O", "CB") if an in c_atoms and an in d_atoms]
                if len(shared_bb) >= 3:
                    P_r = np.array(
                        [[d_atoms[an].pos.x, d_atoms[an].pos.y, d_atoms[an].pos.z] for an in shared_bb],
                        dtype=np.float64,
                    )
                    Q_r = np.array(
                        [[c_atoms[an].pos.x, c_atoms[an].pos.y, c_atoms[an].pos.z] for an in shared_bb],
                        dtype=np.float64,
                    )
                    R_res, t_res = kabsch(P_r, Q_r)
                else:
                    R_res, t_res = R_ch, t_ch

                for an, da in d_atoms.items():
                    a_new = da.clone()
                    if an in c_atoms:
                        pos = c_atoms[an].pos
                        xyz = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
                        from_c = True
                    else:
                        dxyz = np.array([da.pos.x, da.pos.y, da.pos.z], dtype=np.float64)
                        xyz = dxyz @ R_res.T + t_res
                        from_c = False
                    a_new.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    a_new.b_iso = 20.0 if from_c else 60.0
                    a_new.occ = 1.0
                    r_new.add_atom(a_new)
                    atom_records.append((ch_name, ri, rname, an, float(xyz[0]), float(xyz[1]), float(xyz[2]), from_c))
            else:
                use_R, use_t = loop_xf.get(ri, (R_ch, t_ch))
                for an, da in d_atoms.items():
                    a_new = da.clone()
                    dxyz = np.array([da.pos.x, da.pos.y, da.pos.z], dtype=np.float64)
                    xyz = dxyz @ use_R.T + use_t
                    a_new.pos = gemmi.Position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                    a_new.b_iso = 60.0
                    a_new.occ = 1.0
                    r_new.add_atom(a_new)
                    atom_records.append((ch_name, ri, rname, an, float(xyz[0]), float(xyz[1]), float(xyz[2]), False))

            ch_new.add_residue(r_new)
        mdl.add_chain(ch_new)

    st_out.add_model(mdl)
    st_out.setup_entities()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cif = out_dir / f"{receptor_name}.cif"
    st_out.make_mmcif_document().write_file(str(out_cif))

    coords = np.array([[r[4], r[5], r[6]] for r in atom_records], dtype=np.float64)
    from_crystal = np.array([r[7] for r in atom_records], dtype=bool)
    ch_arr = np.array([r[0] for r in atom_records])
    ri_arr = np.array([r[1] for r in atom_records], dtype=np.int32)
    rn_arr = np.array([r[2] for r in atom_records])
    an_arr = np.array([r[3] for r in atom_records])

    if not np.isfinite(coords).all():
        raise ValueError(f"Non-finite coordinates detected in {receptor_name}.")
    zero_n = int(np.sum(np.linalg.norm(coords, axis=-1) < 1e-6))
    if zero_n != 0:
        raise ValueError(f"{zero_n} zero-coordinates detected in {receptor_name}.")

    core_mask = (
        ((ch_arr == "B") & np.isin(ri_arr, ACTIVE_SITE_CORE_B))
        | ((ch_arr == "A") & np.isin(ri_arr, ACTIVE_SITE_CORE_A))
    )
    core_center = coords[core_mask].mean(axis=0)
    d_to_core = np.linalg.norm(coords - core_center, axis=-1)
    poc10_cov = float(from_crystal[d_to_core <= 10.0].mean())
    poc12_cov = float(from_crystal[d_to_core <= 12.0].mean())

    grafted_idx = np.where(~from_crystal)[0]
    if len(grafted_idx) > 0:
        d_grafted_min = float(d_to_core[grafted_idx].min())
        closest_g = grafted_idx[int(np.argmin(d_to_core[grafted_idx]))]
        closest_g_info = (
            f"{atom_records[closest_g][0]}:{atom_records[closest_g][1]} "
            f"{atom_records[closest_g][2]}.{atom_records[closest_g][3]} ({d_grafted_min:.2f} A)"
        )
    else:
        closest_g_info = "none (100% crystal)"

    out_npz = out_dir / f"{receptor_name}.npz"
    np.savez(
        out_npz,
        coords=coords,
        prot_coords_u=coords.astype(np.float32),
        from_crystal_atom=from_crystal,
        chain=ch_arr,
        res_idx=ri_arr,
        res_name=rn_arr,
        atom_name=an_arr,
    )

    audit = {
        "receptor_name": receptor_name,
        "crystal_cif": str(crystal_cif),
        "donor_cif": str(donor_cif),
        "cif_path": str(out_cif),
        "npz_path": str(out_npz),
        "n_residues": len(ns2b_seq) + len(ns3_seq),
        "n_heavy_atoms": int(len(atom_records)),
        "n_from_crystal": int(from_crystal.sum()),
        "n_grafted": int((~from_crystal).sum()),
        "global_crystal_cov": round(float(from_crystal.mean()), 4),
        "zero_coords": zero_n,
        "donor_to_crystal_ca_rmsd_A": chain_ca_rmsd,
        "active_site_10A_crystal_cov": round(poc10_cov, 4),
        "active_site_12A_crystal_cov": round(poc12_cov, 4),
        "closest_grafted_atom_to_active_site_center": closest_g_info,
    }
    audit_path = out_dir / f"{receptor_name}_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)

    if require_full_pocket_cov:
        assert poc10_cov == 1.0, f"Active-site 10 A crystal coverage < 1.0: {poc10_cov}"
        assert poc12_cov == 1.0, f"Active-site 12 A crystal coverage < 1.0: {poc12_cov}"
    return audit


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build a sequence-aligned unified reference receptor (e.g. U_8A15 or U_5H4I) for Mode-U scoring."
    )
    ap.add_argument("--config", type=Path, default=None, help="Path to repository config file.")
    ap.add_argument(
        "--preset",
        choices=("8a15", "5h4i", "custom"),
        default="8a15",
        help="Receptor preset (8a15 for drug-like ligands, 5h4i for fragments, custom).",
    )
    ap.add_argument("--crystal-cif", type=Path, default=None, help="Ligand-free reference crystal mmCIF.")
    ap.add_argument("--donor-cif", type=Path, default=None, help="Complete 214-aa closed-NS2B donor mmCIF.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for CIF, NPZ, and audit JSON.")
    ap.add_argument("--name", type=str, default=None, help="Output receptor prefix (e.g. U_8A15_complete214).")
    ap.add_argument("--ns2b-seq", type=str, default=ZIKA_NS2B_SEQ, help="Canonical NS2B sequence (Chain A).")
    ap.add_argument("--ns3-seq", type=str, default=ZIKA_NS3_SEQ, help="Canonical NS3 sequence (Chain B).")
    ap.add_argument(
        "--allow-partial-pocket-cov",
        action="store_true",
        help="Disable strict 100% active-site 10A/12A crystal coverage assertion.",
    )
    return ap.parse_args()


def _opt_path(cfg: Dict[str, Any], *keys: str) -> Optional[Path]:
    try:
        return resolve_path(cfg, *keys)
    except KeyError:
        return None


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    default_name = {
        "8a15": "U_8A15_complete214",
        "5h4i": "U_5H4I_complete214",
        "custom": "U_custom_complete214",
    }[args.preset]
    receptor_name = args.name or default_name

    crystal_key = f"crystal_{args.preset}_cif"
    crystal_cif = args.crystal_cif or _opt_path(cfg, "unified_receptor", crystal_key)
    donor_cif = args.donor_cif or _opt_path(cfg, "unified_receptor", "donor_214_cif")
    work_dir = _opt_path(cfg, "work_dir") or Path("work")
    out_dir = args.out_dir or _opt_path(cfg, "unified_receptor", "out_dir") or (work_dir / "unified_receptor")

    if crystal_cif is None or not crystal_cif.is_file():
        raise FileNotFoundError(f"Crystal reference mmCIF not found: {crystal_cif}")
    if donor_cif is None or not donor_cif.is_file():
        raise FileNotFoundError(f"Complete 214-aa donor mmCIF not found: {donor_cif}")

    build_unified_receptor(
        crystal_cif=crystal_cif,
        donor_cif=donor_cif,
        out_dir=out_dir,
        receptor_name=receptor_name,
        ns2b_seq=args.ns2b_seq,
        ns3_seq=args.ns3_seq,
        require_full_pocket_cov=not args.allow_partial_pocket_cov,
    )


if __name__ == "__main__":
    main()
