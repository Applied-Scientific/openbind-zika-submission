"""Ligand bonds from the ground-truth SMILES, for OST and PoseBusters.

Adapted from the OpenBind Challenge 1 validation utilities (Apache-2.0).

Every ligand in a submission is a residue named ``LIG``, which isn't in
OpenStructure's compound library, and PDB files from structure-prediction tools
have no ``CONECT`` records. So both OST and RDKit guess the ligand's bonds from
interatomic distances. That guess goes wrong for strained rings: in an azetidine,
cyclobutane or some five-membered aromatics, the two atoms across the ring can sit
closer than OST's bonding cutoff (about 2.08 A for carbon), and a bond that doesn't
exist is added. When it is added in one structure but not the other (the reference
and the prediction are different conformations), the two ligand graphs no longer
match, both OST scorers find no assignment, and the compound scores as
unscoreable.

This module takes the bonds from the SMILES instead: the ligand atoms are read
from the PDB, matched to the SMILES, given the SMILES' bonds and bond orders, and
handed to OST with explicit connectivity. The same bond orders are used for
PoseBusters, whose geometry and energy checks need them.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

try:
    from loguru import logger
except ImportError:
    logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from rdkit import Chem  # type: ignore[import]

LIGAND_RESNAME = "LIG"

# A bond in the PDB ligand that isn't in the SMILES is treated as guessed across a
# strained ring, and removed, only if it is longer than this many times the sum
# of the two atoms' covalent radii (1.15 x 1.52 = 1.75 A for C-C). Real bonds are
# shorter; the false bonds OpenStructure and RDKit add are about 1.9-2.1 A.
FALSE_BOND_FACTOR = 1.15


def assign_bond_orders_from_template(refmol: Chem.Mol, mol: Chem.Mol) -> Chem.Mol:
    """Give ``mol`` exactly the bonds and bond orders of ``refmol``.

    Like ``AllChem.AssignBondOrdersFromTemplate``, with three differences that
    matter for ligands read from PDB files:

    * Every topological match is tried, not just the first. A locally symmetric
      ring (an NH-pyrrole read either way round) can match in several ways, and
      only some give a valid Kekule structure. The first match that sanitizes is
      kept.
    * Matching happens on heavy atoms. A PDB ligand may carry explicit hydrogens
      that the SMILES has as implicit counts; copying the SMILES' hydrogen counts
      onto atoms that already have hydrogen neighbours double-counts them and
      raises valence errors.
    * A bond in ``mol`` that isn't in ``refmol`` is removed if it is stretched
      (longer than ``FALSE_BOND_FACTOR`` times the sum of the two atoms' covalent
      radii, about 1.75 A for C-C). That is a bond guessed from distances across a
      strained ring, about 1.9-2.1 A long. An extra bond of normal length is real,
      so the match is rejected.

    No bond is ever added: a substructure match only succeeds when every bond of
    ``refmol`` is already in ``mol``.
    """
    from rdkit import Chem

    periodic_table = Chem.GetPeriodicTable()
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetIntProp("_origIdx", atom.GetIdx())
    mol_noh = Chem.RemoveHs(mol, sanitize=False)
    heavy_to_orig = [atom.GetIntProp("_origIdx") for atom in mol_noh.GetAtoms()]

    if mol_noh.GetNumAtoms() != refmol.GetNumAtoms():
        raise ValueError(
            f"Ligand has {mol_noh.GetNumAtoms()} heavy atoms but the SMILES has "
            f"{refmol.GetNumAtoms()}"
        )

    flat_ref, flat_mol = Chem.Mol(refmol), Chem.Mol(mol_noh)
    for flat in (flat_ref, flat_mol):
        for bond in flat.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        for atom in flat.GetAtoms():
            atom.SetFormalCharge(0)
            atom.SetIsAromatic(False)
    matches = flat_mol.GetSubstructMatches(flat_ref, uniquify=False, maxMatches=1000)
    if not matches:
        raise ValueError("The ligand's atoms don't match the SMILES")

    assigned = None
    errors: list[str] = []
    for match in matches:
        candidate = Chem.RWMol(mol_noh)
        ref_edges = {
            frozenset((match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]))
            for b in refmol.GetBonds()
        }
        positions = mol_noh.GetConformer().GetPositions()
        real_extra_bond = None
        for bond in list(candidate.GetBonds()):
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if frozenset((a1, a2)) in ref_edges:
                continue
            length = float(((positions[a1] - positions[a2]) ** 2).sum() ** 0.5)
            normal = sum(
                periodic_table.GetRcovalent(candidate.GetAtomWithIdx(i).GetAtomicNum())
                for i in (a1, a2)
            )
            if length <= FALSE_BOND_FACTOR * normal:
                real_extra_bond = (a1, a2, length)
                break
            candidate.RemoveBond(a1, a2)
        if real_extra_bond is not None:
            errors.append(
                "bond between atoms {} and {} ({:.2f} A) is not in the SMILES".format(
                    *real_extra_bond
                )
            )
            continue
        for ref_bond in refmol.GetBonds():
            a1, a2 = match[ref_bond.GetBeginAtomIdx()], match[ref_bond.GetEndAtomIdx()]
            if candidate.GetBondBetweenAtoms(a1, a2) is None:
                candidate.AddBond(a1, a2, ref_bond.GetBondType())
            bond = candidate.GetBondBetweenAtoms(a1, a2)
            bond.SetBondType(ref_bond.GetBondType())
            bond.SetIsAromatic(ref_bond.GetIsAromatic())
        for ref_atom in refmol.GetAtoms():
            atom = candidate.GetAtomWithIdx(match[ref_atom.GetIdx()])
            atom.SetIsAromatic(ref_atom.GetIsAromatic())
            atom.SetFormalCharge(ref_atom.GetFormalCharge())
            atom.SetNumExplicitHs(ref_atom.GetNumExplicitHs())
            atom.SetNoImplicit(False)
        try:
            heavy = candidate.GetMol()
            Chem.SanitizeMol(heavy)
        except Exception as exc:  # noqa: BLE001 - try the next match
            errors.append(str(exc))
            continue
        assigned = heavy
        break

    if assigned is None:
        raise ValueError(
            f"None of the {len(matches)} matches to the SMILES sanitized: "
            + "; ".join(sorted(set(errors)))
        )

    if mol.GetNumAtoms() == assigned.GetNumAtoms():
        return assigned

    result = Chem.RWMol(mol)
    heavy_orig = set(heavy_to_orig)
    heavy_bonds = {
        frozenset(
            (heavy_to_orig[b.GetBeginAtomIdx()], heavy_to_orig[b.GetEndAtomIdx()])
        )
        for b in assigned.GetBonds()
    }
    for bond in list(result.GetBonds()):
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (
            a1 in heavy_orig
            and a2 in heavy_orig
            and frozenset((a1, a2)) not in heavy_bonds
        ):
            result.RemoveBond(a1, a2)
    for heavy_bond in assigned.GetBonds():
        a1 = heavy_to_orig[heavy_bond.GetBeginAtomIdx()]
        a2 = heavy_to_orig[heavy_bond.GetEndAtomIdx()]
        if result.GetBondBetweenAtoms(a1, a2) is None:
            result.AddBond(a1, a2, heavy_bond.GetBondType())
        bond = result.GetBondBetweenAtoms(a1, a2)
        bond.SetBondType(heavy_bond.GetBondType())
        bond.SetIsAromatic(heavy_bond.GetIsAromatic())
    for heavy_atom in assigned.GetAtoms():
        atom = result.GetAtomWithIdx(heavy_to_orig[heavy_atom.GetIdx()])
        atom.SetIsAromatic(heavy_atom.GetIsAromatic())
        atom.SetFormalCharge(heavy_atom.GetFormalCharge())
        atom.SetNumExplicitHs(0)
    final = result.GetMol()
    Chem.SanitizeMol(final)
    return final


def ligands_from_pdb(pdb_path: str, smiles: str) -> list[Chem.Mol] | None:
    """Read each ``LIG`` residue in a PDB file, with bonds from ``smiles``."""
    from rdkit import Chem

    template = Chem.MolFromSmiles(smiles)
    if template is None:
        logger.warning(f"Could not parse SMILES {smiles!r} for {pdb_path}")
        return None
    complex_mol = Chem.MolFromPDBFile(pdb_path, removeHs=False, sanitize=False)
    if complex_mol is None:
        logger.warning(f"RDKit could not read {pdb_path}")
        return None

    residues: dict[tuple[str, int, str], list[int]] = {}
    for atom in complex_mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is not None and info.GetResidueName().strip() == LIGAND_RESNAME:
            key = (info.GetChainId(), info.GetResidueNumber(), info.GetInsertionCode())
            residues.setdefault(key, []).append(atom.GetIdx())
    if not residues:
        logger.warning(f"No {LIGAND_RESNAME} residue in {pdb_path}")
        return None

    ligands = []
    for key, atom_indices in residues.items():
        keep = set(atom_indices)
        ligand = Chem.RWMol(complex_mol)
        for idx in sorted(range(ligand.GetNumAtoms()), reverse=True):
            if idx not in keep:
                ligand.RemoveAtom(idx)
        try:
            ligands.append(assign_bond_orders_from_template(template, ligand.GetMol()))
        except Exception as exc:  # noqa: BLE001 - caller falls back on None
            logger.warning(
                f"Could not give {LIGAND_RESNAME} residue {key} in {pdb_path} "
                f"the bonds of {smiles!r}: {exc}"
            )
            return None
    return ligands


def ost_ligand(mol: Chem.Mol, chain_name: str) -> Any:
    """Convert an RDKit ligand to an OST entity with explicit bond connectivity."""
    from ost import io, mol as ost_mol  # type: ignore[import]
    from rdkit import Chem

    entity = io.SDFStrToEntity(Chem.MolToMolBlock(Chem.RemoveHs(mol)))
    entity = ost_mol.CreateEntityFromView(entity.Select("ele!=H"), False)
    editor = entity.EditXCS()
    editor.RenameChain(entity.chains[0], chain_name)
    editor.RenameResidue(entity.residues[0], LIGAND_RESNAME)
    editor.UpdateICS()
    return entity
