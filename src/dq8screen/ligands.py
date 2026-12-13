"""SMILES to docking-ready PDBQT.

Deterministic on purpose: the same SMILES and the same seed must give the same
input geometry on every volunteer's machine, or scores are not comparable and
the verification step has nothing to compare.
"""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy

RDLogger.DisableLog("rdApp.*")


class LigandError(RuntimeError):
    pass


def embed(smiles: str, seed: int = 42) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise LigandError(f"unparseable SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise LigandError(f"could not embed a 3D conformer for {smiles!r}")
    # MMFF is not available for every element; UFF is the fallback, recorded in
    # the result so a reader knows which was used.
    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol)
        mol.SetProp("_forcefield", "MMFF94")
    else:
        AllChem.UFFOptimizeMolecule(mol)
        mol.SetProp("_forcefield", "UFF")
    return mol


def to_pdbqt(smiles: str, dest: Path, seed: int = 42) -> dict:
    mol = embed(smiles, seed=seed)
    setups = MoleculePreparation().prepare(mol)
    if not setups:
        raise LigandError(f"meeko produced no setup for {smiles!r}")
    text, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise LigandError(f"meeko refused {smiles!r}: {err}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text)
    heavy = mol.GetNumHeavyAtoms()
    return {
        "canonical_smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "heavy_atoms": heavy,
        "rotatable_bonds": sum(
            1 for line in text.splitlines() if line.startswith("BRANCH")
        ),
        "forcefield": mol.GetProp("_forcefield"),
    }
