#!/usr/bin/env python3
"""Build the method-v2 test set from the recovered Ostrov supplementary tables.

Writes YAML fragments to stdout. The chemotype label is assigned here, once,
and then frozen into the pre-registration, so the definition a reader checks is
the list of compounds and not a pattern they have to re-evaluate.
"""
import csv
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

D = "data"
# Three or more N-CH2-N aminal bridges inside rings: the methenamine
# (tetraazaadamantane) cage that Ostrov et al. call the "tetraaza core" and
# from which TATD, their nanomolar blocker, is drawn. A plain azamacrocycle or
# a DABCO salt has N-CH2-CH2-N and does not match.
AMINAL = Chem.MolFromSmarts("[#7;R][CH2;R][#7;R]")

props = {r["CID"]: r for r in csv.DictReader(open(f"{D}/pubchem_props.csv"))}
rows = [r for r in csv.DictReader(open(f"{D}/ostrov_supp_tables.psv"), delimiter="|")]


def largest_fragment(smiles: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return max(frags, key=lambda f: f.GetNumHeavyAtoms())


def is_aza_cage(mol: Chem.Mol) -> bool:
    return len(mol.GetSubstructMatches(AMINAL)) >= 3


def slug(title: str, nsc: str) -> str:
    base = "".join(c if c.isalnum() else "-" for c in title.lower())
    base = "-".join(p for p in base.split("-") if p)[:40].strip("-")
    return f"nsc{nsc}-{base}" if base else f"nsc{nsc}"


print("# --- P6 selections from Ostrov et al. 2018, Supplemental Table 3 ---")
cage = other = 0
for r in rows:
    if r["table"] != "6":
        continue
    p = props[r["pubchem_cid"]]
    mol = largest_fragment(p["SMILES"])
    if mol is None:
        print(f"# SKIPPED unparseable CID {r['pubchem_cid']}", file=sys.stderr)
        continue
    smi = Chem.MolToSmiles(mol)
    is_tatd = r["nsc"] == "4436"
    chemo = "aza-cage" if is_aza_cage(mol) else "other-p6-selection"
    cage += chemo == "aza-cage"
    other += chemo != "aza-cage"
    ident = "tatd" if is_tatd else slug(p["Title"], r["nsc"])
    if is_tatd:
        label, evidence = "active", (
            "TATD, 1,3,6,8-tetraaza-tricyclo[4.4.1.1(3,8)]dodecane; nanomolar "
            "IC50 against DQ8-restricted insulin and gliadin TCRs, binds the "
            "peptide-DQ8 complex directly (Ostrov 2018, Fig 2B)"
        )
    else:
        label, evidence = "unknown", (
            f"selected for P6 by DOCK 5.1.0/AMBER, score {r['dock_score']}, "
            f"rank {r['overall_rank']} of 139,735; 109 of the 142 compounds "
            "tested across all four pockets blocked T-cell responses at 100 uM, "
            "but which 109 is not reported (Ostrov 2018, Suppl. Table 3)"
        )
    print(f"- id: {ident}")
    print(f"  smiles: {smi}")
    print(f"  label: {label}")
    print(f"  chemotype: {chemo}")
    print(f"  published_dock_score: {r['dock_score']}")
    print(f"  published_rank: {r['overall_rank']}")
    print(f"  nsc: '{r['nsc']}'")
    print(f"  pubchem_cid: '{r['pubchem_cid']}'")
    print(f"  evidence: >-\n    {evidence}")
print(f"# aza-cage: {cage}, other P6 selections: {other}", file=sys.stderr)
