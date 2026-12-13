#!/usr/bin/env python3
"""Fetch PubChem properties for the CIDs in the Ostrov supplementary tables."""
import csv
import sys
import time
import urllib.request

SRC = "data/ostrov_supp_tables.psv"
OUT = "data/pubchem_props.csv"
PROPS = "Title,SMILES,MolecularFormula,MolecularWeight,HeavyAtomCount,XLogP,TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,Charge"

cids = []
with open(SRC) as fh:
    for row in csv.DictReader(fh, delimiter="|"):
        cids.append(row["pubchem_cid"])
cids = sorted(set(cids), key=int)
print(len(cids), "unique CIDs", file=sys.stderr)

rows = []
header = None
for i in range(0, len(cids), 40):
    batch = ",".join(cids[i : i + 40])
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
        f"{batch}/property/{PROPS}/CSV"
    )
    for attempt in range(3):
        try:
            txt = urllib.request.urlopen(url, timeout=90).read().decode()
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  retry {i} attempt {attempt}: {exc}", file=sys.stderr)
            time.sleep(5)
    else:
        print(f"FAILED batch at {i}", file=sys.stderr)
        continue
    lines = txt.strip().splitlines()
    if header is None:
        header = lines[0]
    rows.extend(lines[1:])
    print(f"  ok {i}: +{len(lines) - 1}", file=sys.stderr)
    time.sleep(0.5)

with open(OUT, "w") as fh:
    fh.write(header + "\n")
    fh.write("\n".join(rows) + "\n")
print(f"wrote {len(rows)} rows to {OUT}", file=sys.stderr)
