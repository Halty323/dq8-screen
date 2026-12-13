#!/usr/bin/env python3
"""Is the published DQ8 screen (Ostrov 2018, DOCK 5.1.0 / AMBER) also size-driven?"""
import csv
import statistics as st

D = "data"

props = {}
with open(f"{D}/pubchem_props.csv") as fh:
    for r in csv.DictReader(fh):
        props[r["CID"]] = r

rows = []
with open(f"{D}/ostrov_supp_tables.psv") as fh:
    for r in csv.DictReader(fh, delimiter="|"):
        p = props.get(r["pubchem_cid"])
        if not p or not p.get("HeavyAtomCount"):
            continue
        rows.append(
            dict(
                table=r["table"],
                cid=r["pubchem_cid"],
                nsc=r["nsc"],
                title=p["Title"],
                score=float(r["dock_score"]),
                hac=int(p["HeavyAtomCount"]),
                mw=float(p["MolecularWeight"]) if p["MolecularWeight"] else None,
                logp=float(p["XLogP"]) if p["XLogP"] else None,
                rot=int(p["RotatableBondCount"]) if p["RotatableBondCount"] else None,
            )
        )


def pearson(xs, ys):
    n = len(xs)
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (
        sum((x - mx) ** 2 for x in xs) ** 0.5 * sum((y - my) ** 2 for y in ys) ** 0.5
    )
    return num / den if den else float("nan")


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    return pearson(rank(xs), rank(ys))


names = {
    "1": "P1 library hits",
    "4": "P4 library hits",
    "6": "P6 library hits",
    "9": "P9 library hits",
    "fda6": "P6 FDA-drug hits",
}

print(f"{'set':20s} {'n':>3s} {'r(score,HAC)':>13s} {'rho':>7s} {'HAC range':>12s} {'score range':>14s}")
for t, label in names.items():
    sub = [r for r in rows if r["table"] == t]
    s = [r["score"] for r in sub]
    h = [r["hac"] for r in sub]
    print(
        f"{label:20s} {len(sub):3d} {pearson(s, h):13.2f} {spearman(s, h):7.2f} "
        f"{min(h):5d}-{max(h):<6d} {min(s):6.1f}-{max(s):<7.1f}"
    )

lib = [r for r in rows if r["table"] != "fda6"]
s = [r["score"] for r in lib]
h = [r["hac"] for r in lib]
print(f"\nall library hits pooled: n={len(lib)}  r={pearson(s, h):.2f}  rho={spearman(s, h):.2f}")
allr = [r["score"] for r in rows]
allh = [r["hac"] for r in rows]
print(f"everything pooled:       n={len(rows)}  r={pearson(allr, allh):.2f}  rho={spearman(allr, allh):.2f}")

print("\nheavy-atom count distribution by set:")
for t, label in names.items():
    h = sorted(r["hac"] for r in rows if r["table"] == t)
    print(f"  {label:20s} median {st.median(h):5.1f}  min {h[0]:3d}  max {h[-1]:3d}")

print("\nP6 library hits, by docking score:")
for r in sorted([r for r in rows if r["table"] == "6"], key=lambda r: r["score"]):
    print(f"  {r['score']:7.1f}  HAC {r['hac']:3d}  logP {str(r['logp']):>6s}  NSC {r['nsc']:>7s}  {r['title'][:58]}")

print("\nP6 FDA-approved drug hits, by docking score:")
for r in sorted([r for r in rows if r["table"] == "fda6"], key=lambda r: r["score"]):
    print(f"  {r['score']:7.1f}  HAC {r['hac']:3d}  logP {str(r['logp']):>6s}  NSC {r['nsc']:>7s}  {r['title'][:58]}")
