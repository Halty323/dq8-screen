"""Regenerate the Boltz-2 congeneric numbers from published/raw. No network, no GPU.

    python score.py           # needs rdkit for the confounder columns
"""
import glob, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
spec = json.load(open(os.path.join(HERE, "preregistration.json")))
info = {l["id"]: l for l in spec["ligands"]}


def load():
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "published/raw/affinity_*.json"))):
        name = re.sub(r"^affinity_|\.json$", "", os.path.basename(path))
        a = json.load(open(path))
        rows.append(
            dict(
                id=name,
                label=info[name]["label"],
                v=a["affinity_pred_value"],
                v1=a["affinity_pred_value1"],
                v2=a["affinity_pred_value2"],
                prob=a["affinity_probability_binary"],
                dG=1.364 * (a["affinity_pred_value"] - 6),
            )
        )
    return sorted(rows, key=lambda r: r["v"])


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def auc(rows, key):
    act = [r[key] for r in rows if r["label"] == "active"]
    ina = [r[key] for r in rows if r["label"] == "inactive"]
    bad = sum(1 for a in act for b in ina if a > b)
    return 1 - bad / (len(act) * len(ina))


def main():
    rows = load()
    series = [r for r in rows if r["label"] in ("active", "inactive")]
    for r in rows:
        print(f"{r['id']:<30}{r['label']:<16}{r['v']:>7.3f}{r['v1']:>8.3f}{r['v2']:>8.3f}{r['dG']:>8.2f}")
    print()
    for key in ("v", "v1", "v2"):
        print(f"series AUC using {key}: {auc(series, key):.3f}")
    md = next(r for r in series if r["id"] == "methyldopa")
    near = min((r for r in series if r["label"] == "inactive"), key=lambda r: abs(r["v"] - md["v"]))
    print(f"critical margin vs {near['id']}: {near['v'] - md['v']:+.3f} log units "
          f"({1.364 * (near['v'] - md['v']):+.3f} kcal/mol)")
    print(f"methyldopa head disagreement: {abs(md['v2'] - md['v1']):.3f} log units "
          f"({1.364 * abs(md['v2'] - md['v1']):.2f} kcal/mol)")
    q = next((r for r in rows if r["id"] == "quercetin"), None)
    if q:
        print(f"decoy control: quercetin {q['v']:.3f} vs methyldopa {md['v']:.3f} -> "
              f"{'FAIL (outranks)' if q['v'] < md['v'] else 'pass'}")
    try:
        from rdkit import Chem
    except ImportError:
        print("\n(rdkit not installed; skipping the size confounder)")
        return
    heavy = [Chem.MolFromSmiles(info[r["id"]]["smiles"]).GetNumHeavyAtoms() for r in rows]
    r_all = pearson([r["v"] for r in rows], heavy)
    hs = [Chem.MolFromSmiles(info[r["id"]]["smiles"]).GetNumHeavyAtoms() for r in series]
    r_ser = pearson([r["v"] for r in series], hs)
    print(f"r(prediction, heavy atoms): all {r_all:+.3f} (limit 0.5) | series only {r_ser:+.3f}")


if __name__ == "__main__":
    main()
