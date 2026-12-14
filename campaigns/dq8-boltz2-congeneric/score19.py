"""Regenerate the 19-compound confounder numbers from published/results19.json.

    python score19.py         # no network, no GPU, no rdkit needed
"""

import json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def spearman(x, y):
    rank = lambda z: [sorted(z).index(v) + 1 for v in z]
    return pearson(rank(x), rank(y))


def main():
    rows = sorted(json.load(open(os.path.join(HERE, "published/results19.json"))),
                  key=lambda r: r["v"])
    for i, r in enumerate(rows, 1):
        print(f"{i:<4}{r['id']:<30}{r['label']:<10}{r['v']:>7.3f}{1.364 * (r['v'] - 6):>7.2f}"
              f"{r['heavy']:>6}")
    v = [r["v"] for r in rows]
    print()
    for prop in ("heavy", "mw", "logp", "tpsa"):
        r = pearson(v, [x[prop] for x in rows])
        print(f"r(pred, {prop:<6}) = {r:+.3f}  {'FAIL' if abs(r) >= 0.5 else 'pass'}")
    print(f"spearman(pred, heavy) = {spearman(v, [x['heavy'] for x in rows]):+.3f}")
    noq = [r for r in rows if r["id"] != "quercetin"]
    print(f"r(pred, heavy) without quercetin = "
          f"{pearson([r['v'] for r in noq], [r['heavy'] for r in noq]):+.3f}")
    spread = max(v) - min(v)
    dis = [abs(r["v2"] - r["v1"]) for r in rows]
    print(f"\nprediction range over 19 compounds: {spread:.3f} log units "
          f"({1.364 * spread:.2f} kcal/mol)")
    print(f"mean head disagreement: {sum(dis) / len(dis):.3f} log units "
          f"({1.364 * sum(dis) / len(dis):.2f} kcal/mol), "
          f"{100 * (sum(dis) / len(dis)) / spread:.0f}% of the range")
    md = next(r for r in rows if r["id"] == "methyldopa")
    print(f"methyldopa rank {rows.index(md) + 1} of {len(rows)}; above it: "
          + ", ".join(r["id"] for r in rows[:rows.index(md)]))


if __name__ == "__main__":
    main()
