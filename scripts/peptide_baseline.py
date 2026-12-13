#!/usr/bin/env python3
"""A floor, not a method: how well does the simplest possible model rank DQ8 peptides?

Exploratory, not a pre-registered test. The point is to establish what a method
has to beat before anything clever is built, using the IEDB similarity-reduced
5-fold partitions exactly as they ship, so the splits are not ours to tune.

Model: a position-specific scoring matrix over the 9-residue core. Fit on the
training fold's measured affinities, scored by scanning every 9-mer window of a
peptide and taking the best window. No neural network, no structure, no
pseudosequence, no information from any other allele.
"""
import glob
import math
import statistics as st
import sys
from collections import defaultdict

DQ8 = "HLA-DQA1*0301-DQB1*0302"
SR = "peptide-data/iedb/x/class_II_similarity_reduced_5cv_sep"
AA = "ACDEFGHIKLMNPQRSTVWY"
CORE = 9


def load(path):
    out = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 7:
            continue
        _, _, _, _, pep, ineq, val = p[:7]
        if ineq != "=" or any(c not in AA for c in pep) or len(pep) < CORE:
            continue
        # IEDB/NetMHC convention: 1 - log(IC50)/log(50000), clipped to [0, 1].
        y = max(0.0, min(1.0, 1.0 - math.log(float(val)) / math.log(50000.0)))
        out.append((pep, y))
    return out


def fit(rows):
    """Weighted residue frequencies at each core position, as log-odds.

    Each 9-mer window of each peptide contributes, weighted by that peptide's
    affinity. A peptide's true core is unknown, so every window is used; the
    signal survives because the true core recurs and the wrong ones do not.
    """
    counts = [defaultdict(float) for _ in range(CORE)]
    background = defaultdict(float)
    for pep, y in rows:
        for start in range(len(pep) - CORE + 1):
            for i, c in enumerate(pep[start:start + CORE]):
                counts[i][c] += y
                background[c] += 1.0
    bg_total = sum(background.values()) or 1.0
    pssm = []
    for i in range(CORE):
        total = sum(counts[i].values()) or 1.0
        col = {}
        for c in AA:
            p = (counts[i][c] + 0.5) / (total + 0.5 * len(AA))
            q = (background[c] + 0.5) / (bg_total + 0.5 * len(AA))
            col[c] = math.log(p / q)
        pssm.append(col)
    return pssm


def score(pssm, pep):
    best = -1e9
    for start in range(len(pep) - CORE + 1):
        s = sum(pssm[i][c] for i, c in enumerate(pep[start:start + CORE]))
        best = max(best, s)
    return best


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def auc(scores, labels):
    """Probability a random binder outranks a random non-binder."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    allele = DQ8.replace("*", r"\*")
    folds = []
    for k in range(5):
        tr = f"{SR}/{DQ8}_train_nooverlap_{k}.txt"
        te = f"{SR}/{DQ8}_test_nooverlap_{k}.txt"
        if not (glob.glob(tr) and glob.glob(te)):
            print(f"fold {k}: files missing", file=sys.stderr)
            continue
        train, test = load(tr), load(te)
        pssm = fit(train)
        s = [score(pssm, p) for p, _ in test]
        y = [v for _, v in test]
        # 500 nM is the conventional class II binder threshold.
        cut = 1.0 - math.log(500.0) / math.log(50000.0)
        lab = [v >= cut for v in y]
        folds.append((len(train), len(test), spearman(s, y), auc(s, lab), sum(lab)))
        print(f"fold {k}: train {len(train):5d}  test {len(test):4d}  "
              f"binders {sum(lab):3d}  Spearman {folds[-1][2]:.3f}  AUC {folds[-1][3]:.3f}")

    if folds:
        rho = [f[2] for f in folds]
        a = [f[3] for f in folds]
        print(f"\nmean Spearman {st.mean(rho):.3f} (sd {st.stdev(rho):.3f})")
        print(f"mean AUC      {st.mean(a):.3f} (sd {st.stdev(a):.3f})")
        print(f"total measurements used: {sum(f[1] for f in folds)} across 5 held-out folds")


if __name__ == "__main__":
    main()
