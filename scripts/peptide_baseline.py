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
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# The model lives in the package so the floor and the campaigns cannot drift
# apart: these are the same functions the registered campaigns call.
from dq8screen.peptide import (  # noqa: E402
    AA,
    CORE,
    auc,
    binder,
    fit_pssm,
    score_peptide,
    spearman,
    to_target,
)

DQ8 = "HLA-DQA1*0301-DQB1*0302"
SR = "peptide-data/iedb/x/class_II_similarity_reduced_5cv_sep"
DQ8 = "HLA-DQA1*0301-DQB1*0302"
SR = "peptide-data/iedb/x/class_II_similarity_reduced_5cv_sep"


def load(path):
    out = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 7:
            continue
        _, _, _, _, pep, ineq, val = p[:7]
        if ineq != "=" or any(c not in AA for c in pep) or len(pep) < CORE:
            continue
        out.append((pep, to_target(float(val))))
    return out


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
        pssm = fit_pssm(train)
        s = [score_peptide(pssm, p) for p, _ in test]
        y = [v for _, v in test]
        # 500 nM is the conventional class II binder threshold.
        lab = [binder(v) for v in y]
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
