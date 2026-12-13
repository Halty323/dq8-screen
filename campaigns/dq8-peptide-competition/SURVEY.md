# The peptide track: what the measured data looks like, and the floor to beat

Groundwork for the pivot that `campaigns/dq8-electrostatics/ELECTROSTATICS.md` argues for.
Nothing here is a pre-registered test. It is a data survey plus one deliberately stupid
baseline, so that the campaign registered after it has a number to beat that was fixed
before it ran.

## Why the objective changed

Four scoring functions failed to rank small molecules against the DQ8 groove, and the
published screen's own ranking did not predict potency either. The binding constraint was
never compute; it was measured actives. The small-molecule task has **3**, with binary
labels, from one paper.

## The same target, measured as a peptide problem

| source | DQ8 measurements | kind |
|---|---|---|
| [NetMHCIIpan-4.0 training set](https://services.healthtech.dtu.dk/suppl/immunology/NAR_NetMHCpan_NetMHCIIpan/) (2020) | **2,741 unique peptides** | quantitative affinity, 1.1 nM to 50 µM |
| [IEDB class II benchmark](https://tools.iedb.org/mhcii/download/), full set | 1,642 with exact IC50 | quantitative, 5 nM to 46 µM |
| IEDB class II benchmark, similarity-reduced | 554 with exact IC50, in 5 ready-made folds | quantitative, pre-partitioned |

DQ8 is `HLA-DQA1*0301-DQB1*0302`, written `HLA-DQA10301-DQB10302` in the DTU files.

In the NetMHCIIpan set: 53 peptides under 50 nM, 514 under 500 nM, 1,629 under 5 µM,
median 2.8 µM. The BA files hold 79 class II alleles in total, so a pan-allele model has
something to transfer from, and DQ2.5 (`HLA-DQA10501-DQB10201`, 2,502 peptides) is there
too — the celiac allele, same groove biology, a natural held-out relative.

**Two things matter more than the raw count.** The labels are continuous, not binary. And
the dynamic range is about four orders of magnitude, where the small-molecule actives all
sat inside a single log unit, narrower than docking's own error bar. That was the first
reason the small-molecule ranking could not work, and it does not apply here.

## The floor

`scripts/peptide_baseline.py`. A position-specific scoring matrix over the 9-residue core,
fitted on affinity-weighted residue frequencies, scored by taking the best 9-mer window of
each peptide. No neural network, no structure, no pseudosequence, no information from any
other allele. It runs on the IEDB similarity-reduced folds exactly as they ship, so the
splits were not ours to choose or tune.

| fold | train | test | binders | Spearman | AUC |
|---|---|---|---|---|---|
| 0 | 446 | 108 | 17 | 0.548 | 0.722 |
| 1 | 445 | 109 | 15 | 0.409 | 0.699 |
| 2 | 441 | 113 | 15 | 0.467 | 0.629 |
| 3 | 443 | 111 | 17 | 0.390 | 0.665 |
| 4 | 441 | 113 | 15 | 0.376 | 0.662 |
| **mean** | | | | **0.438** (sd 0.071) | **0.675** (sd 0.036) |

Binder threshold 500 nM, the conventional class II cut.

**The problem is learnable from the data, and the small-molecule one was not.** Twenty
lines of counting gets a mean Spearman of 0.44 on held-out, similarity-reduced peptides.
On the small-molecule task, four scoring functions put the one nanomolar compound 40th,
50th, 51st and 50th of 51 — worse than chance on the only question that mattered.

That is a floor, not a result. Published pan-allele methods report AUC around 0.8 and above
on DQ alleles, so most of the headroom is still there, and it is where a real method has to
earn its place.

## A licensing constraint, found early on purpose

The IEDB tools download page carries the **academic software licence for NetMHC**, whose
clause 7(v) forbids publishing "any results of benchmark tests run on the Product to a
third party without CBS's prior written consent", and whose terms are written for
end-users at publicly funded academic, education or research institutions.

For a project publishing everything openly and not run from inside such an institution,
that means: **do not build on the NetMHCIIpan binary, and do not publish benchmark numbers
produced by running it.** The training data is published supplementary material and is
cited here as such; the IEDB benchmark dataset is a separate download with its own README
and no licence restriction in it. A comparison against NetMHCIIpan should quote the
numbers its own papers publish, not numbers we generate by running it.

Worth knowing now rather than at submission.

## What the registered campaigns found

Both have run, and both failed their pre-declared criteria. Full write-ups in
[`RESULT.md`](RESULT.md) and [`../dq8-peptide-blend/RESULT.md`](../dq8-peptide-blend/RESULT.md).

| | pan-allele only | pan-allele + DQ8's own folds | this floor |
|---|---|---|---|
| mean Spearman | 0.250 | 0.423 | **0.438** |
| mean AUC | 0.618 | 0.669 | **0.675** |

The useful number came out of the procedure that chose the blend weight: the same model,
same code, reaches **AUC 0.785 on the average held-out class II allele and 0.669 on DQ8**.
DQ8 is a harder prediction target than class II in general, which a single
position-specific matrix cannot fix, because it can express exactly one motif and the DQ
locus is known to use several. The next model has to learn the core alignment rather than
assume it.

## What the registered campaigns were asked to test

The criteria, to fix before it runs:

- **Held-out allele.** Calibrate on class II alleles other than DQ8 and DQ2.5, then report
  Spearman and AUC on DQ8. Never on anything the model saw.
- **Beat the floor.** Mean Spearman above 0.438 and mean AUC above 0.675 on the same IEDB
  similarity-reduced folds, since a method that cannot beat affinity-weighted counting is
  not worth distributing to volunteers.
- **Confounder limits, as in the docking campaigns.** Absolute correlation under 0.5
  between predicted score and peptide length, and under 0.5 against hydrophobicity. These
  caught three of four arms last time.
- **A positive control that must rank.** The published DQ8 peptide blockers must land in
  the top quartile. This is the test TATD failed.
- **A negative control that must not.** Composition-preserving scrambles of those same
  sequences must not enrich.

## Reproducing the survey

```bash
# ~390 MB and ~6 MB respectively; not committed, and git-ignored.
mkdir -p peptide-data/netmhciipan peptide-data/iedb/x
curl -L -o peptide-data/netmhciipan/NetMHCIIpan_train.tar.gz \
  https://services.healthtech.dtu.dk/suppl/immunology/NAR_NetMHCpan_NetMHCIIpan/NetMHCIIpan_train.tar.gz
curl -L -o peptide-data/iedb/classII.tar.gz \
  https://tools.iedb.org/static/download/classII_binding_data_Nov_16_2009.tar.gz
tar -xzf peptide-data/netmhciipan/NetMHCIIpan_train.tar.gz -C peptide-data/netmhciipan/
tar -xzf peptide-data/iedb/classII.tar.gz -C peptide-data/iedb/x/
python3 scripts/peptide_baseline.py
```

About 40 seconds.
