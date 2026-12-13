# Pan-allele transfer alone does not rank DQ8 peptides well enough

Pre-registration: [`campaign.yaml`](campaign.yaml), id `dq8-peptide-competition-f9e4aa7e2b52`.
Record: [`published/manifest.json`](published/manifest.json). The floor and the data survey
are in [`SURVEY.md`](SURVEY.md).

**FAIL against the pre-declared criteria.** Mean AUC 0.618 and Spearman 0.250 on the five
IEDB similarity-reduced DQ8 folds, against a floor of 0.675 and 0.438.

Trained on 49 class II alleles and 102,250 peptides, with **zero DQ8 measurements** and
DQ2.5 excluded as well. Transfer temperature 0.5, chosen by leave-one-allele-out on the
training alleles only; the whole sweep is in the manifest.

| fold | n | binders | Spearman | AUC |
|---|---|---|---|---|
| 0 | 108 | 17 | 0.300 | 0.493 |
| 1 | 109 | 15 | 0.330 | 0.691 |
| 2 | 113 | 15 | 0.210 | 0.627 |
| 3 | 111 | 17 | 0.243 | 0.683 |
| 4 | 113 | 15 | 0.168 | 0.594 |
| **mean** | | | **0.250** | **0.618** |

## What it means

The comparison was deliberately unfair to this model, and the yaml says so: the floor is
fitted on DQ8's own training folds and this was not allowed to see them. So the question it
answers is whether the groove's preferences generalise across class II at all. The answer
is: **partly, and not enough.** Well above chance, well below a per-allele tally.

That is a useful result rather than a dead end, because it says where the prior belongs. It
is a prior, not a model. The follow-up is
[`dq8-peptide-blend`](../dq8-peptide-blend/RESULT.md).

## The clearly positive signal

With no DQ8 data at all, the model puts **insulin B9-23** — `SHLVEALYLVCGERG`, the
immunodominant DQ8-restricted epitope this entire project is about — above **922 of 1,000**
composition-preserving scrambles of itself. Rank fraction 0.078 against a pre-declared
limit of 0.25.

Same residues, different order, and the real epitope comes out near the top. Nothing in the
small-molecule campaigns produced a control result like that.

## Other numbers worth keeping

- **Confounders are clean**, which the docking campaigns never managed: score versus
  peptide length r = +0.04, score versus mean hydropathy r = +0.49. The second is inside
  the 0.5 limit but close to it, and worth watching.
- **AUC 0.685 on the 71 test peptides that appear nowhere in the training data for any
  allele**, which is above the floor. Only 8 of them are binders, so this is a hint, not a
  finding, and it is reported because it was pre-declared rather than because it is
  flattering.

## Honest limits

Roughly 110 peptides and 15 to 17 binders per fold, so a fold's AUC carries real
uncertainty, and fold 0 at 0.493 shows it. One model class, deliberately the simplest
defensible one. Affinity ranking is the computable proxy for blocking presentation, not a
demonstration of it; the cell assay remains the arbiter.

## Reproducing it

```bash
# Data fetch commands are in SURVEY.md.
export PYTHONPATH=src
python3 -m dq8screen.cli -c campaigns/dq8-peptide-competition peptide
```

About four minutes on one core.
