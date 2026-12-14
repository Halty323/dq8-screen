# Ten designed backbones against the DQ8 TCR footprint

Campaign `dq8-binder-pilot-f837ffcff076`, run 14 December 2026 on a rented
NVIDIA RTX A5000. Pre-registration: `campaign.yaml`, hashed into that id.

**Verdict: FAIL. Zero of ten designs pass, which is what this campaign
pre-registered as its expected result.**

The campaign also registered, before the run, that *more than two* designs
passing should be treated as a suspected bug in the scoring rather than as a
success. Neither branch was needed: nothing passed.

## What was being tested

Not "can we design a binder". Ten backbones is a tenth of the sample size that
produced four usable hits in the published precedent (Science 10.1126/science.adv3813,
July 2025: 100 backbones, 4 passing an iPAE filter, 2,600 sequences, 5 tested,
2 binders). At that attrition, the expected number of hits from ten backbones is
well under one.

What ten backbones can establish, and what nothing available in this project's
own container could establish, is three things:

1. whether the pipeline runs end to end on hardware it has never touched,
2. what a backbone costs in wall-clock time, so a real run can be sized,
3. **what the designs' failure mode is** — which of the registered criteria
   they miss, and by how much.

The third turned out to be the useful one.

## The run

| | |
|---|---|
| GPU | NVIDIA RTX A5000, 24 GB |
| design | RFdiffusion3 via `rc-foundry` 1.0.0, 2 batches x 5 = 10 backbones |
| sequences | ProteinMPNN (`proteinmpnn_v_48_020.pt`), 2 batches per backbone |
| binder length requested | 85-115 residues |
| binder length produced | 90 and 93 residues only |
| **design time** | **147 s for 10 backbones = 14.7 s each** |

That projects to roughly 25 minutes for 100 backbones, about 12 cents of GPU at
the rate this pod was billed.

The timing is a floor, not a benchmark. RFdiffusion3 logged

```
Legacy inference: more than three chains use the legacy randomized neighbor policy
```

because the input has four chains — the binder plus DQ-alpha, DQ-beta and the
insulin peptide — and the compiled fast path handles at most three. The whole
run used the eager fallback. A three-chain target would be faster.

## The scoring path was checked before the designs were scored

`scripts/known_answer_check.py` runs on the same machine, immediately before
scoring: it takes the real T1D3 receptor out of 6DFX, superposes it onto 1JK8,
writes it in exactly the form RFdiffusion3 emits, and pushes it through the same
code the designs get. It reproduced the published 878.7 A^2 coverage and 0.9737
specificity. The pilot script aborts if it does not, so the design numbers below
exist only because that check passed on that box.

## Results

Thresholds, from `dq8-cover-objective-3eca1dfe9e85`, are set by the *weakest*
of the four real receptor interfaces: coverage >= 867.7 A^2, specificity >= 0.973,
zero atom pairs under 2.2 A.

| design | binder aa | coverage A^2 | specificity | total buried A^2 | clashes |
|---|---|---|---|---|---|
| `1_model_2` | 90 | 1060.3 | 0.8900 | 1191.3 | 2 |
| `0_model_0` | 93 | 1005.1 | 0.9268 | 1084.5 | 3 |
| `1_model_3` | 90 | 992.0 | 0.8939 | 1109.8 | 6 |
| `0_model_3` | 93 | 977.0 | 0.8756 | 1115.9 | 3 |
| `1_model_4` | 90 | 904.0 | 0.9474 | 954.2 | 3 |
| `0_model_4` | 93 | 903.9 | 0.9345 | 967.2 | **0** |
| `1_model_1` | 90 | 893.8 | 0.8557 | 1044.5 | 2 |
| `0_model_2` | 93 | 876.4 | 0.9436 | 928.8 | **0** |
| `1_model_0` | 90 | 824.1 | 0.8904 | 925.5 | 5 |
| `0_model_1` | 93 | 768.8 | 0.9194 | 836.2 | 2 |

| criterion | threshold | designs clearing it |
|---|---|---|
| coverage | >= 867.7 A^2 | **8 of 10** |
| specificity | >= 0.973 | **0 of 10** |
| zero clashes | 0 | 2 of 10 |
| all three | — | **0 of 10** |

Frame RMSD was 0.0395 A for every design: the target was held fixed throughout,
as RFdiffusion3 is supposed to do with a motif, and the scoring put each design
back into 1JK8's frame without strain.

## What the failure says

**The designs are not misplaced. They are too greedy.**

RFdiffusion3 found the site. In the objective campaign, 1,000 random poses of a
real receptor against this surface buried a median of 43 A^2 of the footprint,
and none reached 867.7. These designs bury 769 to 1060 A^2 of it, and eight of
ten clear the floor set by a real T cell receptor. Hotspot targeting through
`infer_ori_strategy: hotspots` works, and the measured footprint was a usable
design target.

They fail on specificity, uniformly, by burying more surface than a receptor does
and spilling past the edges of the patch:

| | real receptors | these designs |
|---|---|---|
| total buried | ~902 A^2 | median 1006 (836-1191) |
| buried *off* the footprint | ~24 A^2 | median 90 (50-151) |
| specificity | 0.973-0.982 | median 0.907 (0.856-0.947) |

`r(specificity, total buried) = -0.495` and `r(coverage, total buried) = +0.952`.
The more surface a design buries, the more of it lands somewhere the objective
did not ask for.

`r(coverage, binder length) = -0.170`, but binder length only took two values,
90 and 93, so that number carries almost no information and is reported rather
than interpreted.

## Why this matters beyond this campaign

This is the third time in this project that a pre-registered confounder limit
has caught something the headline number would have hidden. Reported on coverage
alone, this run reads as *eight of ten designs succeeding on the first attempt*.
It would have been an easy and completely wrong thing to announce.

The two earlier instances were the small-molecule track, where four scoring
functions ranked compounds by molecular size, and the peptide track, where the
most expressive model ranked by hydrophobicity. In both, a bulk physical
property stood in for the specific recognition event. Here the objective was
built so that it could not be won by being large — and the designs went large
anyway, and the second number caught them.

Nothing about the objective needs changing. It did the job it was built for.

## What is not claimed

- **No design here is a candidate for anything.** An independent forward fold
  (RoseTTAFold3) has not been run. Until a design's own sequence is predicted to
  fold into the backbone it was scored on, by a model that did not generate it,
  these are shapes, not proteins.
- No sequence from ProteinMPNN has been assessed for expression, solubility or
  aggregation.
- Ten backbones is ten backbones. Nothing here says what 100 would do.
- Specificity is only informative above a coverage floor; on its own it does not
  separate from the null (see `dq8-cover-objective`, criterion S2, which failed
  and was reported rather than patched).

## If this is taken further

Not decided and not registered. A further campaign must pre-register whatever it
changes before running it. In order of expected value:

1. **Shorter binders.** 90-93 residues already overrun the patch. The precedent
   used 99-129-residue four-helix bundles, but against a smaller HLA class I
   surface. 60-85 is the obvious thing to try.
2. **More backbones**, at 14.7 s each the cost is not the obstacle.
3. Leave the objective alone.

## Provenance of the numbers in this file

The per-design table was read from `published/designs.csv` as produced on the
GPU box. The design timing is from the run that generated the backbones; a later
re-run of the script skipped them (`skip_existing`) and correctly recorded
`timing_measured: false` rather than overwriting the measurement.
