# dq8-binder-fold: the result

Campaign `dq8-binder-fold-bc136b1ae82c`. Registered 14 December 2026 and run on
15 December 2026 on a rented NVIDIA A40. The registration is
[REGISTERED.md](REGISTERED.md) and nothing in it was changed before or after the
run; `campaign.yaml` still hashes to the id above, and `score_designs` checks
that on every call.

**Verdict: FAIL. 0 of 100 designs pass, which is what was pre-registered.**

That is the third time this project has run a campaign to a registered negative.
It is also the first time two of its controls have come back positive, and the
first time a pre-registered hypothesis has been supported rather than refuted.
Those are the parts worth reading.

## The funnel

| stage | count |
|---|---|
| backbones generated (RFdiffusion3) | 100 |
| sequences designed (ProteinMPNN, 4 each) | 400 |
| predictions returned (RoseTTAFold3) | 400 — none missing, none early-stopped |
| sequences clearing the fold filter | **287, on 88 of the 100 backbones** |
| backbones clearing coverage ≥ 867.7 Å² | **56** |
| backbones clearing specificity ≥ 0.973 | **3** |
| backbones with zero clashes | 19 |
| **backbones clearing all three** | **0** |
| complex arm | not run — its control failed, see below |

## The decoy control passed, and this is the headline

Ten composition-preserving shuffles of designed sequences, folded through the
same path, scored against the backbone each was shuffled from.

| | designs | shuffles |
|---|---|---|
| self-consistency RMSD, median | **0.94 Å** | **14.17 Å** |
| range | 0.36 – 15.03 Å | 11.63 – 19.60 Å |
| pLDDT, median | 0.845 | 0.704 |
| clearing the filter | 287 of 400 | **0 of 10** |

The registered limit was *more than one of ten clearing the filter means the
filter is not discriminating*. None cleared it. The two distributions barely
touch: 295 of 400 designs are under 2.0 Å and the best shuffle is at 11.6 Å.

This matters more than it looks. The recurring failure of this project is a
score that tracks a bulk property instead of the thing it claims to measure —
molecular size in four docking arms, hydrophobicity in four peptide arms,
interface size in the binder pilot. Each was caught by a control like this one.
A self-consistency filter that passed shuffles would have been measuring how
foldable an amino-acid composition is. It does not. **This is the first screen
in this project that a decoy control has not broken.**

## H1 is supported: shorter binders spill less

Registered before the run, with the pilot's ten off-footprint values written
into the hashed campaign file so they could not be chosen afterwards.

| | off-footprint area (Å²) |
|---|---|
| pilot, 90–93 residue binders, n = 10 | median **90.4**, range 50.2 – 150.7 |
| this campaign, 60–83 residues, n = 100 | median **65.3**, range 15.8 – 244.4 |

One-sided Mann-Whitney: U = 312, z = −1.95, **p = 0.026**, rank-biserial
−0.376. Supported at the registered α = 0.05.

Read it with its registered caveat. The effect is modest, the comparison is
against published numbers rather than a rerun — the pilot was unseeded and its
artefacts are gone with the pod — and ten points carry a wide interval. What it
says is that the change argued from the pilot's numbers went in the predicted
direction by a measurable amount, not that binder length is solved.

## The geometry: much closer, still failing, and failing somewhere new

| criterion | threshold | pilot (n=10) | this run (n=100) |
|---|---|---|---|
| coverage | ≥ 867.7 Å² | 8 of 10; median 904.0 | **56 of 100**; median 885.6, max 1099.9 |
| specificity | ≥ 0.973 | **0 of 10**; max 0.9474 | **3 of 100**; median 0.9319, max **0.9814** |
| clashes (full structure) | 0 | 8 of 10 | 19 of 100; median 2, max 11 |
| all three | | 0 of 10 | **0 of 100** |

Three designs cleared specificity. No design in this project ever had. The
pilot's best was 0.947 against a 0.973 bar and every one of its ten failed on
specificity alone; the best here is 0.9814.

The closest design is `13_model_1`: coverage 924.6 Å², specificity 0.9739 —
**both thresholds cleared** — and 2 clashing atom pairs, so it fails. All four
of its sequences fold, the best at 0.416 Å and pLDDT 0.873.

Nine designs clear exactly two of three criteria. Eight of those nine clear
coverage and clashes and miss on specificity; `13_model_1` is the one that
misses on clashes instead.

| backbone | clears | coverage | specificity | clashes | sequences folding |
|---|---|---|---|---|---|
| 13_model_1 | coverage + specificity | 924.6 | 0.9739 | 2 | 4 of 4, best 0.416 Å |
| 3_model_1 | coverage + clashes | 887.2 | 0.9532 | 0 | 4 of 4, best 0.580 Å |
| 10_model_3 | coverage + clashes | 884.9 | 0.9526 | 0 | 2 of 4, best 1.075 Å |
| 14_model_2 | coverage + clashes | 951.0 | 0.9361 | 0 | 4 of 4, best 0.502 Å |
| 5_model_3 | coverage + clashes | 1054.5 | 0.9315 | 0 | 2 of 4, best 0.899 Å |
| 0_model_4 | coverage + clashes | 873.4 | 0.9200 | 0 | 4 of 4, best 0.558 Å |
| 12_model_4 | coverage + clashes | 932.2 | 0.9179 | 0 | 0 of 4, best 2.711 Å |
| 6_model_2 | coverage + clashes | 948.1 | 0.8981 | 0 | 4 of 4, best 0.363 Å |
| 9_model_4 | coverage + clashes | 911.6 | 0.8716 | 0 | 1 of 4, best 1.082 Å |

**Two clashing atom pairs is not nothing, and the bar stays at zero.** The real
receptors show 4–33 pairs under 2.2 Å once moved into 1JK8's frame, because each
was crystallised on a different insulin peptide. A design has no such excuse: it
is generated against this exact target. The campaign says so, and says it
before the run.

## The target control failed, so the complex arm was not run

```
target folded single-sequence vs 1JK8: CA RMSD 18.525 A over 191 residues
  overall pLDDT 0.6374 (0-1 scale), pTM 0.267, ipTM 0.173
OVER THE REGISTERED 3.0 A. The complex arm is UNINTERPRETABLE and its criteria
are not applied: an interface predicted against a target in the wrong shape
says nothing.
```

RoseTTAFold3 cannot fold DQ8 from sequence alone. No MSA is available for a de
novo binder, so none was given to anything, and the MHC itself came out 18.5 Å
from its crystal structure — not a slightly wrong model, a different shape.

This is the control doing exactly what it was registered to do: **refuse an arm
rather than caveat it.** ipTM, the interface PAE and the requirement that the
predicted complex clear coverage and specificity are all registered criteria,
and all three are now implemented in `score_folds`. None of them were applied,
because applying them to a prediction built on a misfolded target would have
produced numbers that look like measurements and are not. Without this control
the complex arm would have returned a full table of ipTM and PAE values and
nobody would have known.

**This blocks the independent forward fold of the complex that the pilot still
owed.** The monomer self-consistency check ran and passed its decoy control, so
what is established is that these sequences fold to the shapes they were written
for. What is *not* established is that they fold onto DQ8, and RF3
single-sequence cannot answer that. Any later campaign needs either an MSA for
the target chains, or a different predictor for the complex arm.

## All four controls

| control | registered behaviour | outcome |
|---|---|---|
| known-answer | abort the run if a real receptor no longer scores 878.7 Å² / 0.9737 through this scorer | **passed** — the run could not have reached step 8 otherwise, and the control reproduces here too |
| target interpretability | over 3.0 Å marks the complex arm uninterpretable rather than caveated | **failed at 18.5 Å; the complex arm was refused** |
| input leak | asserted statically: the fold inputs carry sequences only, so no coordinate can reach the model as a template | **holds** — `fold_inputs` wrote 400 entries of `{"seq": ..., "chain_id": ..., "chain_type": ...}` and `template_selection` was never passed; the written file is in `published/fold_inputs_monomer.json` and a test asserts the shape |
| scramble decoy | more than one of ten clearing the filter means the filter is not discriminating | **passed, 0 of 10** |

Two of four came back positive, one refused an arm, and one held by
construction. The one that refused an arm is the one that saved a table of
numbers from being published as measurements.

## Confounders

All four registered limits are |r| < 0.5. All four pass.

| confounder | value | limit |
|---|---|---|
| r(coverage, binder length) | +0.106 | 0.5 ✓ |
| r(self-consistency RMSD, binder length) | −0.059 | 0.5 ✓ |
| r(overall pLDDT, binder length) | +0.137 | 0.5 ✓ |
| r(specificity, total buried area) | −0.446 | 0.5 ✓ |

The last one is the mechanism, not an artefact: the objective is built so that
specificity falls when area is buried off the patch. It was the one registered
confounder with no code behind it until this run — the report carried one of the
two for the geometry arm — and it is computed by `score_designs` now. The pilot's
value was −0.495, so the relationship has weakened slightly as the binders
shortened, which is the same thing H1 measures from the other side.

r(coverage, total buried) is +0.951 here against the pilot's +0.952: burying
more still buries more of the footprint. That has not changed and is not
supposed to.

## What it cost

| step | wall clock | per unit |
|---|---|---|
| RFdiffusion3, 100 backbones | 1,238 s | 12.4 s a backbone |
| ProteinMPNN, 400 sequences | 1,322 s | 3.3 s a sequence |
| RoseTTAFold3 probe, 5 | 64 s | 12.8 s a fold |
| RoseTTAFold3, 400 monomers | 3,574 s | **8.9 s a fold** |
| **total** | **1 h 43 m** | |

This is the number the campaign was registered to return even at zero passes: a
forward fold of a 60–85 residue monomer costs about nine seconds on an A40, so
400 of them cost an hour. A 1,000-sequence round would be about two and a half
hours of folding.

The budget guard was never tested, because the projection came in at 13 minutes
against a 180-minute budget. It should have said 80. Two counters in the pod
script counted files where they meant examples — ProteinMPNN's per-backbone
FASTA was counted as a designed structure, and RF3's five per-sample
subdirectories were counted as predictions alongside the top-ranked model. The
error was in the safe direction this once and would not be next time, since the
guard is only as good as that count. Both are fixed and both now have a test
that builds the directory layout and counts it.

## Reproduced

Every number above was recomputed from the raw structures on a different
machine, and all 510 rows agree to the last digit: 100 geometry rows, 400
monomer rows, 10 decoy rows, every column, H1's U and p, every confounder. The
artefacts are in `published/` — 100 backbones, 400 designed sequences, 411
predictions with their confidences — so the same check can be run by anyone:

```
python3 -c "import sys; sys.path.insert(0,'src')
from dq8screen import design
print(design.score_designs('campaigns/dq8-binder-fold/campaign.yaml',
      'campaigns/dq8-binder-fold/published/designs', publish=False)['passing'])"
```

`designs.json` was regenerated here after the second confounder was implemented;
the file the pod produced is kept beside it as
`designs.as-produced-on-the-pod.json`, and the two agree on every row.

## What this does not say

No design here is a candidate for anything. Nothing has been folded onto the
target by an independent method — the control that would have made that possible
failed — and nothing has been made in a laboratory. A design that cleared every
criterion in the registration would still be a computational hypothesis about a
protein that has never existed.

## If there is a fifth campaign

Not decided, not registered. In order of what the numbers support:

1. **The complex arm needs a different route.** Either MSAs for the DQ8 chains,
   which exist and are cheap for a natural protein, or a predictor that folds
   complexes from a single sequence better than RF3 does. Until one of them is
   in place the project cannot check that a binder folds onto its target, which
   is the thing that matters most.
2. **Specificity is the binding constraint now, and it moved.** 0 of 10 to 3 of
   100 is real movement from one change in binder length. The pilot failed on
   specificity alone; this run fails on specificity for 97 and on clashes for
   the one design that cleared it. Shorter again, 50–70, is the obvious next
   registered change, and off-footprint area is the quantity to predict.
3. **More backbones is the cheapest lever left.** 100 backbones cost 21 minutes
   and twelve cents of GPU. The precedent's attrition was 4 per 100 against a
   weaker filter than this one.
4. **Nothing about the objective needs changing.** Second campaign running where
   it has done its job: it separated, it did not track binder length, and its
   confounder limits held.
