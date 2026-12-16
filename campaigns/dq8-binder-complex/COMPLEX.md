# dq8-binder-complex — what the run measured

Campaign `dq8-binder-complex-b0aec2ef71bd`. Registered 16 December 2026, run the
same day on a rented NVIDIA A40. `campaign.yaml` is untouched and still hashes to
that id.

**Verdict: FAIL. 0 of 150 designs pass, which is what was registered.** Two
things in this run had never been measured before: the complex arm produced
numbers at all, and a decoy was folded *with* the target. Both are reported
below, including the one registered criterion that turned out to be unreachable.

## The result worth reading first: ipTM is not a screen here

Five shuffled binders were folded with the target, on the same path, with the
same alignments, and scored with the same criteria. The designs and the
shuffles are indistinguishable on ipTM and separate on the interface PAE.

| | real designs (25) | shuffled decoys (5) |
|---|---|---|
| clearing ipTM >= 0.50 | **25 of 25** | **5 of 5** |
| ipTM min / median / max | 0.608 / 0.721 / 0.865 | 0.622 / 0.716 / 0.798 |
| clearing interface PAE <= 10 A | 2 of 25 | 0 of 5 |
| interface PAE min / median / max | 9.31 / 19.84 / 22.39 | 21.03 / 22.50 / 25.06 |
| clearing **both** | 2 of 25 | **0 of 5** |
| overall pLDDT median | 0.833 | 0.813 |

The registered limit was *more than one of five clearing both means the complex
confidence filter does not tell a designed binder from a shuffle of it*. Zero of
five clear both, so **the control passes** — but only because one half of the
conjunction does all the work. Taken alone, ipTM would have called every one of
the five shuffles a confident complex.

That is the fifth metric in this project a composition-preserving shuffle has
walked straight through (after docking score, hydrophobicity, interface size and
monomer pLDDT), and the first time a registered partner criterion caught it in
the same campaign. The conjunction was registered because of the earlier four.

## Pre-registered hypotheses

| | prediction | measured | verdict |
|---|---|---|---|
| H1 | 50-70 aa binders spill less off the footprint than campaign 4's 60-83 | median 65.8 vs 65.3 A^2, U = 7269.5, z = -0.411, **p = 0.341**, rank-biserial -0.031 | **not supported** |
| H2 | and they also clear the coverage floor less often | 79 of 150 (0.527) vs 56 of 100 (0.560), one-sided Fisher **p = 0.349** | **not supported** |
| H3 | alignments bring the target inside 3.0 A, from 18.525 A single-sequence | **1.229 A** over 191 residues, pLDDT 0.876, ipTM 0.903 | **supported** |
| H4 | fewer than half the unselected complexes are confident | **0 of 10** | **supported** |

H1 and H2 are the informative pair. Campaign 4 shortened the binders from
85-115 to 60-83 and spill fell from a median of 90.4 to 65.3 A^2 (H1 supported,
p = 0.026). Shortening again, to 50-70, moved it to 65.8 — no change, in either
direction, on either measure. **Length is not the lever.** The gain campaign 4
measured was real and it has saturated; a sixth campaign going shorter still has
no reason to expect anything. H2 was registered to catch the cost of shortening
and found no cost either, so this is not a trade-off, it is a flat response.

H1's comparison values were verified against campaign 4's published
`designs.json` by sha256 `ba3a08ca…`, not transcribed, and the test refuses to
run if the file or its campaign id has moved.

## The complex arm: measured, and its geometry criteria NOT APPLIED

The arm ran for the first time. 25 complexes were folded — every survivor (there
were none), the 15 highest-specificity designs declared as selected, and 10 drawn
by the registered seed — plus 5 decoys. None of them was scored on
coverage, specificity or clashes, and that is a fault in the registration rather
than a property of the designs.

`method.max_frame_rmsd_A: 1.0` is registered inside the campaign hash. It is the
tolerance for deciding that the target inside a structure really is 1JK8, so
that geometry measured in 1JK8's frame means something. It was written for the
arms where RFdiffusion3 **copies** the target coordinates: across the 150 designs
the frame RMSD is 0.04 A. A **predicted** target cannot be that close. The
binder-free control, the best case this predictor can manage, is 1.229 A, and
the 25 complexes run 1.333 / 2.022 / 9.228 A (min / median / max). Every one of
them exceeds a tolerance that no prediction could ever have met.

So `predicted_complex_must_clear_geometry`, `min_coverage_A2`, `min_specificity`
and `max_hard_clashes` are **not applied** in this arm. Not failed, not
caveated — the project's rule since campaign 4 is that an arm whose precondition
is unmet is refused rather than reported with a footnote, and an unapplied
criterion is not a cleared one, so no design can pass on the strength of it.

**The threshold has not been changed.** Changing a registered number after
seeing the data it governs is the thing this project exists to avoid. The next
campaign must register a separate tolerance for predicted targets — the 3.0 A
interpretability gate is the natural candidate, since it was chosen for exactly
this question — and must say so before it runs.

### What this says about the criteria audit

`tests/test_registered_criteria.py` was added after campaign 4 hit the same
class of fault twice, and it checks that every registered criterion has code
applying it. All four of these criteria **had** code. The audit cannot see that
another registered parameter makes a criterion unreachable, and the full-scale
rehearsal could not see it either, because its synthetic complexes copied the
target coordinates and recovered the frame to 0.0004 A. A criterion can be
implemented, tested, rehearsed and still impossible.

### What the arm did measure

| slate | n | clearing ipTM and interface PAE | geometry | median target recovery |
|---|---|---|---|---|
| survivors (passed geometry) | 0 | — | — | — |
| best (selected on specificity) | 15 | 2 | not applied (15) | 2.054 A |
| random (seeded, unselected) | 10 | 0 | not applied (10) | 2.000 A |

The two confident complexes are `11_model_1_b0_d0` (interface PAE 9.31, ipTM
0.836) and `0_model_3_b0_d0` (interface PAE exactly 10.00, ipTM 0.795). Both are in the selected half. 2 of 15 against 0 of 10 is a one-sided
Fisher **p = 0.387** — no evidence of enrichment, and it is quoted here only so
that the difference is not mistaken for one. The slates are reported separately
and never pooled, which is why the question can be asked at all.

## Geometry, the monomer fold, and the controls

150 designs, 50-70 residues, seed 20261216.

| | min / median / max | clearing |
|---|---|---|
| coverage, A^2 | 529.0 / 872.3 / 1243.2 | 79 of 150 >= 867.7 |
| specificity | 0.7903 / 0.9296 / 0.9794 | **1 of 150** >= 0.973 |
| off-footprint, A^2 | 17.6 / 66.4 / 274.9 | — |
| total buried, A^2 | 566.4 / 939.6 / 1381.6 | real receptors bury ~902 |
| clashes under 2.2 A | 0 / 2 / — | 24 of 150 have none |
| all three | | **0** |

Campaign 4 had 3 of 100 clearing specificity; this campaign has 1 of 150. The
designs still over-bury: the best coverage in the set, 1243.2 A^2, comes with
138.4 A^2 off the footprint and 4 clashes.

Monomer fold, 450 sequences, all predicted, none early-stopped: self-consistency
RMSD 0.287 / 1.047 / 18.290 A with 320 under 2.0 A, pLDDT 0.677 / 0.839 / 0.904
with 360 over 0.80, **299 clearing both on 119 of 150 backbones**.

The monomer decoy passes again and by a wide margin: 10 shuffles at 10.79 /
12.01 / 28.12 A against the designs' 1.05 A median, pLDDT 0.657 / 0.704 / 0.783,
**0 of 10 clearing the filter**.

All four registered confounder limits pass: r(coverage, length) 0.244,
r(self-consistency RMSD, length) -0.011, r(pLDDT, length) 0.026,
r(specificity, total buried) **-0.494** against a limit of 0.50 — that last one
is close enough to the limit to watch, and it is the one that was found with no
code behind it during campaign 4's real run.

Controls: known-answer scorer passed (the run would have aborted otherwise),
target interpretability **passed** at 1.229 A, MSA delivery **passed** (the two
target folds differ by 18.240 A and 0.237 pLDDT, so `msa_path` was honoured),
the leak guarantee holds statically (`template_selection` is null and the inputs
carry sequences only), both decoys passed, and the random-pose conjunction null
ran on CPU before any GPU time: of 1,000 random poses of the real receptor,
0 clear coverage, 164 clear specificity, **0 clear both**.

## Reproducibility and provenance

Every verdict in this file was recomputed here from the raw structures in
`published/`, not read off the pod. The monomer arm reproduces the pod's own
numbers exactly: 450 scored, 299 folding, 119 backbones.

The pod's verdict files are kept beside the corrected ones as
`*.as-produced-on-the-pod.json`. They differ in one way that matters: the pod's
scorer dropped all 25 complexes and all 5 complex decoys as failures, because
the frame refusal discarded the whole row. The predictions themselves were never
in doubt and are unchanged.

The target control was folded twice over the course of the run and RF3 is not
bit-identical across runs on the same seed: the first fold gave 1.224 A /
18.227 A and the one in `published/` gives 1.229 A / 18.289 A, with pTM agreeing
to four decimals. That bounds run-to-run nondeterminism at about 0.005 A on this
measurement and changes nothing.

**This run measured no timings.** It was resumed after a dropped connection, so
every step found its work already done and `timing.json` honestly records
`timing_measured: false` for all four. What is known from the consoles of the
runs that did the work: **39.5 s for a complex fold** on the A40 (two target
folds in 1 m 19 s) against **8.9 s for a monomer** measured in campaign 4, and
12.4 s a backbone. A complex fold is about four and a half times a monomer fold,
which is the number the budget for any future complex arm should be built on.

## What this campaign leaves

1. **The complex arm needs a frame tolerance written for predictions.** It is
   the one blocking fault, it is cheap, and it must be registered before the
   run, not after. The 30 predictions already on disk can be rescored with no
   GPU time at all once it is.
2. **ipTM should not be a pass criterion in this project again** unless it is
   paired, which the registration already required. The interface PAE did the
   work; register it as the primary and keep ipTM as a column.
3. **Length is settled for now**: 50-83 residues makes no measurable difference
   to spill or coverage. Spend the next campaign's budget elsewhere.
4. The geometry objective still does its job, for the fifth campaign running,
   and still nothing passes it.
