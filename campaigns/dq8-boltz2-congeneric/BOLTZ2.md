# Boltz-2 on the methyldopa congeneric series (campaign 8e495585c6c3612b)

Pre-registered in `preregistration.json`, committed before any inference ran (commit
`1631d80`). Raw outputs in `out/`, parsed numbers in `results_full.json`.

**Verdict: the headline metric passes and the result does not survive its own controls.**

> **CORRECTED 14 Dec 2026.** This file originally ended that sentence with "Boltz-2 becomes
> the fifth scoring function to rank this groove by molecular size." The 19-compound
> confounder run shows that is wrong — the size correlation collapses from -0.824 to -0.093
> when quercetin alone is removed, and three of the four compounds that outrank methyldopa
> are *smaller* than it. The claim is withdrawn. See `CONFOUNDER19.md`; the section
> "Size, again" below is superseded by it.

## What was run

Boltz-2 (package `boltz` 2.0.3), a learned co-folding + affinity model, not an empirical
docking function. 1JK8 chains A+B (DQA1\*03:01 + DQB1\*03:02), peptide absent, P6 pocket
constraint on the two published H-bond partners (alpha-Asn62, beta-Tyr30). Single-sequence
mode with 1JK8 supplied as a template, because no MSA server is reachable from this
environment. One diffusion sample. CPU only, ~15 min a compound on 4 cores; **no GPU was
needed**, which contradicts what this project assumed.

Complex confidence was high throughout (ligand ipTM 0.837-0.934, confidence 0.92-0.94), so
the structures are not the problem.

## Results

Predicted value is log10(IC50 / uM); lower binds more tightly. dG = 1.364 x (value - 6).

| compound | label | mean | head 1 | head 2 | dG | heavy atoms |
|---|---|---|---|---|---|---|
| quercetin | **decoy control** | 0.516 | -0.016 | 1.047 | -7.48 | 22 |
| methyldopa ethyl ester | active | 1.375 | 1.766 | 0.992 | -6.31 | 17 |
| methyldopa | active | 1.398 | 0.926 | 1.875 | -6.28 | 15 |
| alpha-methylnorepinephrine | inactive | 1.422 | 1.523 | 1.312 | -6.24 | 13 |
| 3-O-methyl methyldopa | inactive | 1.875 | 1.555 | 2.188 | -5.63 | 16 |
| alpha-methyl-phenylalanine | inactive | 1.883 | 1.531 | 2.234 | -5.62 | 13 |
| alpha-methyl-tyrosine | inactive | 1.969 | 2.250 | 1.680 | -5.50 | 14 |

## Scoring against the pre-registered criteria

| criterion | limit | result | |
|---|---|---|---|
| PRIMARY: both actives above all four inactives | 8/8 concordant pairs | 8/8, AUC 1.000, p = 0.067 | **PASS** |
| CALIBRATION: methyldopa dG | within 1.5 kcal/mol of -6.26 | -6.28, off by 0.02 | **PASS** |
| DECOY CONTROL: quercetin must not outrank methyldopa | — | quercetin ranks 1st of 7 | **FAIL** |
| CONFOUNDER: \|r(prediction, heavy atoms)\| | < 0.5 | **-0.824** over the seven | **FAIL** |
| CONFOUNDER: \|r(prediction, formal charge)\| | < 0.5 | all neutral as drawn, undefined | n/a |

## Why the PASS does not stand up

**1. The separation exists only in the ensemble mean.** Boltz-2's affinity module reports
two heads. Taken separately they give AUC 0.625 and 0.750 — neither separates the series.
The perfect ordering is a property of averaging two heads that disagree, not of either one.

**2. The critical margin is 1/40th of the model's own internal disagreement.** Methyldopa
beats its nearest inactive, alpha-methylnorepinephrine, by 0.023 log units = 0.032
kcal/mol. Methyldopa's own two heads disagree by 0.949 log units = 1.29 kcal/mol. The
margin that produces the headline result is forty times smaller than the model's
self-inconsistency on the same molecule. The calibration hit (0.02 kcal/mol from the ITC
value) is luck on the same grounds, and should not be quoted as accuracy.

**3. What the model actually resolves is a coarse split**, not an ordering: three compounds
near 1.4 (ethyl ester, methyldopa, alpha-methylnorepinephrine — one of them a measured
inactive) and three near 1.9. The 2-vs-4 label boundary happens to fall inside the upper
group by 0.023.

**4. Size, again — WITHDRAWN, see `CONFOUNDER19.md`.** On seven compounds this read as
decisive and it does not hold on nineteen. Left here unedited because it is what the
seven-compound evidence supported, and the correction is part of the record.

**4 (as originally written).** r(prediction, heavy atoms) = -0.824 across the seven, the same sign and
magnitude as smina-AD4 (-0.75), Vina (-0.70), Vina 1.2.5 (-0.71) and Vinardo (-0.42).
Within the congeneric series alone it is only -0.281 — which is the point of a congeneric
series, the members are all the same size, so size cannot sort them. Admit one
non-congener and size takes over immediately: quercetin, 22 heavy atoms, wins for the
fifth consecutive time across five independent scoring methods.

**Caveat, stated plainly:** with n=7 the -0.824 is carried largely by the single
non-congener. The pre-registration specifies the 19-compound labelled set of
`campaigns/dq8-pocket-validation` for this limit; those inputs are prepared in `inputs19/`
and have NOT been run (~4.5 h of CPU). Until they are, the size confounder is
**indicated but not established**. The decoy-control failure stands on its own.

## What this means for the project

The congeneric series was chosen because it is the regime where relative methods are
supposed to work and empirical scoring is not. A learned affinity model with a correct,
confident complex structure still cannot resolve a 0.9 kcal/mol gap: its own two output
heads differ by 1.3 kcal/mol on a single molecule. The gap we need to resolve is smaller
than the model's self-consistency, let alone its accuracy.

Two things did change, and both matter:
- **A GPU is not required.** 15 CPU-minutes a compound on 4 cores. If any part of this
  project is ever worth distributing to volunteers, it is this kind of inference, not
  docking.
- **Reporting the mean of a disagreeing ensemble would have produced a publishable-looking
  positive.** AUC 1.000 with calibration to 0.02 kcal/mol. The per-head breakdown and the
  decoy control are the only reasons this is not being written up as a success.

## Not attempted

Alchemical relative binding free energy. ~50k atoms solvated; OpenMM's CPU platform on 4
threads runs 1-3 ns/day; one edge is two legs x ~12 lambda windows x 5 ns = ~120 ns =
40-120 days; five edges to connect six ligands exceeds a year on an ephemeral container.
That route needs GPU-hours somewhere else and was ruled out on arithmetic, not attempted
and abandoned.
