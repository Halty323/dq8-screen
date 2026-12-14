# The 19-compound confounder check — and a correction to BOLTZ2.md

Run 14 Dec 2026, completing the one pre-registered criterion left open. Same campaign
`8e495585c6c3612b`, same receptor, pocket, template and settings; 15 new compounds, 4
reused from the series run after verifying the input files were byte-identical apart from
the SMILES. ~4 h on 4 CPU cores. Numbers in `published/results19.json`, regenerate with
`score19.py`.

## Correction

**BOLTZ2.md called Boltz-2 "the fifth scoring function to rank this groove by molecular
size". On the full 19 compounds that claim is wrong, and it is withdrawn.**

The size correlation over the seven-compound series was -0.824 and it looked decisive. Over
19 compounds it is **-0.513**, and the entire breach is one point:

| | r(prediction, heavy atoms) |
|---|---|
| all 19 | **-0.513** (fails the 0.5 limit) |
| drop quercetin | **-0.093** |
| Spearman over all 19 | -0.221 |

Leave-one-out confirms it: no other compound moves r by more than 0.09, and removing
quercetin moves it by 0.42. Three of the four compounds ranked above methyldopa (nicotine
12 heavy atoms, dopamine 11, methyldopa-des-carboxy 13) are **smaller** than methyldopa's
15. Docking put big aromatics on top; this model does not.

So: the pre-registered limit **fails** on the number as written, and it fails on a single
leverage point. Mechanistically Boltz-2 is **not** ranking DQ8 by size. The four empirical
scoring functions were (-0.42 to -0.88, Spearman too). Reporting this as a fifth instance of
the same artefact would have been the easier and more satisfying story, and it is not what
the data says.

## What is actually wrong with it

**It has almost no dynamic range.** All 19 compounds land in 1.52 log units — a 2.07
kcal/mol window from salicylic acid to quercetin. The mean disagreement between Boltz-2's
own two affinity heads is 0.68 log units (0.93 kcal/mol), **45% of the entire range it
spans across 19 chemically unrelated molecules**, with a maximum of 1.41. The model is not
sorting these compounds by anything; it is emitting a narrow band of values whose internal
noise is nearly half their spread.

**Methyldopa ranks 5th of 19.** Better than docking managed (7th-8th of 19), but above it
sit quercetin, nicotine, dopamine and methyldopa-des-carboxy. That last one is a *measured
inactive* — removing methyldopa's carboxylic acid abrogates activity (Ostrov 2018 SAR) —
and the model scores it 0.23 log units tighter than methyldopa.

**Quercetin wins for the fifth time.** This is the one thing it does share with all four
docking functions, and the decoy control fails again.

## Final state of the pre-registered criteria

| criterion | result | |
|---|---|---|
| PRIMARY: both actives above all four inactives (series) | 8/8 pairs, AUC 1.000 | PASS |
| but the two affinity heads alone | AUC 0.625, 0.750 | not robust |
| CALIBRATION: methyldopa dG within 1.5 of -6.26 | -6.28 | PASS (luck; see BOLTZ2.md) |
| DECOY CONTROL: quercetin must not outrank methyldopa | 1st of 19 | **FAIL** |
| CONFOUNDER: \|r(pred, heavy atoms)\| < 0.5, 19 compounds | -0.513 | **FAIL, on one point** |
| CONFOUNDER: \|r(pred, formal charge)\| < 0.5 | all neutral as drawn | undefined |

Two further correlations, not pre-registered, reported for completeness: clogP -0.376,
TPSA -0.193. Neither breaches.

## The honest summary

Boltz-2 cannot do this task, and it fails it differently from docking. Docking found a bulk
property (size) correlated with the label and ranked by it. Boltz-2 does not appear to rank
by any bulk property we measured — it just has no resolution at this scale. Its own two
heads disagree by half its total dynamic range, so there is nothing for a ranking to stand
on.

That is a less tidy finding than "a fifth size artefact", and it is the one the data
supports. The pre-registered confounder limit did its job in both directions here: it
flagged a breach, and checking *why* it broke is what overturned the conclusion drawn from
the smaller set.
