# Does a scoring function that can see charge fix it?

Third in a series. [dq8-pocket-validation](../dq8-pocket-validation/VALIDATION.md) showed the
pocket was right. [dq8-scoring-comparison](../dq8-scoring-comparison/SCORING.md) showed Vina and
Vinardo both rank by molecular size. This run tests the obvious next explanation: that both of
those scoring functions are blind to electrostatics, and the published screen's was not.

**No. AutoDock4's scoring function fails too, and TATD — the only nanomolar compound in the
published work — comes 40th of 51. Four scoring functions have now failed on this target. The
problem is not the scoring function.**

---

## What is new in this run

The supplementary tables of Ostrov et al. (JCI 2018) were recovered in full, so the test set is
no longer one measured active and three measured inactives:

- **181 compounds** with NSC numbers, PubChem CIDs, published docking scores and ranks, covering
  everything they screened in silico and tested in cells. Structures for all 178 unique CIDs
  came from PubChem. The raw tables are in `data/`.
- **TATD identified**: NSC 4436, PubChem CID 87571, `C1CN2CN1CN3CCN(C3)C2`,
  1,3,6,8-tetraazatricyclo[4.4.1.1(3,8)]dodecane. Nanomolar against both DQ8-restricted TCRs.
- **The methyldopa series doubled**: Supplemental Table 6 gives six analogues scored against two
  TCRs. Two active (methyldopa, its ethyl ester), four inactive (α-methylnorepinephrine,
  α-methylphenylalanine, α-methyltyrosine, 3-O-methyl methyldopa). The earlier campaigns used a
  des-carboxy analogue inferred from the main text instead; the table supersedes it. Note that
  the ethyl ester is active, so a free carboxylate is not required, which the earlier SAR
  reading had assumed.
- **A chemotype to enrich for**: 13 of the 34 P6 selections are methenamine (tetraazaadamantane)
  cages, the scaffold TATD comes from. The paper states 12 share the tetraaza core; the
  structural definition used here, three or more ring N–CH2–N aminal bridges, picks 13 including
  TATD.

52 compounds, four scoring functions, 208 docks, about 35 minutes on four cores.

## The published screen was not ranking by size

The decisive number of the previous campaign was the correlation between docking score and
heavy-atom count: −0.88 for Vina. The same measurement on Ostrov et al.'s own published scores:

| set | n | r(score, heavy atoms) |
|---|---|---|
| P6 library hits | 34 | **+0.05** |
| P1 library hits | 39 | −0.58 |
| P4 library hits | 34 | −0.17 |
| P9 library hits | 35 | −0.01 |
| all library hits pooled | 142 | +0.15 |

Their engine was DOCK 5.1.0 with an AMBER energy including a Coulombic term. That was the
hypothesis this run was built to test, because Vina's and Vinardo's scoring functions have no
electrostatic term and no desolvation term at all.

These are top-ranked subsets, so the range is restricted and the correlations are attenuated.
The distribution is the stronger signal: their top hits have a median of 15 heavy atoms, the
same size as methyldopa, out of a 139,735-compound drug-like library.

## The partial charges were already in the files

The receptor PDBQT carries Gasteiger charges summing to −15.000 over 3,621 atoms, and every
ligand PDBQT carries its own. Vina's scoring function does not read that column. This is a
scoring-function limitation, not a preparation gap, so testing it needed no new input data —
only a scoring function that reads what is there. `smina` implements AutoDock4's scoring
function, with its Coulombic and desolvation terms, without the precomputed AutoGrid maps that
AutoDock Vina's `--scoring ad4` requires and that stopped the previous campaign from testing it.

## Result: four failures

Engine held constant where it matters: smina runs all three of its scoring functions over the
identical set, so a difference between them cannot be an engine difference. AutoDock Vina 1.2.5
is the fourth arm, tying the numbers back to the two earlier campaigns.

| | smina ad4 | smina vina | smina vinardo | vina 1.2.5 |
|---|---|---|---|---|
| r(score, heavy atoms) | −0.75 | −0.70 | **−0.42** | −0.71 |
| r(score, formal charge) | **+0.13** | +0.44 | +0.50 | +0.36 |
| methyldopa rank | 17 / 51 | 10 / 51 | 8 / 51 | 18 / 52 |
| methyldopa ethyl ester rank | 6 / 51 | 15 / 51 | 4 / 51 | 17 / 52 |
| **TATD rank** (nanomolar) | **40 / 51** | **50 / 51** | **51 / 51** | **50 / 52** |
| quercetin rank (decoy) | 2 | 1 | 1 | 1 |
| aza-cage median rank fraction | 0.68 | 0.84 | 0.84 | 0.80 |
| every active beats every measured inactive | no | no | no | no |
| **verdict against pre-declared criteria** | **FAIL** | **FAIL** | **FAIL** | **FAIL** |

Scores from different functions are not comparable in magnitude: AD4 returns a force-field
energy on its own scale, so its −24.3 is not better than Vinardo's −6.5. Only ranks within a
column mean anything, which is why every criterion is a ranking criterion.

## The three numbers that settle it

**TATD ranks 40th, 50th, 51st and 50th.** It is the only compound in the published work with
nanomolar potency. No function in this set puts it above the midpoint.

**Quercetin ranks first three times out of four.** It is a decoy with no reported DQ8 activity,
and it is the largest polyphenol in the set.

**The one arm that beat the size confounder swapped it for a charge confounder.** smina's
Vinardo cut the size correlation to −0.42, inside the pre-declared limit of 0.5 — and its charge
correlation rose to +0.50, outside the same limit, while still placing the aza-cage series at
0.84 of the way down the list. That symmetric pair of criteria was declared before the run for
exactly this reason: a function that has replaced one confounder with another has not improved.

## What else this run showed

**AD4's best methyldopa pose is worse, not better.** The pose check is run against the first
scoring function listed, which here is `smina:ad4_scoring`. Its best pose reaches DQα Asn62 at
3.3 Å but leaves DQβ Tyr30 at 7.9 Å, so it reproduces one published hydrogen bond of two. Vina's
best pose, in `dq8-pocket-validation`, made both at 2.78 and 2.86 Å. The scoring function with
electrostatics picks the worse pose. The earlier positive result stands; it was Vina's.

**One compound would not dock in smina.** NSC 621512, 1,4,7-triazacyclotridecane, a 13-membered
macrocycle, failed in all three smina arms and docked without complaint in Vina 1.2.5. smina is
built on Vina 1.1.2. The compound is excluded from smina's n = 51 and present in Vina's n = 52;
it is not an active and does not affect any verdict.

## What this means

Four scoring functions, spanning two engines, three empirical functions and one force-field
function with explicit electrostatics and desolvation, all fail on the same structure, the same
pocket and the same labelled set. Combined with the fact that the published screen's own ranking
did not predict potency either — TATD 29th of 34, methyldopa 24th of 39 — the conclusion is not
about tuning:

**A rigid-receptor docking score cannot rank ligands in the HLA-DQ8 peptide groove, and the
published precedent does not show otherwise. Its hits came from measuring a top-N selection, not
from the ranking.**

Reasons, in order of how much they probably matter. Methyldopa's measured affinity is 26 µM, or
about −6.2 kcal/mol, and its closest measured inactive is a single oxygen away; docking's error
bar of 2–3 kcal/mol is wider than the gap being asked about. An open 25 Å channel buries little
of a 15-atom ligand, so the terms that normally dominate a score go weak and size wins by
default. And the quantity that matters biologically is competition against a peptide that
anchors into four pockets at once, with exchange kinetics catalysed by HLA-DM, none of which a
single-ligand score represents.

## Honest limits

Three measured actives and four measured inactives, all from one paper. The aza-cage series is
labelled `unknown` because the paper reports 109 of 142 compounds blocking without saying which,
so the chemotype criterion rests on TATD's potency plus their own P6 enrichment, not on 13
measured actives. A single rigid receptor conformation throughout. And the aza-cage chemotype may
not be reversible binders at all: quaternary methenamine salts release formaldehyde on
hydrolysis, several screen-mates carry epoxide or allylic-halide alkylating groups, and a 77% hit
rate at 100 µM is consistent with reactive interference. If that is what they are, no scoring
function should rank them and this criterion is measuring the wrong thing. Ostrov et al. do
report TATD binding the peptide-DQ8 complex directly, which argues against pure reactivity for
TATD. Flagged, not resolved.

## Reproducing it

```bash
bash scripts/get_vina.sh ./bin
bash scripts/get_smina.sh ./bin
export PYTHONPATH=src VINA_BINARY=./bin/vina SMINA_BINARY=./bin/smina
python3 -m dq8screen.cli -c campaigns/dq8-electrostatics validate
```

About 35 minutes on four cores. `method.workers` sets the worker count; each dock gets one core,
so it changes the wall-clock time and no number.
