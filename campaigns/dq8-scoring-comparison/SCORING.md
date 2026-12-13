# Does a different scoring function fix it?

Follow-up to [dq8-pocket-validation](../dq8-pocket-validation/VALIDATION.md), which showed
the pocket was not the problem. Same structure, same labelled set, same pre-declared
criteria, P6 only, two scoring functions.

**No. Vinardo fails too, and slightly worse. The problem is not which empirical scoring
function you pick.**

AD4 scoring is excluded: it needs precomputed AutoGrid maps this pipeline does not build.

---

## Result

| | Vina | Vinardo |
|---|---|---|
| methyldopa rank | 7 / 19 | 8 / 19 |
| Beats all 3 measured inactives | yes | yes |
| Decoys scoring better than the active | 4 / 12 | 6 / 12 |
| Verdict against pre-declared criteria | **FAIL** | **FAIL** |

## The number that settles it

Correlation between docking score and heavy-atom count, across the 19 compounds in P6:

| | r |
|---|---|
| Vina score vs molecule size | **−0.88** |
| Vinardo score vs molecule size | −0.70 |
| Vina vs Vinardo | 0.84 |

A correlation of −0.88 means about three quarters of the variance in the ranking is
explained by how many atoms a compound has. The screen is, numerically, a size sorter
with noise on top. Vinardo is less size-driven but ranks the active lower, and the two
functions agree with each other at 0.84 — they are variations on one empirical scheme,
not independent opinions.

The same four compounds top both lists: quercetin, naproxen, tryptophan, carbidopa. They
are simply the largest aromatics present.

## The part that does work, under both functions

Methyldopa outscores all three of its measured-inactive close analogues under Vina **and**
under Vinardo:

| Analogue (measured inactive) | Vina margin | Vinardo margin |
|---|---|---|
| α-methylnorepinephrine | +0.51 | +0.34 |
| methyldopa-des-carboxy | +0.44 | +0.16 |
| α-methyl-phenylalanine | +0.19 | +0.34 |

Two scoring functions independently order a congeneric series the way the laboratory
measurements do. The margins are small, inside Vina's stated error, and rest on one
active, so this is suggestive rather than established. But it is the only consistent
signal in either campaign, and it points somewhere useful.

## What this changes

**Screening a large, chemically diverse library against DQ8 with empirical docking is not
supported by this evidence.** More compute makes that worse, not better: a billion
compounds would yield a confident ranking of molecular weight. Neither available scoring
function fixes it, so the fix is not a flag.

**Ranking analogues around a compound already known to bind looks viable.** That is what
both functions did correctly, twice. It needs no large actives set, it suits the pocket and
pose setup that already demonstrably work, and it is a real medicinal-chemistry task:
methyldopa binds DQ8 at 26 µM and has known liabilities, so better analogues of it are
worth having.

That is a narrower project than a billion-compound screen, and a more defensible one.

## Honest limits

One active and three inactives. Two scoring functions from the same family. A single rigid
receptor conformation. The congeneric signal could still be coincidence, and the way to
find out is more measured actives, which remains the binding constraint on everything here.

## Reproducing it

```bash
export PYTHONPATH=src VINA_BINARY=./bin/vina
python3 -m dq8screen.cli -c campaigns/dq8-scoring-comparison validate
```

About 16 minutes on one core.
