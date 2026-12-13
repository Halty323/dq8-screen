# dq8-screen

One screening campaign against the HLA-DQ8 P1 pocket, run by hand, published openly.

This is step 1 of the build order in the project architecture: prove the science pipeline
works end to end and produce something real to show a lab, before any server, volunteer
client or game exists. The work-unit split is already here, so the same campaign can be
handed to a distributed queue later without changing the science.

**Nothing here has been tested in a laboratory.** Docking scores rank candidates; they do
not measure binding. Read the pilot result below before trusting any number in this repo.

---

## What it does

```
campaign.yaml  →  register   freeze and hash the definition (the pre-registration)
               →  prepare    fetch 1JK8, strip the peptide, build the receptor and box
               →  run        dock each work unit, one JSON result file per unit per client
               →  check      re-dock controls, compare with locked reference scores
               →  publish    results.parquet, consensus.csv, shortlist.json, manifest.json
```

The target is HLA-DQ8 presenting an insulin peptide, from PDB entry
[1JK8](https://www.rcsb.org/structure/1JK8), "Crystal structure of a human insulin
peptide-HLA-DQ8 complex". The docking box is centred on the P1 anchor pocket, computed as
the centroid of the crystallographic peptide's residues 1–5. That centre is recomputed from
the structure on every run and the campaign fails if it has moved.

## Running it

```bash
pip install -r requirements.txt
./scripts/get_vina.sh ./bin            # AutoDock Vina 1.2.5
export PYTHONPATH=src VINA_BINARY=./bin/vina

python3 -m dq8screen.cli register      # freeze the definition
python3 -m dq8screen.cli prepare       # structure → receptor.pdbqt + box
python3 -m dq8screen.cli lock-controls # reference scores, on a machine you trust
python3 -m dq8screen.cli run           # dock all 4 units (~7 min, 24 compounds)
python3 -m dq8screen.cli replicates    # agreement between clients
python3 -m dq8screen.cli publish       # write the public record
```

`DQ8_CLIENT_ID=some-name` labels which machine produced a result. Run the same unit under
two names to create a replicate.

Tests: `python3 -m pytest tests/ -q` (15 tests, no docking, ~2s).

## The pilot result, honestly

The pipeline works. 24 compounds docked, 0 failures, 30 raw results including one
replicated unit. Replicate spread was 0.00 kcal/mol, so with a fixed seed the method is
exactly reproducible across clients.

**The science result is negative, and that matters more than the pipeline working.**

| Rank | Compound | kcal/mol | Ligand efficiency |
|---|---|---|---|
| 1 | quercetin | −7.46 | 0.339 |
| 2 | naproxen | −7.00 | 0.411 |
| 3 | benserazide | −6.79 | 0.340 |
| 4 | ibuprofen | −6.19 | 0.413 |
| 5 | l-tryptophan | −6.14 | 0.409 |
| 6 | **methyldopa** | **−5.76** | 0.384 |
| … | … | … | … |
| 24 | metformin | −4.69 | 0.521 |

Methyldopa is the one compound in this set with published evidence of blocking DQ8
antigen presentation ([Ostrov et al., JCI 2018](https://www.jci.org/articles/view/97739/pdf)).
It ranks **sixth**, below naproxen, ibuprofen and quercetin, none of which has any reason
to bind DQ8. The top of the list is essentially sorted by molecular size, which is the
oldest failure mode in docking: raw affinity scores reward atom count.

So this configuration does not enrich the known binder. Running it over a billion
compounds would scale that failure, not fix it.

### This has since been followed up, and the pilot had two separate problems

The [validation campaign](campaigns/dq8-pocket-validation/VALIDATION.md) ran the
retrospective check and found both:

1. **The pilot screened the wrong pocket.** The published methyldopa site is P6, 16.9 Å
   from the box used here. Methyldopa was never predicted to bind P1, so this result was
   over-determined.
2. **The scoring does not discriminate in any pocket**, including the right one. The same
   four large aromatic decoys outrank methyldopa everywhere.

A correction to what this file first said: ligand efficiency does **not** rescue the
ranking. Measured properly, methyldopa falls to 15th of 19 by score per heavy atom.
Normalising for size trades a bias toward large compounds for a bias toward tiny ones.

One genuine positive came out of it: in the correct pocket, the best methyldopa pose
reproduces both hydrogen bonds from the published binding model, within 2.9 Å. The
receptor setup and the docking geometry are sound. The scoring function is the problem.

A [second follow-up](campaigns/dq8-scoring-comparison/SCORING.md) tested whether a
different scoring function helps. It does not: Vinardo fails the same criteria and ranks
the active slightly lower. Across the 19 compounds, Vina's score correlates with
heavy-atom count at **r = −0.88**, so roughly three quarters of the ranking is explained
by molecule size alone.

The one consistent positive, under both scoring functions: methyldopa outscores all three
of its measured-inactive close analogues. Ranking analogues around a known binder looks
viable; screening a diverse library does not.

Read `campaigns/dq8-pocket-validation/VALIDATION.md` and
`campaigns/dq8-scoring-comparison/SCORING.md` before using anything here.

## Design notes

**The campaign definition is the pre-registration.** `campaign.yaml` is hashed to produce
the campaign id, and the hash covers the shortlist cutoff and the docking binary's sha256.
Editing it after registration is refused: results produced afterwards would not belong to
the published campaign. A changed method is a new campaign, never a revision, because a
published screen whose definition shifted afterwards is worthless to a reader.

**Verification has two layers, and neither is trusted alone.** Control ligands with locked
reference scores catch a broken or modified client. Replicated units catch
irreproducibility. Both ran clean here. Per the architecture, the shortlist is still
re-docked centrally before any compound is ordered: the volunteer network is a filter, not
the last word.

**Results are append-only.** One file per (unit, client), so a replicate never overwrites
the first machine's answer, and the consensus step reports the mean and the spread rather
than silently picking one.

**Everything is published, negatives included.** `results.parquet` holds every result from
every client. The compounds that scored badly are half the value to the next person.

## Layout

```
campaigns/dq8-p1-pilot/
  campaign.yaml                  the pre-registration
  library.smi                    24 compounds: catechol/amino-acid series plus decoys
  published/                     the public record (this is also the live record)
    campaign.registered.json     frozen definition + hash
    controls.lock.json           reference scores for methyldopa and caffeine
    results.parquet / .csv       every result from every client
    consensus.csv                one row per ligand, mean and spread
    shortlist.json               candidates past the pre-declared −6.0 cutoff
    manifest.json                counts, checks, licences, caveat
  _work/                         scratch: structure, receptor, poses (not published)

src/dq8screen/
  campaign.py   definition, hashing, append-only guard, work units
  receptor.py   fetch, strip, recompute the box, prepare the PDBQT
  ligands.py    SMILES → 3D → PDBQT, deterministic
  dock.py       run one work unit
  verify.py     controls and replicate agreement
  publish.py    the public record
  cli.py        the commands above
```

## Licences

The repository is licensed **Apache-2.0** (see `LICENSE`). Data CC BY 4.0, candidates and
designs CC0. Published as produced, with no embargo, per the project's openness decision.

One inconsistency, left deliberately: both campaign definitions record `license_code: MIT`,
because that was the intent when they were registered. Those files are hashed into their
campaign ids, so editing them would invalidate the published records. `LICENSE` is
authoritative; the next campaign definition should say Apache-2.0.
