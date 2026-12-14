# dq8-binder-fold — registered 14 December 2026, **not yet run**

Campaign id `dq8-binder-fold-bc136b1ae82c`, the SHA-256 of
[`campaign.yaml`](campaign.yaml) over its canonical JSON form. Nothing in this
directory is a result. No GPU has executed any part of it. This file exists so
that what was decided in advance is on the record before anything is measured,
which is the only thing that makes the rest of it worth reading afterwards.

## What it is for

The pilot ([`../dq8-binder-pilot/PILOT.md`](../dq8-binder-pilot/PILOT.md))
designed ten backbones at the consensus TCR footprint and scored them on
geometry. Zero of ten passed, as pre-registered. The informative part was the
manner of the failure: RFdiffusion3 found the site — a random pose buries a
median 43 Å² of the footprint and these buried 769–1060 — and then over-reached
it, burying a median 1,006 Å² where a real T cell receptor buries about 902 and
spilling a median 90 Å² off the patch against a real receptor's ~24. All ten
failed on specificity alone.

Nothing in the pilot asked whether the sequences written for those backbones
fold into those backbones. That is the filter that did the work in the
published precedent — 100 backbones in, 4 out, 2 of 5 synthesised bound — and
until a model that did not generate a design predicts the same shape from its
sequence alone, a design is a shape and not a protein.

## The three changes, and why each one

| change | from | to | why |
|---|---|---|---|
| binder length | 85–115 aa | **60–85 aa** | the pilot asked for 85–115 and got 90 and 93; a 90-residue protein is already too big for this patch, which is why it spills |
| backbones | 10 | **100** | the precedent sampled 100 and got 4 through; ten could never say anything about yield. Measured cost: 25 min, ~12 ¢ |
| forward fold | none | **RoseTTAFold3 on every sequence** | the point of the campaign |

Plus a seed, `20261214`, registered before the run. The pilot set none anywhere
— `campaign.yaml` had none, the script passed none, and rfd3's own default is
`seed: null` — so its ten backbones existed only on the rented pod and cannot
be regenerated. A seed can only be added honestly before a definition is
hashed; retrofitting one into a campaign already run would be a different
campaign wearing the old one's id.

## What has to be true for a design to pass

Geometry, inherited unchanged from `dq8-cover-objective` at the weakest of four
real receptors: coverage ≥ 867.7 Å², specificity ≥ 0.973, zero hard clashes
against the full structure.

Fold, new here: self-consistency CA RMSD ≤ 2.0 Å against the backbone the
sequence was written for; overall pLDDT ≥ 0.80; and for anything that gets as
far as the complex arm, ipTM ≥ 0.50, worst binder-to-target PAE ≤ 10 Å, and the
*predicted* complex must itself clear the geometry thresholds.

**pLDDT is on 0–1 here, not 0–100.** RF3's `confidence_loss.yaml` sets
`plddt.max_value: 1.0`. The field's usual "pLDDT > 80" is 0.80. A threshold
written as 80 would reject every design ever produced and the campaign would
read as "nothing folded".

**Expected: zero passing.** Nought to four would be consistent with the
precedent's rate against a weaker filter than this one. More than ten passing
is to be treated as a suspected bug — in the fold scoring, the chain mapping or
the frame — until the frame RMSDs, the clash counts and the controls have been
read by hand.

## One sharp prediction, with its comparison numbers already fixed

**H1: binders of 60–85 residues bury less area off the footprint than the 90–93
residue binders of the pilot.** One-sided Mann-Whitney U, α = 0.05, against the
pilot's ten off-footprint values, which are written into `campaign.yaml` and so
are inside the hash:

```
131.0  79.4  117.8  138.9  50.2  63.3  150.7  52.4  101.4  67.4    median 90.4
```

They are total buried minus coverage, per design, derived from the table in
`PILOT.md` — published and merged before this campaign was registered. The
pilot's ten came from an unseeded run that cannot be regenerated, so this is a
comparison against published numbers rather than against a rerun, and ten
points carry a wide interval. The effect size is reported beside the p-value
for that reason; a small shift means nothing even if the test clears α.

## Four controls, and what each one can refuse

1. **Known-answer scorer.** The real T1D3 receptor spiked through the scoring
   path, in the gzipped mmCIF format rfd3 emits, must reproduce 878.7 Å² and
   0.9737. This is the only thing that has ever caught the two chain-mapping
   bugs in this pipeline; both returned confident wrong numbers and raised
   nothing. The run aborts if it fails.
2. **Is the complex arm interpretable at all?** DQα + DQβ + peptide folded
   single-sequence with no binder, compared with 1JK8 over the groove domains.
   Over 3.0 Å and the complex arm is reported as uninterpretable and its
   criteria are not applied — an interface predicted against a target in the
   wrong shape says nothing. This is deliberately not a blind test of RF3:
   1JK8 is in the PDB and almost certainly in its training data, and all the
   complex arm needs is that the target geometry is right.
3. **Leak.** RF3 conditions on input coordinates for any token flagged
   `is_input_file_templated`, and at inference that flag is honoured. If a
   coordinate reached the model, every self-consistency RMSD would collapse
   towards zero and nothing in the output would say so. The guarantee here is
   that there is no coordinate to leak: the input JSON carries `seq`,
   `chain_id` and `chain_type` and nothing else, and `template_selection`
   stays null. That is asserted by a test over the written file rather than
   measured on the GPU, which is the stronger of the two — a test says no
   coordinate ever reaches the model, where folding one sequence from two
   inputs and finding agreement would only say that two predictions happened
   to agree. **If a later campaign feeds CIF or PDB inputs, this control has to
   become the empirical one.**
4. **Scramble decoy.** Ten composition-preserving shuffles through the same
   monomer path. More than one of ten clearing the self-consistency filter
   means the filter is measuring how foldable a composition is rather than
   whether this sequence folds into this backbone — the same mistake the
   peptide track's models made with hydrophobicity, caught then by exactly
   this control and by nothing else.

Four confounder limits are registered too, all at |r| < 0.5: coverage against
binder length, self-consistency RMSD against binder length, pLDDT against
binder length, and specificity against total buried area. The recurring
failure of this project is a score that tracks a bulk property instead of the
thing it claims to measure — molecular size in the docking arms, hydrophobicity
in the peptide arms, interface size in the pilot — and each time a limit like
these caught it while the headline number did not.

## The one cost nobody knows

Design is measured at 14.7 s a backbone. A forward fold has never been run by
this project and its cost is unknown to within an order of magnitude: 400
sequences could be twenty minutes or eight hours. So
[`../../scripts/runpod_fold.sh`](../../scripts/runpod_fold.sh) folds five,
measures, projects the cost of the rest, and stops if the projection exceeds
the budget registered in `campaign.yaml` (180 minutes) rather than quietly
spending it. The probe's five are the first five of the seeded order, so
nothing measured is thrown away.

Sequences are folded in an order fixed by the seed and not by any score, so a
budget that runs out leaves a subset that is random with respect to the thing
being measured. How many of the 400 were folded is part of the report.

**That measurement is the campaign's floor.** Even with zero designs passing
anything, the run returns what a forward fold costs on known hardware, which
is what any later design round has to be budgeted from.

## Not a candidate for anything

A design that clears every criterion in this file is a computational
hypothesis about a protein that has never been made. Saying otherwise would be
the one failure this project has avoided so far.

## How to run it

```
bash scripts/fetch_assets.sh /workspace    # first, on a box that costs cents
bash scripts/runpod_fold.sh                # then, on the GPU
```

Everything either side of the GPU is testable here and is tested: 192 tests,
including the self-consistency RMSD's invariance to rotation, its refusal of a
mismatched sequence, the Mann-Whitney implementation against values computed
with scipy, the survivors gate needing both criteria rather than either, and
every block of Python embedded in the two pod scripts compiling — a syntax
error in one of those would otherwise surface on a GPU that bills by the hour,
several steps into a run, after the weights had been downloaded.
