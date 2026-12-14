# The surface a T cell reads on HLA-DQ8 + insulin

Campaign `dq8-tcr-footprint-74695f935a19`, run 13 December 2026.
Pre-registration: `campaign.yaml`, hashed into that id. Results:
`published/footprint.json`, `published/consensus_footprint.json`.

**Verdict: FAIL** (six of seven criteria passed; the seventh was a metric
calibration control and it failed for a reason that is reported in full below
and corrected in a separate campaign, `dq8-cover-objective`).

## What was asked, and why it had to be asked first

Track B of this project proposes to design a protein that physically covers the
part of the HLA-DQ8 / insulin-peptide complex an autoreactive T cell binds, so
that the T cell cannot read it. The small molecule it replaces tried to sit
*inside* the groove and block peptide loading; four scoring functions failed to
rank such molecules and the approach was retired (`SCORING-FAILURE`, PR 1).
Covering the outside is a different proposition.

It rests on an assumption nobody had checked. "The part a T cell binds" is only
a design target if it is *one* patch. T cell receptors are not antibodies; they
dock on class II molecules in a roughly conserved diagonal orientation, but
"roughly" is doing real work in that sentence, and the receptors that matter
here are a specific, small, autoreactive set. If each of them reads a different
face at a different angle, there is nothing single to cover, and no amount of
GPU time spent on design would reveal that.

It is a question about geometry, it needs no model and no GPU, and three such
receptors have been crystallised in the act:

| entry | receptor | peptide in the groove |
|---|---|---|
| 6DFX | T1D3 | insulin B:9-23 mimotope p8E9E (two copies in the asymmetric unit) |
| 6XCO | A1.9 | hybrid insulin peptide |
| 6XCP | A2.13 | hybrid insulin peptide |

All three are HLA-DQ8 (DQA1\*03:01 / DQB1\*03:02), the same molecule as 1JK8,
the reference complex this project has used from the start, and all three came
from people with type 1 diabetes.

## A trap that would have produced a wrong answer silently

These four entries do not share a residue numbering, and nothing warns you.

- 6DFX numbers its fused peptide `-27..-17` and its β chain in step with 1JK8.
- 6XCP numbers peptide, linker and β chain continuously, so 1JK8's β3 is its β30.
- 6XCO does the same with a different offset, so 1JK8's β3 is its β45.

Taking contacts by residue number across these files yields a footprint
displaced by tens of residues, on real surface, with no error raised. So the
method does not read residue numbers. It aligns each chain's sequence to the
reference, superposes the groove domains (α1 1-84, β1 1-95) with Kabsch on the
aligned-and-identical Cα pairs, moves each receptor into 1JK8's frame, and takes
every contact there. Afterwards there is one numbering: 1JK8's.

Superposition RMSD was 0.54-0.56 Å across all four, on 175-176 Cα pairs, with
0-1 correspondences dropped by the outlier pass. The frames agree.

## Result: there is one patch, and the peptide is a third of it

| | value | criterion |
|---|---|---|
| same receptor, two crystal copies (noise floor) | **1.000** | ≥ 0.70 |
| mean pairwise overlap, three distinct receptors | **0.747** | ≥ 0.50 |
| T1D3 vs A1.9 / T1D3 vs A2.13 / A1.9 vs A2.13 | 0.828 / 0.724 / 0.690 | |
| null: same-sized contiguous patches, 1000 draws | mean 0.177, p95 0.574 | observed must exceed p95 |
| consensus footprint (≥ 2 of 3 receptors) | **27 residues, 1,853 Å²** | ≥ 400 Å² |
| of which peptide residues | **9** | ≥ 2 |

The two crystallographic copies of T1D3 agree *exactly* — Jaccard 1.000 — so the
method itself contributes no measurable noise at this resolution, and 0.747
between different receptors is a real biological overlap rather than a
measurement artefact.

The null model matters. The groove face of a class II molecule is small and
convex; three random contiguous patches of ~26 residues each already overlap at
a mean Jaccard of 0.177, and 5% of draws reach 0.574. Without that number,
0.747 would be an uninterpretable figure that merely sounds high. It exceeds the
95th percentile of the null, so the agreement is not a consequence of the
surface being small.

**The consensus footprint, in 1JK8 numbering:**

- DQα (8): Asp55, Gln57, Phe58, Thr61, Asn62, Ala64, Val65, His68
- DQβ (10): Tyr60, Gln64, Glu66, Val67, Glu69, Arg70, Ala73, Asp76, Thr77, His81
- insulin peptide (9): Leu1, Val2, Leu5, Leu7, Val8, Gly10, Glu11, Arg12, Gly13

> **Correction, 14 December 2026.** The first version of this file, merged in
> PR 5, gave wrong residue identities on the DQα and DQβ lines. They were not
> read from `published/consensus_footprint.json`; they were written from
> memory of a diagnostic printout and were partly invented. The peptide line
> was correct. No computed result is affected — every number in this report
> came from the run, and `consensus_footprint.json` has been right throughout,
> which is what the code and the hotspot selection read. Only this prose list
> was wrong. The authoritative list is the JSON file, not this file.

Nine of 27 residues are the peptide itself. That is the clinically important
part of this result and the reason P5 was a pass/fail criterion rather than an
observation. A protein covering only the MHC helices would block DQ8 from
presenting *anything*, which in a person means suppressing a large part of their
CD4 T cell repertoire. A protein whose footprint includes the insulin peptide
has at least the opportunity to be selective for the complex that matters. It
does not prove selectivity — that needs the designs themselves, scored against
DQ8 carrying other peptides — but it establishes that the shared patch is
peptide-exposed rather than peptide-blind.

## Why C2 failed, and why that is the control working

C2 required a real receptor, in its own crystallographic pose, to bury ≥ 70% of
the consensus footprint's free solvent-accessible area. All four observed
receptors bury **47-48%**.

The diagnosis is not biological. Each receptor buries **902 Å²** of the complex
in total, which is an ordinary size for a T cell receptor interface, and 879 Å²
of that lands on the consensus footprint — only 24 Å² anywhere else. The
receptors are doing exactly what they are supposed to.

The denominator was wrong. A residue joins the footprint when any heavy atom
comes within 4.5 Å, and a long side chain can satisfy that with one atom while
pointing the rest of its surface away from the interface. Peptide Arg12
contributes 166 Å² of free area and a real receptor buries 2% of it. Per-residue
occlusion across the footprint runs from 0.02 to 1.00 with a median of 0.51:
three of 27 residues are buried past 90%, and the rest are partly buried because
most of their surface faces somewhere a binder at this site cannot reach.

So the 70% target was unreachable by construction, for any protein, including
the ones evolution built. A fraction-of-residue-SASA metric has a ceiling near
0.5 here. The control was there to catch exactly this class of error before any
design was scored against an impossible target, and it did.

`campaign.yaml` is append-only and stays as written, with its FAIL recorded.
The corrected objective is a separate campaign, `dq8-cover-objective`, and its
calibration is taken from the 902 Å² measured here rather than guessed again.

## What this does and does not establish

It establishes that the three characterised insulin-reactive DQ8 receptors
converge on one 27-residue, ~1,850 Å² patch that includes the peptide, far more
than chance would give, and that this can be measured reproducibly from public
structures with numpy alone.

It does not establish that *all* diabetogenic DQ8 receptors do. Three receptors
is three receptors. Epitope spreading and receptor diversity in type 1 diabetes
are real, and a fourth receptor could dock differently. The honest reading is
that the design target is well defined for the receptors that have been
characterised, and that any new DQ8-insulin ternary structure should be run
through this campaign as a test of that.

It says nothing about whether such a protein would help a patient. Covering a
peptide-MHC complex *in vitro* is a long way from altering an autoimmune
process in a person, and nothing in this project should be read as a medical
claim.

## Reproducing it

```
dq8screen -c campaigns/dq8-tcr-footprint footprint
```

Downloads 1JK8, 6DFX, 6XCO and 6XCP from RCSB, takes about six seconds on one
core, needs numpy and nothing else.
