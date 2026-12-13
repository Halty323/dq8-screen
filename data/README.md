# The published DQ8 screen, as data

Everything here was transcribed from the supplementary material of:

> Ostrov DA, Alkanani A, McDaniel KA, et al. *Methyldopa blocks MHC class II
> binding to disease-specific antigens in autoimmune diabetes.* J Clin Invest.
> 2018;128(5):1888–1902. doi:10.1172/JCI97739

Open access. Supplement at <https://www.jci.org/articles/view/97739/sd/1>.

## `ostrov_supp_tables.psv`

Pipe-separated. 181 rows, 178 unique PubChem CIDs: every compound the paper
screened in silico and tested in vitro.

| column | meaning |
|---|---|
| `table` | `1`, `4`, `6`, `9` = Supplemental Tables 1–4, the top-scoring library compounds for pockets P1, P4, P6, P9. `fda6` = Supplemental Table 5, the top 39 FDA-approved drugs docked to P6 |
| `compound_no` | the compound's number within its table, as the paper numbers it |
| `nsc` | NSC number, NIH Developmental Therapeutics Program repository |
| `pubchem_cid` | PubChem compound identifier, as the paper gives it |
| `dock_score` | the paper's molecular docking score. DOCK 5.1.0, AMBER energy (van der Waals plus Coulombic) with contact scoring and bump filtering |
| `overall_rank` | rank within the 139,735-compound library screen, or within the 1,207-drug screen for `fda6` |
| `note` | the paper's own per-compound remarks, where it has any |

Two compounds recur across pockets, so 181 rows give 178 unique CIDs.

**What is not here: activity.** The paper reports that 109 of the 142 library
compounds blocked T-cell responses and 10 of the 39 drugs did, but which ones
is shown only as bar charts in Figures 1 and 4. Per-compound activity for these
181 is not recoverable from the text and would have to come from the authors.
Only the compounds named in the main text and in Supplemental Table 6 have
known labels, and those are in
`campaigns/dq8-electrostatics/validation.yaml` with their evidence.

**Two identifications worth having.** TATD, the nanomolar blocker the paper
draws from the P6 hits, is NSC 4436 / CID 87571,
1,3,6,8-tetraazatricyclo[4.4.1.1(3,8)]dodecane, `C1CN2CN1CN3CCN(C3)C2`, and it
sits 29th of the 34 P6 selections by their own score. α-methyldopa is NSC
169916 / CID 38853, and it is 24th of the 39 drugs.

## `pubchem_props.csv`

Fetched from PubChem's PUG REST API for all 178 CIDs by `scripts/fetch_pubchem.py`:
title, SMILES, formula, molecular weight, heavy-atom count, XLogP, TPSA,
H-bond donors and acceptors, rotatable bonds, formal charge. Retrieved
13 December 2026. Entries for salts carry the counter-ion in the SMILES; the
pipeline strips it to the largest covalent fragment and records what it
dropped.

## What the scripts do with it

- `scripts/fetch_pubchem.py` — rebuilds `pubchem_props.csv` from the CID list.
- `scripts/analyse_ostrov.py` — the size-confounder test on the paper's own
  scores, per pocket. This is where the +0.05 in P6 comes from.
- `scripts/build_testset.py` — emits the P6 compounds as test-set YAML, with
  the aza-cage chemotype assigned by SMARTS.

All three expect to be run from the repository root.
