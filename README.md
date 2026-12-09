# Lid-Domain Conformational Gating, Serine Hydrolase Selectivity, and Clinical Trial Attrition Across Human Monoacylglycerol Lipase Inhibitors

Passed internal AI review (2026-12-07). The public PDF differs from the reviewed PDF only by a DOI band on page one.

**Author:** Jacob M. Bailey, Independent Researcher ([ORCID: 0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Date:** December 7, 2026  
**DOI:** [10.5281/zenodo.24958536](https://doi.org/10.5281/zenodo.24958536)  
**Preprint:** [MAGL_MGLL_Lid_Modulators_Preprint.md](MAGL_MGLL_Lid_Modulators_Preprint.md) | [MAGL_MGLL_Lid_Modulators_Preprint.pdf](MAGL_MGLL_Lid_Modulators_Preprint.pdf)

## Overview

This repository provides a fully reproducible, multi-modal structural, genetic, cheminformatics, and clinical synthesis of human monoacylglycerol lipase (MAGL / MGLL, UniProt Q99685) inhibitors, integrating all 34 human crystal structures through the November 25, 2026 atomic-resolution complexes (`31HU`, `31HW`, `31HZ`, `31JL`; *J Med Chem* 2026, PMID:43018548):

1. **Module 1 (`pdb_mgll_34structure_lid_audit.py`)**: Complete 34-structure human MGLL crystallographic archive (`1.14–2.70 Å`, 2009–2026), canonical Q99685 verification (`46` chains, `0` unexpected mismatches), `C222₁` unit-cell crystal-form stratification (Form B vs. Form C, `p = 2.68 × 10⁻⁵`), bridging crystallographic water auditing (`HOH 508/509/514/521/527` mediating oxyanion-hole engagement across `31HU–31JL` and `7ZPG`), 160-point Fibonacci-sphere Shrake–Rupley two-sided BSA with size adjustment (OLS, BSA/HA, size-matched `23–30` HA subset, leaving-group truncation), ASU multimer and periodic symmetry-mate packing checks, BH-FDR across all four portal metrics, and full-length cross-family BLOSUM62 conservation with a 1,000-draw permutation baseline (`MGLL`, `FAAH`, `ABHD6`, `ABHD12`).
2. **Module 2 (`mgll_genetics_and_chembl_selectivity_audit.py`)**: Live Open Targets Platform v4 genetic constraint (`MGLL`, `CNR1`, `CNR2`, `FAAH`, `ABHD6`, `ABHD12`, directly querying recessive PHARC syndrome via `MONDO_0012984`) and ChEMBL human MGLL bioactivity/selectivity auditing across `2,590` deduplicated parents (`2,111` exact `=` plus `479` left-censored `<` records, `98.7%` covalent), documenting left-censoring reversal (`OR = 0.82`), document-clustered bootstrap CIs (`87` documents), within-document paired Simpson's paradox (`19/23` studies covalent > reversible, `Δ = −1.28`), expanded SMARTS sensitivity, and exact plus right-censored selectivity against `FAAH`, `ABHD6`, and `ABHD12`.
3. **Module 3 (`mgll_clinical_trials_and_rdkit_cns_audit.py`)**: Live ClinicalTrials.gov API v2 census (`N = 59` verified studies) using the official `eligibilityModule.healthyVolunteers` boolean flag (`4/9 = 44.4%` vs. `3/12 = 25.0%`, `OR = 2.40`, `p = 0.397`; zero posted safety terminations) and RDKit Wager (2010) Table 1 CNS MPO benchmarking across all `32` co-crystallized human MGLL ligands plus `11` intact PubChem clinical and preclinical reference inhibitors (`N = 43`), including FDR control, probe exclusion, paper-level sensitivity, and the brain-penetrant `Bcpz 1.5` (`7ZPG`, `MPO = 2.99`) benchmark.
4. **Figures, PDF & Verification (`make_mgll_figures.py`, `build_pdf.py`, `verify_manuscript_integrity.py`)**: Four native-print-width 300-DPI multi-panel figures generated strictly from tracked CSVs, typeset preprint PDF, and automated table-to-CSV and prose-consistency integrity verification.

## Reproducibility

```bash
uv run --python 3.12 --with gemmi --with numpy --with scipy --with biopython --with requests python3 pdb_mgll_34structure_lid_audit.py
uv run --python 3.12 --with requests --with rdkit --with numpy --with scipy python3 mgll_genetics_and_chembl_selectivity_audit.py
uv run --python 3.12 --with requests --with rdkit --with numpy --with scipy python3 mgll_clinical_trials_and_rdkit_cns_audit.py
uv run --python 3.12 --with matplotlib --with numpy --with pillow --with rdkit python3 make_mgll_figures.py
uv run --python 3.12 --with markdown --with pymupdf python3 build_pdf.py
python3 verify_manuscript_integrity.py
```

Raw API responses and mmCIF files are cached under `.cache/` (gitignored) so every analysis script regenerates all tracked CSVs offline. All numeric CSV columns store full unrounded floating-point precision.

## License

MIT License — see [LICENSE](LICENSE).
