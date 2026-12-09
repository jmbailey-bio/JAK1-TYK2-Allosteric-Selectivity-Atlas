# JAK1–TYK2 Allosteric Selectivity Atlas

Not yet passed internal AI review.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24919554.svg)](https://doi.org/10.5281/zenodo.24919554)
[![Verified Reproducible](https://github.com/jmbailey-bio/JAK1-TYK2-Allosteric-Selectivity-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/JAK1-TYK2-Allosteric-Selectivity-Atlas/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Allosteric TYK2 JH2 vs. Selective Catalytic JAK1/JAK3 Inhibition in Autoimmune Dermatology: 2026 Povorcitinib Crystal Forensics (`10PI`/`8S9A`/`6NZP`/`4OLI`), Human Skin Multi-Cohort Genomics, Indication-Stratified FAERS/DDI Safety, and Exit-Vector Analog Design**

**Author:** Jacob M. Bailey (`Independent Researcher`) — ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772) | **Zenodo Preprint DOI:** [10.5281/zenodo.24919554](https://doi.org/10.5281/zenodo.24919554)

## Overview

This repository provides a 100% live-verified, reproducible computational translational atlas integrating four primary data modalities:

1. **Human Genetics & Multi-Cohort Skin Genomics (`scripts/01_genomics_and_geo_cohorts.py`):** Open Targets v4 GraphQL target–disease scores (`56` pairs), Open Targets/gnomAD purifying constraint (`LOEUF`/`pLI`/`mis_z`), live UniProtKB + strict token-bounded ClinVar exact allele and `VCV` accession verification (`8/8` variants verified), and differential expression across `4` independent human autoimmune skin GEO series (`489` total biospecimens: `351` unique biospecimens in `5` primary contrasts + `138` non-lesional samples in paired sensitivity; `GSE121212`, `GSE13355`, `GSE68801`, `GSE151243`) spanning psoriasis, atopic dermatitis, alopecia areata, and hidradenitis suppurativa.
2. **Untruncated 2026 FDA Labels, Disjoint FAERS Forensics & Cluster-Deduplicated DDI Audit (`scripts/02_openfda_faers_ddi_and_labels.py`, `tests/test_openfda_fetch.py`):** Full 2026 FDA prescribing information (`SOTYKTU`, `RINVOQ` via DailyMed SPL XML v2, `CIBINQO`, `LITFULO`, `OLUMIANT`, `XELJANZ`), contemporaneous (`2022–2026`; observed latest `receivedate = 2026-09-30`, OpenFDA snapshot `2026-10-28`) strictly disjoint (`0` shared `safetyreportid`s) head-to-head FAERS stratification across PsO/PsA (including pure `PSORIASIS`-only vs. pure `PSORIATIC ARTHROPATHY`-only sub-stratification), AD (calibrated against exact-indication aggregate `dupilumab` negative control, `n = 219,627`), and AA across all five FDA Boxed Warning domains plus Section 5 cytopenia with drug-entry Suspect (`drugcharacterization = 1`) sensitivity checks, `11` estimable (`12` total) label-anchored exact two-sided Fisher DDI tests incorporating systemic ketoconazole filtering and heuristic union-find patient-cluster deduplication sensitivity bounds, and `26` offline unit tests.
3. **2026 Crystal Structure Forensics & `4OLI` Multi-Domain Coordinate Ablation (`scripts/03_pdb_jak_tyk2_sasa_and_ablation.py`):** Direct 160-point Shrake–Rupley SASA on June 2026 `PDB 10PI` (1.54 Å `JAK1 JH1` + `povorcitinib` `A1C68`, ASU Chains A/B), cross-isoform `JAK1`/`JAK2`/`JAK3`/`TYK2` superposition (`6BBU`/`6BBV`/`5TOZ`/`4OLI`), direct `4OLI` `TYK2 JH2–JH1` tandem coordinate ablation (`8S9A:ZSB` Chains A/B/C and `6NZP:LB7` Chains A/B confirming `0.000 Å²` modeled `JH1` occlusion while documenting internal missing residues across all `7` structures including `4OLI`'s `60` unmodeled residues and linker `872–888`), and Tien-2013 normalized `rASA` including `6NZP` Chain A vs. complete Chain B sidechain-truncation sensitivity at `TYK2 Ile684`.
4. **Crystal-Guided Exit-Vector Analog Hypotheses (`scripts/04_rdkit_jak1_tyk2_analog_design.py`):** Live ChEMBL/PubChem (`8/8`) and non-covalent RCSB CCD (`4/5`) chemical provenance plus `12` strict-chiral (`useChirality=True`, `uniquify=False`), symmetry-unambiguous exit-vector analog hypotheses (`0` unassigned stereocenters, `0` PAINS, `0` Brenk).
5. **300-DPI Figures & Preprint Build (`scripts/05_generate_figures.py`, `scripts/build_pdf.py`):** Four publication-grade figures generated `100%` dynamically from tracked `results/*.csv` files and compiled into [JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.pdf](JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.pdf).

## Reproducing the Pipeline

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v tests/test_openfda_fetch.py
python scripts/01_genomics_and_geo_cohorts.py
python scripts/02_openfda_faers_ddi_and_labels.py
python scripts/03_pdb_jak_tyk2_sasa_and_ablation.py
python scripts/04_rdkit_jak1_tyk2_analog_design.py
python scripts/05_generate_figures.py
python scripts/build_pdf.py
```

## Key Deliverables

- **Preprint (Markdown & PDF):** [JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.md](JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.md) | [JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.pdf](JAK1_TYK2_Allosteric_Selectivity_Atlas_Preprint.pdf)
- **Empirical Tables:** `results/*.csv` (`20` tracked CSV tables) + `results/*.json` (`5` JSON metadata/summary files: `genomics_summary.json`, `faers_summary.json`, `fda_2026_label_ddi_excerpts.json`, `pdb_summary.json`, `rdkit_summary.json`)
- **300-DPI Figures:** `figures/Figure1_Genomics_Skin_GEO.png` through `figures/Figure4_RDKit_ExitVector_Design.png`
