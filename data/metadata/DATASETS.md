# Datasets
| Dataset | Use | Licence | In repo | Check |
|---|---|---|---|---|
| Synthetic benchmark | generated from seeds by the code | MIT (code) | generated | digests |
| Strathclyde home-care record (Polnik et al. 2018) | case study, measured visits/travel | ODC-By | no (not redistributed) | SHA-256 in experiments/case_study.py |
| KU Leuven benchmark | not used by C | private | must not be added | - |

## Obtaining the Strathclyde record (not redistributed here)
1. Download the dataset from its publisher, the University of Strathclyde (Polnik 2018, DOI [10.15129/2d4885e1-bc24-414b-83ce-a846fb5c9689](https://doi.org/10.15129/2d4885e1-bc24-414b-83ce-a846fb5c9689)), under its ODC-By licence; cite the dataset when you use it.
2. Place `carers.csv`, `visits.csv` and `distance.csv` in one folder and pass it to `experiments/case_study.py <folder>`.
3. The script aborts unless each file matches the SHA-256 recorded in `experiments/case_study.py` (checked 2026-12-26: all three match; 1,480 / 6,805 / 236 data rows).
Skills and Delphi items in the case study are synthetic because the record has none; they are labelled `synthetic` in the exported provenance table and are never presented as observations.

## Shared legacy B/C control (provenance note, CG-C06)
The older public repository `opticare-xai-c` (a separate, earlier artifact, not constraintshap) contains `results.json`. Its git blob (c15255d2…, after LF normalisation) is identical to `results/r40_control_shipped.json` in the OptiCare B repository. It is a shared legacy B/C control. constraintshap, its tests, its evidence and the SoftwareX manuscript do not read or cite it (checked 2026-12-27).
