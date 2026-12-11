# Data and code: Predicting chaotic sorting permutations without exact state recovery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25089779.svg)](https://doi.org/10.5281/zenodo.25089779)

Archived on Zenodo: version 1.0.1, https://doi.org/10.5281/zenodo.25089779 (all versions: https://doi.org/10.5281/zenodo.25089778).

Preregistrations, amendments, experiment records and analysis scripts for the manuscript

> Xiaoyu Li, Zhigao Li, Zhiyuan Li. *Predicting chaotic sorting permutations without exact state recovery: the role of
> finite-precision orbit merging.* Submitted to *Communications in Nonlinear Science and Numerical Simulation*.

Corresponding author: Zhiyuan Li (lizhiyuan2064@126.com), College of Intelligent Science and Technology, Inner Mongolia
University of Technology, Hohhot 010080, China.

## Contents

| Folder | Experiment in the paper | Paper sections | Main outputs |
|---|---|---|---|
| `01_experiment_I_recovery/` | Experiment I: recovery of the observation-start state from one sorting permutation in binary64 (map and parameter known; 10-point parameter grid; fixed-point warm-up count) | 3.1–3.4 | Table 4, Fig. 3, Supplementary Tables S3–S4 |
| `02_coincidence_analysis/` | Post hoc coincidence analysis of all 12,000 recovery samples, and exact rational check of the states before each merger | 4.1–4.3 | Fig. 4, Supplementary Table S5 |
| `03_experiment_II_neighbours/` | Experiment II: controlled neighbouring starts with a precision sweep (p = 24, 32, 40, 53; fixed point) | 4.4 | Fig. 5 |
| `04_experiment_III_fixed_point/` | Experiment III: exhaustive fixed-point equivalence classes, warm-up, unknown parameter, pattern counts | 5.1–5.5 | Tables 5–6, Fig. 6, Supplementary Tables S6–S15 |
| `05_experiment_IV_distinguishers/` | Experiment IV: ordinal-pattern distinguishers, including the cross-machine replication (`replication_thinkpad/`, records of machine B) | 5.5–5.6 | Fig. 7, Supplementary Tables S16–S17 |
| `06_experiment_V_countermeasures/` | Experiment V: alternative permutation generators (G1 distinguishers, G2 unadapted recovery, G3 cost) and the cross-machine check of Experiment I (G0) | 6.3 | Table 7, Fig. 9, Supplementary Tables S22–S26 |
| `07_tables_and_figures/` | Scripts that generate the paper's tables and figures from the records | — | all tables and figures |

Each experiment folder contains the preregistration (`预登记_*.md`), its amendments (`*_修订N.md`) and SHA-256 digests
(`*.sha256`), the run and analysis scripts (`*.py`), unit tests (`tests/`), the formal records (`records*/`, JSON Lines,
one sample or cell per line; `.npz` for permutation sets) and the generated tables (`tables/`, `tables_w2.md`).

### Preregistrations

Every experiment except the case study began with a preregistration fixing configuration, metrics, decision rules and
random seeds; its SHA-256 digest was stored separately and written into every record. Later changes were written as
separate amendments stating whether the corresponding data had been seen.

| Experiment | Preregistration | SHA-256 (first 12 hex digits) | Amendments |
|---|---|---|---|
| I | `01_experiment_I_recovery/预登记_WP3.md` | `a33ae0507d88` | 1 (`e56e4c6a33a2`), 2 (`7a2eda335409`) |
| II | `03_experiment_II_neighbours/预登记_E1.md` | `9edc974c2e64` | — |
| III | `04_experiment_III_fixed_point/预登记_WP1.md` | `a9885a400ee6` | 1 |
| IV | `05_experiment_IV_distinguishers/预登记_WP2.md` | `d5cfcbbe76a0` | 1, 2 (`058998c0b289`), 3, 4 (`0d237ae8050a`) |
| V | `06_experiment_V_countermeasures/预登记_WP5.md` | `3d62b148a7c7` | — |

Verify with `sha256sum <file>` against the corresponding `.sha256` file. The preregistrations, amendments and table
headings are written in Chinese; the code, record fields and this README are in English. The project's internal work
package names map to the paper as WP1 → Experiment III, WP2 → IV, WP3 → I, E1 → II, WP5 → V.

## Changes made for publication

- **Hostnames pseudonymised.** In the records of Experiments II and V (and one table of Experiment V) the `host` field
  originally held the machines' hostnames; they were replaced by `machine-A` and `machine-B`, the labels used in
  Supplementary Section S1. No other byte of any record was changed. The record files whose SHA-256 digests are checked
  in `02_coincidence_analysis/exact_arithmetic_check/audit_summary.json` contain no hostname and are unchanged.
- **Paths.** Scripts are published as they were run and refer to the original project layout. To rerun them, either
  recreate that layout or adjust the paths:

  | Original location | Folder here |
  |---|---|
  | `wp3/` | `01_experiment_I_recovery/` |
  | `论文/创新性复核_20261115/诊断_WP3/` | `02_coincidence_analysis/diagnosis/` |
  | `论文/创新性复核_20261115/复审_72e8c90/` | `02_coincidence_analysis/exact_arithmetic_check/` (`audit.py` reads the root from `C_DIRECTION_ROOT`) |
  | `论文/创新性复核_20261115/E1/` | `03_experiment_II_neighbours/` |
  | `wp1/` | `04_experiment_III_fixed_point/` |
  | `wp2/` | `05_experiment_IV_distinguishers/` |
  | `wp5/` | `06_experiment_V_countermeasures/` |
  | `论文/draft/tables/`, `论文/draft/figures/` | `07_tables_and_figures/tables/`, `07_tables_and_figures/figures/` |

- **Not included.** Quick-run and probe outputs that do not enter any reported table; internal notes, run logs and
  handover documents; and the case study (Sections 6.1–6.2, Supplementary Tables S18–S21), whose working directory is
  interleaved with copies of the published papers it reproduces. The case-study code (our completed implementations of
  the two published schemes and the attack) is available from the corresponding author on request.

## Environment

Formal records were produced with Python 3.11–3.14 and NumPy 2.4–2.5 (versions are written into each record); figures
with matplotlib ≥ 3.6. Recovery experiments use only the four basic operations and `fmod`, which were bit-identical
across our machines; maps with transcendental functions (LSEM, Chebyshev, 1D-ECE) are platform dependent (Section 5.6).
`SHA256SUMS.txt` lists the digest of every file in this release.

## Licence

Code (`*.py`, `*.js`): MIT License (`LICENSE`). Records, tables and documents: Creative Commons Attribution 4.0
International (`LICENSE-DATA`). Please cite the paper and this dataset (`CITATION.cff`).
