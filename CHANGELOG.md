# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.0.2] - 2026-12-22

This release revises dSTORMQuant for the manuscript revision (BIOINF-2026-2362.R1). Some results differ from v0.0.1 (see **Changed**).

### Added

- Mortensen localization-precision recalculation (`lp_calculation`), recomputed after each major pipeline stage.
- `use: true|false` switch for each localization filter (`sigma`, `intensity`, `localization_precision`, `p_value`).
- `filtering_report.json` in each output ZIP, listing which filters were applied.
- Batch run summary (`data/output/run_summary.txt` and `run_summary.json`) with the status, failure reason and duration of each file, and CLI exit codes (0 = all files completed, 1 = at least one file failed).
- Selectable AIM options under `drift_correction.aim_options` (`fft_peak_scale`, `exclude_self_round2`, `drift_reference`).
- Relative enrichment parameters under `colocalization.re` (`size_threshold`, `max_dist_log10`, `step_size_log10`) and the outputs `RE_per_region.csv` and `RE_binned_<primary>_in_<reference>_regions.csv`.
- Localizations removed by the drift-correction sanity checks are saved with the results (`*_before_drift_correction_removed_locs.csv`, `*_after_drift_correction_removed_locs.csv`).
- AIM validation scripts in `scripts/` (dSTORMQuant AIM, Picasso AIM options through dSTORMQuant, original Picasso AIM, and evaluation against ground truth).
- FINDER validation scripts in `finder_cpp/scripts/` (C++ and Python FINDER runners and cluster comparison).
- Unit tests under `tests/`, run in CI.
- `ATTRIBUTION.md`, `CODE_OF_CONDUCT.md`, `examples/README.md` and `LICENSES/AIM-LICENSE.txt`.

### Changed

- **AIM drift correction:** the default `fft_peak_scale` is now `intersect_d`, so the default options reproduce the MATLAB AIM of Ma et al. (2024). `search_diameter` remains available as an option.
- **Relative enrichment:** now follows Ejdrup et al. (2022). The reference channel is Voronoi-tessellated and the primary channel is counted, in both directions. Summary statistics include regions without primary localizations.
- **Quality filters:** if an enabled filter needs a quality column that a file lacks, that file now stops with a message naming the missing column and the `filtering.<step>.use` key to change.
- **Input checks:** quality columns must use the documented NimOS-style headers. A `z (nm)` column with non-zero values stops the file (2D analysis only), and an empty or all-zero z column is dropped with a warning.
- **Configuration:** unknown or misspelt keys in `config.yaml` are rejected.
- **Summary tables:** the summary CSVs in `data/output/` are reset at the start of each run instead of being appended to.
- **Documentation:** the user guide is now `docs/Supplementary Materials User Guide Karki et al.pdf`, and the README describes the current behaviour.

### Fixed

- Cell detection reports empty or degenerate input clearly instead of passing all localizations on.
- Write errors when saving result CSVs are no longer ignored.
- C++ FINDER uses the same `DbscanLoop` logic and numpy-compatible quantiles as the Python FINDER, so the two give comparable clustering.
- Frame and channel columns may contain missing values on load.
- The `visualization-steps` command finds its configuration, and ZIP extraction works with long paths on Windows.
- Scale-bar units in Napari screenshots.

### Removed

- `docs/dSTORMQuant_User_Guide.docx` (replaced by the PDF user guide).
- `finder_cpp/finder_bindings_example.py`.

## [0.0.1] - 2026-06-03

First release of dSTORMQuant, a Python package for automated, batch post-processing and quantitative analysis of 2D single-molecule localization microscopy (SMLM) data.

### Added

- Single- and dual-channel processing of SMLM localization CSVs, driven by a metadata Excel sheet and `config.yaml`.
- AIM drift correction.
- Localization filtering by sigma, photon count, localization precision and p-value.
- Temporal grouping.
- Cell detection (grid and Voronoi methods).
- Nearest-neighbour analysis.
- Clustering with DBSCAN, HDBSCAN and a C++ implementation of FINDER.
- Coordinate-based colocalization (CBC) and relative enrichment (RE).
- Napari screenshots, matplotlib plots and summary statistics, with one ZIP archive of results per experiment.
