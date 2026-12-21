# Attribution & Licenses

This repository reuses and adapts open-source algorithms and libraries for SMLM post-processing and analysis. We acknowledge and thank the original authors.

This file documents **provenance**, **what dSTORMQuant changed**, and **whether those changes are expected to alter numerical results** relative to upstream. Full third-party license texts are in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) (and [finder_cpp/LICENSE](./finder_cpp/LICENSE) for the FINDER port).

---

## AIM drift correction (MATLAB AIM → Picasso → dSTORMQuant)

**Algorithm:** Adaptive Intersection Maximization (AIM) — Ma, H., Chen, M., Nguyen, P. & Liu, Y. *Science Advances* 10, eadm7765 (2024), [doi:10.1126/sciadv.adm7765](https://doi.org/10.1126/sciadv.adm7765)  
**Code base 1 (MATLAB):** AIM by Hongqiang Ma, Maomao Chen, Phuong Nguyen and Yang Liu — [Zenodo record 11206225](https://zenodo.org/records/11206225) / [YangLiuLab/AIM](https://github.com/YangLiuLab/AIM) (`AIM/AIM.m`, `IntersectionMax.m`), Apache License 2.0  
**Code base 2 (Python):** Picasso `picasso/aim.py` — [jungmannlab/picasso](https://github.com/jungmannlab/picasso), authors of the AIM module: H. Ma, M. Chen, P. Nguyen, Y. Liu and R. Kowalewski; Copyright (c) 2016-2026 Jungmann Lab, MPI of Biochemistry, MIT. Picasso's AIM module is a translation of code base 1 and is covered by its Apache-2.0 license.  
**Picasso releases used:** `intersect1d`, `count_intersections`, `run_intersections`, `point_intersect_2d` and `get_fft_peak` follow Picasso 0.7.0-0.8.0; the round-2 self-exclusion (`exclude_self`, including its error message) follows Picasso 0.11.2.  
**Paths in this repo:**

| Component                 | Path                                                   |
| ------------------------- | ------------------------------------------------------ |
| Adapted AIM module        | `src/dSTORMQuant/processing/drift_correction/AIM.py`   |
| Per-file AIM driver       | `src/dSTORMQuant/processing/drift_correction/drift.py` |
| Dual-channel registration | `src/dSTORMQuant/core/pipeline.py`                     |

**License:** Picasso MIT notice in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §16; Apache-2.0 license and notice of the MATLAB code in [LICENSES/AIM-LICENSE.txt](./LICENSES/AIM-LICENSE.txt).

### AIM options and their origin

`drift_correction.aim_options` makes three existing upstream choices selectable. None of them is a dSTORMQuant invention.

| Option                | Value                       | Origin                                                         |
| --------------------- | --------------------------- | -------------------------------------------------------------- |
| `fft_peak_scale`      | `intersect_d` (default)     | MATLAB AIM; Picasso ≥ 0.11.2                                   |
|                       | `search_diameter`           | Picasso 0.7.0-0.11.1 (`get_fft_peak(roi_cc, 2 * roi_r)`)       |
| `exclude_self_round2` | `false` (default)           | MATLAB AIM; Picasso ≤ 0.11.1                                   |
|                       | `true`                      | Picasso ≥ 0.11.2                                               |
| `drift_reference`     | `frame0` (default)          | MATLAB `AIM.m` (`Drift_x - Drift_x(1)`)                        |
|                       | `mean`                      | Picasso ≥ 0.7.0                                                |

Picasso 0.11.2 dropped the search-diameter scaling because adjacent correlation bins are one `intersect_d` apart. `search_diameter` scales by `(2 * roi_r) / box` with `box = 2 * ceil(roi_r / intersect_d) + 1`; for the default `roi_r_nm: 60` and `intersect_d_nm: 20` this is 120/7 ≈ 17.1 nm per bin instead of 20 nm. dSTORMQuant therefore defaults to `intersect_d`; `search_diameter` remains available to reproduce results of dSTORMQuant versions before this change, which used it as the default.

### What dSTORMQuant adds

- Selectable `aim_options` (above)
- CSV ↔ HDF5 conversion and logging for this pipeline's localization schema
- Optional localization sanity filters before AIM (removed localizations are written to `*_removed_locs.csv`)
- Optional segment drift validation: replace segments whose relative drift exceeds a nm threshold with the mean of preceding valid segments
- Dual-channel workflow (pipeline): undrift each channel independently, then subtract cumulative channel-1 drift from channel-2 coordinates

### Effect on results

- The default option set (`intersect_d`, `exclude_self_round2: false`, `frame0`) reproduces the MATLAB AIM choices of Ma *et al.* (2024).
- `intersect_d` + `exclude_self_round2: true` + `mean` reproduces Picasso ≥ 0.11.2.
- Earlier dSTORMQuant versions defaulted to `search_diameter`; set it explicitly to reproduce those results.
- Enabling segment validation can change the drift trace and the corrected coordinates.
- Dual-channel cumulative-drift transfer changes channel-2 absolute coordinates relative to running AIM on each channel alone. It does not re-run AIM.

### Validation

- Comparison scripts in `scripts/` use the AIM datasets published with Ma *et al.* (2024) on Dryad: Liu, Y. (2024), [doi:10.5061/dryad.2v6wwpzw3](https://doi.org/10.5061/dryad.2v6wwpzw3). These are third-party data by their authors.
- Qualitative QC via Napari / drift plots in the pipeline

---

## Coordinate-based colocalization (CBC) via locan

**Method:** Malkusch, S. *et al.* Coordinate-based colocalization analysis of single-molecule localization microscopy data. *Histochem. Cell Biol.* 137, 1-10 (2012), [doi:10.1007/s00418-011-0880-5](https://doi.org/10.1007/s00418-011-0880-5)  
**Implementation:** [LOCAN](https://github.com/super-resolution/Locan) (Doose, 2022) `CoordinateBasedColocalization`, version 0.21.0 (pinned in `uv.lock`; `pyproject.toml` requires ≥ 0.20.0)  
**Path in this repo:** `src/dSTORMQuant/analysis/colocalization/CBC.py`

**Definition (as published):** for each localization *A_i*, the numbers of A and B localizations within increasing radii up to *R_max* are normalized by their counts within *R_max* and by area. The CBC value is the Spearman rank correlation of the two distributions, weighted by exp(−*E_{A_i,B}*/*R_max*), where *E_{A_i,B}* is the distance from *A_i* to its nearest B localization. Values range from −1 (anti-correlated) through 0 to +1 (colocalized). It is not a fraction of points within a radius.

**License:** BSD 3-Clause License (locan) — full text in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §1.

### What dSTORMQuant adds

- Channel separation and `x`/`y` → `position_x`/`position_y` renaming for locan
- Computation in both directions (Ch1→Ch2 and Ch2→Ch1)
- Plots and summary statistics of the per-localization CBC values

### Effect on results

- None: CBC values are those returned by locan for the same points, `radius` (*R_max*) and `n_steps`.

---

## Relative enrichment (Ejdrup)

**Method:** Ejdrup, A. L. *et al.* *Nature Communications* (2022), [doi:10.1038/s41467-022-32064-y](https://doi.org/10.1038/s41467-022-32064-y)  
**Code:** `RE_function.py` of [Ejdrup/relative-enrichment](https://github.com/Ejdrup/relative-enrichment) (commit `4f6def8`, 2022-07-29), Aske Lykke Ejdrup, MIT  
**Paths in this repo:**

| Component        | Path                                                                            |
| ---------------- | ------------------------------------------------------------------------------- |
| Ejdrup RE code   | `src/dSTORMQuant/analysis/colocalization/RE_function.py`                        |
| Pipeline wrapper | `src/dSTORMQuant/analysis/colocalization/relative_enrichment_colocalization.py` |

**License:** MIT License, Copyright (c) 2022 Aske Lykke Ejdrup — retained in `RE_function.py`; full text in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §18.

### What we changed in `RE_function.py`

- Renamed `RE` → `relative_enrichment`, `bin_RE` → `bin_relative_enrichment`, `bin_RE_area` → `bin_relative_enrichment_area`
- Rewrote docstrings; removed the deprecated `n_jobs=-1` argument of `cKDTree.query` (removed from SciPy)
- Numerical logic unchanged

### Workflow in the wrapper (follows Ejdrup)

- Argument order as upstream: `relative_enrichment(reference, primary)` — the reference species is Voronoi-tessellated, primary-species localizations are counted per finite reference region. Output columns: `Channel` = primary, `Reference_Channel` = reference.
- Expected density = total primary count / summed area of reference regions below the `size_threshold` percentile (default 99.5, as in upstream `bin_RE`).
- `RE_per_region.csv`: observed / expected primary count per reference region (the per-region ratio that `bin_RE` averages).
- `RE_binned_*.csv`: upstream `bin_RE` output per log10 first-order-distance bin (`max_dist_log10`, `step_size_log10` in `config.yaml`).
- dSTORMQuant adds both directions, scatter maps, histograms and summary statistics.

### Effect on results

- Per-region and binned values follow the published workflow. Earlier dSTORMQuant versions (before this change) tessellated the primary channel, normalized by (max(x) − min(x))² of both channels and replaced zero/infinite ratios by 0.1; results from those versions are not comparable.
- Regions with zero primary localizations are real values: they are kept in `RE_per_region.csv` and in the summary statistics (`N_zero_regions` gives their number); only the log-scale histogram cannot show them.

---

## FINDER (C++ port)

**Algorithm:** FINDER — Verzelli *et al.*, *Scientific Reports*, 2022  
**Source (original Python):** [NoldAndreas/FINDER](https://github.com/NoldAndreas/FINDER) (MIT, Copyright (c) 2021 Andreas Nold)  
**Reference implementation mirrored and validated against:** [finder_smlm](https://pypi.org/project/finder-smlm/) 0.0.4 (Andreas Nold, Pietro Verzelli; MIT, Copyright (c) 2022 Pietro Verzelli)  
**DBSCAN core:** [Eleobert/dbscan](https://github.com/Eleobert/dbscan) by Eleobert do Espírito Santo (MIT, Copyright (c) 2021) — `finder_cpp/include/dbscan.hpp`, `finder_cpp/src/dbscan.cpp`. Used unchanged apart from formatting and added includes; dSTORMQuant added `DbscanLabeledResult` / `dbscan_labeled` (marked in both files). Both FINDER modes run this code for every parameter combination.  
**Spatial index:** [nanoflann](https://github.com/jlblancoc/nanoflann) (BSD), vendored unmodified in `finder_cpp/third_party/nanoflann/` and compiled into the `finder_cpp` wheels  
**Paths in this repo:**

| Component                | Path                                                                               |
| ------------------------ | ---------------------------------------------------------------------------------- |
| C++ port + CLI           | `finder_cpp/`                                                                      |
| DBSCAN (Eleobert)        | `finder_cpp/include/dbscan.hpp`, `finder_cpp/src/dbscan.cpp`                       |
| Python bindings          | `finder_cpp` / `finder_bindings.cpp`                                               |
| Pipeline entry           | `cluster_with_finder` in `src/dSTORMQuant/analysis/clustering/cluster_analysis.py` |
| Spatial index (vendored) | `finder_cpp/third_party/nanoflann/`                                                |

**License:** MIT License (original FINDER, finder_smlm, Eleobert/dbscan and this C++ port); BSD (nanoflann). Notices: [finder_cpp/LICENSE](./finder_cpp/LICENSE) (shipped with the wheels) and [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §17, §20-22.

C++ port copyright (c) 2026 Suraj Karki, Biochemistry and Molecular Medicine — Medical School OWL, Bielefeld University.

### What we changed

- C++ port of the FINDER logic for performance (optional pipeline backend)
- `dbscan_labeled` (sklearn-style labels and core samples) added to Eleobert's DBSCAN
- pybind11 bindings and YAML-configured parameters in dSTORMQuant

### Effect on results

- Designed as a fast implementation of the published FINDER method.
- Differences in programming languages may lead to numerical or labeling differences from the original Python code. Equivalence must be verified.

### Validation

- CI builds the `finder_cpp` wheel
- C++/Python comparison and runtimes use 15 FGFR1 datasets from Nieves, D. J. *et al.* *Nat. Methods* 20, 259-267 (2023) and [nano-org dataset 233](https://nano-org.bham.ac.uk/upload/dataset/233/). These are third-party data by their authors.
- The IoU calculation in `finder_cpp/scripts/compare_clusters.py` is ported from `IoU_calc()` in [DJ-Nieves/ARI-and-IoU-cluster-analysis-evaluation](https://github.com/DJ-Nieves/ARI-and-IoU-cluster-analysis-evaluation) (GPL-3.0).

---

## DBSCAN / HDBSCAN (scikit-learn)

**Algorithms:** DBSCAN (Ester, M., Kriegel, H.-P., Sander, J. & Xu, X., KDD 1996); HDBSCAN (Campello *et al.*, 2015)  
**Source:** [scikit-learn](https://scikit-learn.org/) — `sklearn.cluster.DBSCAN`, `sklearn.cluster.HDBSCAN`  
**Path in this repo:** `src/dSTORMQuant/analysis/clustering/cluster_analysis.py`

**License:** BSD 3-Clause License (scikit-learn) — full text in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §11.

### What we changed

- Per-channel orchestration, config-driven parameters, cluster statistics and export

### Effect on results

- **No reimplementation**

---

## Cell detection

**Methods:** grid-based density thresholding (as in FOCAL, Mazouchi & Milstein, *Bioinformatics* 32, 747-754, 2016); Voronoi tessellation (Voronoi, 1908; SR-Tesseler, Levet *et al.*, *Nat. Methods* 12, 1065-1071, 2015) with an Otsu threshold (Otsu, 1979)  
**Libraries:** `scipy.spatial.Voronoi` (Qhull); `skimage.filters.threshold_otsu` from [scikit-image](https://scikit-image.org/) (license in [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt) §23)  
**Path in this repo:** `src/dSTORMQuant/processing/cell_detection/cell_detection.py`

A failed Voronoi computation, or one that yields no usable threshold, stops the file instead of passing all localizations on.

---

## Localization precision (Mortensen)

**Equations:** Mortensen, K. I. *et al.* *Nat. Methods* 7, 377-381 (2010)  
**Numerical reference:** GDSC SMLM `Gaussian2DPeakResultHelper` (Etheridge, T. J., Carr, A. M. & Herbert, A. D. *Wellcome Open Res.* 7, 241 (2022); [aherbert/gdsc-smlm](https://github.com/aherbert/gdsc-smlm), GPL-3.0). No GDSC SMLM code is included.  
**Path in this repo:** `src/dSTORMQuant/processing/lp_calculation/lp_calc.py`

---

## Other third-party dependencies

Runtime and build dependencies (e.g. locan, napari, matplotlib, pandas, scipy, scikit-image, h5py, pybind11, nanoflann) retain their own licenses. Full notices: [THRID-PARTY LICENSE.txt](./THRID-PARTY%20LICENSE.txt).

---

## Original content

The following are original or primarily original work of the dSTORMQuant authors (subject to the project license), including but not limited to:

- Pipeline orchestration (`src/dSTORMQuant/core/pipeline.py`, `main.py`)
- Configuration models and YAML schema (`src/dSTORMQuant/core/config/`)
- Filtering, temporal grouping, cell detection orchestration, nearest-neighbor analysis, run summary, and most visualization helpers
- Dual-channel metadata handling and batch export
- Documentation structure (`README.md`, `CONTRIBUTION.md`, `docs/` where present)
- Integration glue around the adapted modules above

Third-party attributions remain in effect for all reused or adapted components regardless of the project license.

---

## Our license

Unless otherwise noted, original content in this repository is licensed under the **GNU General Public License v3.0** — see `[LICENSE](LICENSE)`.

Third-party attributions and license obligations remain in effect regardless of that choice.

---

