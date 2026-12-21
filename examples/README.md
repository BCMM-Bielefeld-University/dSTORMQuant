# Example data

Bundled localization CSVs and one metadata workbook for pipeline demos and header checks.

| File | Description |
| ---- | ----------- |
| `AHA_24022_U2OS-WT_AST0126_AST0063-2_posXY1_channels_t0_posZ0.csv` | Dual-channel U2OS WT data (NimOS). Acquired by Anne Sophie Hammann, Biochemistry and Molecular Medicine, Medical School OWL, Bielefeld University. |
| `COS7_Tubulin_AF647_nstorm.csv` | Single-channel COS7 tubulin ([dataset 233](https://nano-org.bham.ac.uk/upload/dataset/233/)). ThunderSTORM; Dr. Sandeep Shirgrill, University of Birmingham. |
| `Slp76_259722AM_Slp76_PLL_5min_Cell-2_detections_dc.csv` | Single-channel Jurkat E6.1 Slp76 ([dataset 276](https://nano-org.bham.ac.uk/upload/dataset/276/)). ThunderSTORM; Dr. Sandeep Shirgrill, University of Birmingham. |
| `SMLM Data_Input.xlsx` | Metadata for all three experiments (`file_name`, channel indices, frame ranges). |

See the main [README](../README.md#3-demo) for copy-and-run instructions.

**Header note:** Geometry/index headers (`x (nm)`, `y (nm)`, `channelIndex`, `frameIndex`) are required. Quality headers should use NimOS-style names (`sigmaX (nm)`, `sigmaY (nm)`, `intensity (photons)`, `localization precision (nm)`, `p-value`). If a quality column needed by an enabled filter is missing or still under another tool’s name, that file is **stopped** and marked failed in `data/output/run_summary.txt`, which names the missing column and the `filtering.<step>.use` key to change. The ThunderSTORM demos (COS7/Slp76) lack these columns, so with the shipped `config.yaml` they stop and only AHA completes. To run them, rename their columns, or set `use: false` for `sigma`, `intensity` and `p_value` (Slp76) plus `localization_precision` (COS7).

**3D / z:** The current release supports 2D data only. A `z (nm)` column that is entirely zero is dropped with a warning. Non-zero axial values abort the run. The AHA demo CSV uses an all-zero `z (nm)` column and is fine for a 2D demo.
