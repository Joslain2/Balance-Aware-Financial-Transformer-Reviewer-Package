# BAFT: Reproducing the Paper's Results

This repository reproduces every table and figure in the paper
**"Balance-Aware Financial Transformers for Coherent Next-Service Prediction."**

All results are recomputed from saved experiment outputs: the test-set predictions of
7 models × 5 training seeds, per-sequence latent measurements, the experiment settings,
and the recorded training and timing logs. **No model is retrained, and no number is copied from the paper.**

---

## Quick start

### Just read the results (nothing to install)
Open **`BAFT_Computed_Results.ipynb`** on GitHub. All tables and figures are already
saved in the notebook. The `results/` folder also contains every table (CSV, HTML,
LaTeX, PDF, PNG) and figure (PDF, PNG, SVG).

### Run everything again (about 10 seconds)
1. Download the repository (**Code → Download ZIP**) and extract it. Keep all files and folders together.
2. Install Python 3.12, then the packages:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Open `BAFT_Computed_Results.ipynb` and select **Run All**.
   Or, from a terminal in this folder: `python execute_notebook.py`

---

## Where each result appears in the paper

The notebook's section names come from an earlier, longer draft of the paper.

| Notebook | Paper |
|---|---|
| Table 1 (data partitions) | Section V-A |
| Table 2 (settings) | Section V-B, Eq. (12) |
| Tables 3 and 4 (prediction, financial and latent results) | **Table I** |
| Table 5 (paired effects and p-values) | **Table II** |
| Figure 1 (ablation) | **Fig. 1** |
| Table 6 (violation frequency and size) | Section VI-E |
| Figure 2 (accounting-mismatch distributions) | **Fig. 2** |
| Figure 3 (latent-bound violations) | **Fig. 3** |
| Tables 7 and 8 (other candidates; direction of mismatches) | Section VI-E |
| Signed-mismatch plot | **Fig. 4** |
| Figure 4 (training cost and scaling) | **Fig. 5** |
| Model size and inference time | Section VI-F |

---

## What is in this repository

```
BAFT_Computed_Results.ipynb   The notebook: computes and displays all results
execute_notebook.py           Runs the whole notebook from a terminal
requirements.txt              Exact package versions used

compute_results.py            Metrics: accuracy, Macro-F1, ECE, affordability, balance errors
statistics_functions.py       User-clustered bootstrap, Holm correction, non-inferiority test
paper_helpers.py              Builds the tables
paper_plots.py, plot_helpers.py   Draws the figures

data/
  experiment_settings.json    Model and training settings (all hyperparameters)
  included_source_hashes.json SHA-256 checksums; the notebook verifies every input file
  inputs/predictions/         35 test-set prediction files (7 models × 5 seeds)
  inputs/model_runs/          Training records for each run
  inputs/latent/              Per-sequence latent-state measurements
  inputs/timing/, scaling/    Recorded epoch times and step-time benchmarks
  inputs/cohort_*             Data split (training / validation / test)
  training/results/           Recorded inference benchmarks

results/                      Everything the notebook produces (tables and figures)
verification.json             Checks from the recorded full run (0 errors)
```

---

## Notes

- **Statistics.** Confidence intervals use 5,000 bootstrap resamples of complete users.
  p-values are Holm-adjusted across six endpoints: accuracy, FVA, residual MAE,
  balance MAE, latent acceleration, and latent bound excess.
- **Small p-value correction.** The bootstrap test counts numerical ties consistently.
  This changed two rounded p-values relative to an earlier draft: accuracy 0.639 → 0.641
  and FVA 0.507 → 0.508. No conclusion changes. The paper reports the corrected values
  computed here.
- **Data.** The raw transaction records are proprietary and are **not** included.
  The repository contains only model outputs and derived measurements. Users appear
  as anonymous integer codes.
- **Timing.** Training and inference times summarize the original recorded runs on an
  eight-thread CPU. They are not re-measured on your computer.
