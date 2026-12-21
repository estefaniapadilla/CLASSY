# Cross-validation split by supernova

Several template spectra in the training set come from the same supernova at different phases. If spectra of one supernova end up on both sides of a random train/validation split, the validation accuracy is too optimistic. The code here repeats the training with **5-fold cross-validation in which every supernova is entirely in the training or entirely in the validation set**, and uses it to check the hyperparameters. The LCO spectra are never used in these runs.

Result: the setting of the released model (latent dimension 18, λ = 0.01) reaches **0.905 ± 0.039** validation accuracy with 17 slices and **0.910 ± 0.033** with 20 slices. All settings are in `results/cv_summary.csv` (and in the paper's cross-validation table).

## Files

| Path | What |
|---|---|
| `data/training_set_dash_named.csv.gz` | The 4,580 template spectra from notebook `02a`, with the supernova name of each (column `sn_name`). Compressed; pandas reads it directly |
| `data/split_info_fold<k>.csv` | For fold *k*: each spectrum's supernova, class, phase and whether it is in `train` or `val` |
| `results/cv_all_runs.csv` | Validation accuracy of every run (12 settings × 5 folds) |
| `results/cv_summary.csv` | Mean and standard deviation per setting |
| `results/history_cv_l18_lam0.01_s17_fold0.csv` | Loss per epoch of the run with the released model's settings, fold 0 (the paper's loss figure; plotted by `code/05b`) |
| `scripts/r1_recover_sn_names.py` | Adds the supernova names to the output of `02a` by matching each spectrum to its `.lnw` template file (already done: its output is `data/training_set_dash_named.csv.gz`) |
| `scripts/r2_prepare_fold.py <k>` | Builds fold *k*: split by supernova (`StratifiedGroupKFold`, seed 42), oversampling (code of `02b`) on the training side only, resampling to the 3 Å grid (code of `03b`) |
| `scripts/r3_train.py` | One training run on one fold; the epoch is chosen on validation accuracy |
| `scripts/r4_cv_grid.sh` | The full grid: latent 12 / 18 / 24 × λ 0.01 / 0.1 × 17 / 20 slices × 5 folds |
| `scripts/r5_summarize_cv.py` | Collects all runs into `results/` |

## Reproduce

From this folder, with the packages in the repository's `requirements.txt`:

```bash
for k in 0 1 2 3 4; do python scripts/r2_prepare_fold.py $k; done   # writes ~/CLASSY_retrain_cache/fold<k>/
zsh scripts/r4_cv_grid.sh                                           # 60 training runs, 3 in parallel
python scripts/r5_summarize_cv.py
```

`r2` checks that the split it builds is identical to `data/split_info_fold<k>.csv`. Training runs are written to `runs/` (not part of the repository); `r3_train.py` refuses to overwrite an existing run. Use `python scripts/r3_train.py --help` for a single run.
