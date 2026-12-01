# wineQual

Predicting red wine quality from physicochemical measurements: regularized regression (ridge, lasso) and a small MLP compared under nested cross-validation.

## Run all experiments

Open [all_experiments.ipynb](all_experiments.ipynb) in Jupyter and select **Run All**. The default `full` mode runs the original polynomial experiments, all 18 development model rows, the paired course tests, GOCS, both CUDA models and the split/coverage simulations. Use `MODE = "cpu"` in the first code cell for the 16 CPU development rows. Predictions and logs are written to a new `runs/` directory per execution. The original notebook is a source for the polynomial experiments.

Use a Python 3.13 CPU interpreter. Full mode requires working NVIDIA CUDA PyTorch with TabICL 2.2.0 and TabPFN 10.3.0. The setup cell checks both packages, installs missing CPU dependencies in a private environment, and downloads missing revision-pinned checkpoints. The config cell accepts `WINE_CPU_PYTHON`, `WINE_GPU_PYTHON`, `WINE_CHECKPOINT_DIR` and optional package directories `WINE_TABICL_PACKAGE_PATH` and `WINE_TABPFN_PACKAGE_PATH`. Set them as environment variables or in the optional per-user JSON file `~/.config/wineQual/runtime.json`.

## Final evaluation and reproduction

The frozen course comparison used the same 272 held-out wines for ridge, lasso and the expanded MLP. Continuous MAE was **0.5038**, **0.5020** and **0.4916**, respectively. Both paired 95% intervals for the MLP-minus-linear differences included zero. Subsequent exploratory holdout evaluations report GOCS and TabPFN-2 separately.

To verify the released predictions, score tables and paired intervals from the repository root:

```bash
python -m pip install -r experiments/final/requirements.txt
OPENBLAS_NUM_THREADS=1 python experiments/final/verify.py
```

[Reproduction commands and result files](experiments/final/README.md) cover the independent source release, exploratory models and optional GPU weights. The notebook and split-size simulations below record earlier development work.

## Contents

- `baseline.ipynb` — full pipeline: data loading, deduplication, train/test split, nested cross-validation for the training-mean reference, ridge, lasso, and a small MLP, plus the predicted-vs-actual figure. Sections 7–9 add exploratory extensions (second-degree polynomial expansion, extended MLP grid, fold-level paired comparison). Executed outputs are included; runs end to end.
- `data/winequality-red.csv` — UCI Wine Quality (red) dataset: 1,599 rows, 11 physicochemical inputs, one integer quality score.
- `data/winequality.names` — dataset documentation.
- `figures/baseline.png` — out-of-fold predicted vs actual quality for the best two models (primary CV seed).
- `figures/split_theory_validation.png` — evaluation-set size curve and interval coverage (see below).
- `validation/` — scripts and result files for the split-size and interval-coverage analysis.

## Results (development set, repeated 5-fold CV over 5 seeds)

Mean absolute error (MAE), mean across all 25 folds (SD across folds):

| Model | MAE (25-fold mean) | SD |
|---|---|---|
| Training mean | 0.6913 | 0.0291 |
| Ridge | 0.5171 | 0.0221 |
| Lasso | 0.5169 | 0.0219 |
| MLP | 0.5208 | 0.0190 |

The three tuned models were close on these folds. See the completed holdout evaluation above.

## Notebook extensions (same development folds)

| Extension | MAE (25-fold mean) | SD | Paired improvement vs baseline |
|---|---|---|---|
| Poly-Ridge | 0.5138 | 0.0213 | +0.0033 (SE 0.0014) |
| Poly-Lasso | 0.5125 | 0.0201 | +0.0044 (SE 0.0017) |
| MLP, extended grid | 0.5121 | 0.0215 | +0.0087 (SE 0.0033) |

Paired improvements are fold-level mean differences on the same 25 outer folds (baseline minus extension). They are small relative to the fold spread; the final paired intervals are reported in [contrasts.csv](experiments/final/course/contrasts.csv).

## Evaluation-set size and interval coverage

The proposal reserved 20% (272 wines) for the primary comparison. Split-size checks used repeated splits of the observed grades. Their reference risk was estimated on synthetic feature/grade pairs from an empirical feature distribution and an OLS-calibrated linear Gaussian generator (sigma = 0.657). Coverage was studied on independent simulated datasets.

**Holdout size.** Scanning the test fraction gamma from 0.10 to 0.75 with 400 random splits at each value, the mean squared error of the holdout estimate is minimized near gamma = 0.65. If D(gamma) is the mean squared error at a grid point, D(0.20)/D(0.65) = 3.16. The square-root rule gives 1/(1+sqrt(p)) = 0.2317, between two tested grid points. For p = 11 and N = 1,359, the first-order approximation under linear Gaussian squared loss is 1/(1+(p^2/N)^(1/3)) = 0.6913 (Appendix A).

**Interval coverage.** Over 600 independent semi-synthetic datasets, naive fold standard errors cover the target risk 0.885 of the time at nominal 95%. For fold SD s and K folds, the naive SE is s/sqrt(K). The Nadeau–Bengio correction multiplies that SE by sqrt(1 + K*n_te/n_tr), restoring coverage to 0.957, against a true-standard-error benchmark of 0.955. A variance decomposition confirms Var(Rhat) = 2.92e-4 = V_inf (6.92e-6) + within-fold term (2.83e-4): the dataset-sampling floor contributes only 2.4% here, so additional CV repetitions would remove little.

**Pairing.** On the development out-of-fold predictions, the standard error of a single model's MAE at n = 272 is about 0.026 points, while the differences of interest are 0.002–0.004. Resampling the same wines for both models retains their positive error covariance. The variance of their difference subtracts twice that covariance, so the standard error of the MAE difference falls from 0.036 under independent resampling to 0.00087 for the ridge-lasso pair (a factor of 41) and to 0.0135 for the ridge-MLP pair (a factor of 2.7).

The appendix stage of the Run All notebook regenerates both numerical studies and their figure. To run that stage alone:

```bash
python validation/replay.py --output-dir runs/appendix-only
```

## Running

```bash
python3 -m venv .venv
.venv/bin/pip install pandas scikit-learn matplotlib nbconvert ipykernel
.venv/bin/python -m nbconvert --to notebook --execute baseline.ipynb --output baseline.ipynb
```

## Data

[UCI Machine Learning Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), licensed CC BY 4.0. Please cite: P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547-553, 2009.
