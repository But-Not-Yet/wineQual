# Final evaluation code and evidence

[Run all experiments in one notebook](../../all_experiments.ipynb). The commands below run individual stages. The archived results and a clean full rerun agreed to four decimal places for all 18 development models and all reported holdout scores.

`course/results.csv` and `course/contrasts.csv` are the final course table and within-wine bootstrap and permutation results. The primary metric was continuous MAE; the two continuous MLP-versus-linear permutation tests use Holm adjustment. The prespecified secondary integer score rounds to nearest, with ties to even. `frozen/holdout_ids.csv` stores the original 272 test IDs. The paired analyses operate on identical IDs and labels.

| Evidence | Files |
|---|---|
| Main course comparison | [Saved test predictions](course/test_predictions_blind.csv), [scored rows](course/test_scored.csv), [final settings](frozen/training.json), [error and accuracy diagnostics](course/tie_diagnostics.csv) |
| GOCS exploratory holdout | [Predictions](research/gocs_test_blind.csv), [scored rows](research/gocs_test_scored.csv), [metrics and interval](research/gocs_test_results.json) |
| TabPFN-2 exploratory holdout | [Predictions](research_extra/tabpfn_holdout/blind_predictions.csv), [scored rows](research_extra/tabpfn_holdout/tabpfn_independent_wine_scores.csv), [metrics](research_extra/tabpfn_holdout/tabpfn_independent_metrics.csv), [intervals](research_extra/tabpfn_holdout/tabpfn_independent_contrasts.csv), [checkpoint provenance](research_extra/tabpfn_holdout/pretraining_provenance.md) |
| Development comparison | [25-fold summary](research_extra/comparison_25fold.csv), [course predictions](development/oof_predictions.csv), [ordinal models and CatBoost](research_extra/ordinal), [fractional kernels and variogram](research_extra/fractional), [TabICLv2 and TabPFN fold probabilities](research_extra/foundation) |

The held-out GOCS and TabPFN-2 evaluations were added after the primary course comparison. TabPFN's posterior mean is scored continuously, its lower posterior median on the integer scale. GOCS follows the original published soft voting rule. The development table averages folds equally and identifies the seed-42-only GaussianNB separately. Published benchmark results use different split and preprocessing protocols.

## Verify the archived results

Run from the repository root in Python 3.13. The pinned CPU versions reproduce the numerical environment of the final analysis.

```bash
python -m pip install -r experiments/final/requirements.txt
OPENBLAS_NUM_THREADS=1 python experiments/final/verify.py
```

This checks the 272 test IDs and their scores against the source CSV, verifies archived hashes and joins, recomputes tables and paired intervals from predictions, and checks all 18 model rows in the development summary against the exact seed/fold/wine IDs. Archived historical receipts document each actual run. The historic primary lock is kept as evidence of the original freeze and verified against its receipt. The code below creates fresh locks when replaying the pipeline.

## Reproduce the core experiment in a fresh directory

Shell commands from the repository root. The scorer uses the native process lock on Windows or POSIX. The first command creates the development split, fits all 25 outer folds and fits the final three models on the full development set. A replay on already published labels generates its own receipts and leaves the original receipts and predictions intact.

```bash
export WINE_RUN="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/final/code/develop.py data/winequality-red.csv
python experiments/final/code/evaluate.py freeze
python experiments/final/code/evaluate.py score --csv data/winequality-red.csv
python experiments/final/code/evaluate.py summarize
python experiments/final/code/research_gocs.py
```

## Reproduce development-only exploration

Continue in the same fresh WINE_RUN after core training and scoring. The scripts write new intermediate results and predictions there.

```bash
python -m pip install -r experiments/final/requirements-exploration.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WINE_WORKERS=2
python experiments/final/code/research_nb.py
python experiments/final/research_extra/ordinal/run.py ordinal
python experiments/final/research_extra/ordinal/run.py catboost
python experiments/final/research_extra/ordinal/summarize.py
python experiments/final/code/research_gp.py
python experiments/final/research_extra/fractional/repeat_gp.py
python experiments/final/research_extra/fractional/summarize_gp.py
python experiments/final/research_extra/fractional/verify_gp.py
python experiments/final/research_extra/fractional/variogram.py
python experiments/final/research_extra/verify_development.py --cpu-only --write
```

## Optional CUDA reproduction

Use the recorded configurations TabPFN 10.3.0 with the public **TabPFN-2 classifier** checkpoint and TabICL 2.2.0 with **TabICLv2**. The archived GPU environment used Python 3.13, PyTorch 2.10.0+cu128, scikit-learn 1.6.1, NumPy 2.2.4 and pandas 2.2.3. Install the GPU packages in a separate environment. The notebook checks and downloads missing weights using the pinned revisions and SHA-256 hashes in `research_extra/foundation/checkpoint_specs.py`. A local GPU Python can execute the full foundation stage with the fresh core and GOCS outputs in WINE_RUN.

```bash
python experiments/final/research_extra/foundation/checkpoint_specs.py "$CHECKPOINT_DIR"
python experiments/final/research_extra/foundation/replay.py --run-dir "$WINE_RUN" \
  --gpu-python "$WINE_GPU_PYTHON" --checkpoint-dir "$CHECKPOINT_DIR"
python experiments/final/research_extra/verify_development.py --write
```

To render the paired course figure and the numerical table inputs, run
`python experiments/final/code/plot_course.py "$WINE_RUN/figure"` in the CPU exploration environment.

The TabPFN-2 checkpoint is credited to [Prior Labs](https://huggingface.co/Prior-Labs/TabPFN-v2-clf). The release contains no model weights.
