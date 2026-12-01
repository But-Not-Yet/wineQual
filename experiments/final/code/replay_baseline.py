"""Reproduce the original nested development analyses and baseline figure."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter


REPOSITORY = Path(__file__).resolve().parents[3]


def replay(args):
    csv = args.csv.resolve(strict=True)
    output = args.output_dir.resolve()
    (output / "figures").mkdir(parents=True, exist_ok=True)
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import baseline_analysis as analysis

    start = perf_counter()
    x, y = analysis.load_development(csv)
    outer_folds, inner_cv = analysis.validation_folds(x)
    cv = x, y, outer_folds, inner_cv, args.jobs
    mean = analysis.score_training_mean(y, outer_folds)
    linear, linear_oof, linear_alphas = analysis.score_linear(*cv)
    mlp, mlp_oof, mlp_params = analysis.score_original_mlp(*cv)
    analysis.plot_baselines(linear, mlp, linear_oof, mlp_oof, output)
    polynomial, polynomial_alphas = analysis.score_polynomial(*cv)
    expanded, expanded_params = analysis.score_expanded_mlp(*cv)
    analysis.report_paired_improvements(linear, mlp, polynomial, expanded)

    tables = {
        "mean_cv_results": mean,
        "linear_cv_results": linear,
        "mlp_cv_results": mlp,
        "poly_cv_results": polynomial,
        "mlp_ext_cv_results": expanded,
        "linear_oof_predictions": linear_oof,
        "mlp_oof_predictions": mlp_oof,
    }
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    summary = {
        "linear_alphas": linear_alphas,
        "polynomial_alphas": polynomial_alphas,
        "mlp_original": mlp_params,
        "mlp_expanded": expanded_params,
        "elapsed_seconds": perf_counter() - start,
    }
    (output / "baseline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[baseline] {summary['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path, default=REPOSITORY / "data" / "winequality-red.csv")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    replay(args)
