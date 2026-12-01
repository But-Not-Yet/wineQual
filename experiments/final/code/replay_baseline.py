"""Replay the baseline notebook's Python cells without a Jupyter subprocess."""
import argparse
import ast
import json
import os
import sys
from pathlib import Path
from time import perf_counter


REPOSITORY = Path(__file__).resolve().parents[3]


class ConfigureReplay(ast.NodeTransformer):
    """Set the input and worker count while preserving the notebook's analysis."""

    def __init__(self, csv, jobs):
        self.csv = str(csv)
        self.jobs = jobs
        self.csv_assignments = 0

    def visit_Assign(self, node):
        if any(isinstance(target, ast.Name) and target.id == "CSV_PATH" for target in node.targets):
            self.csv_assignments += 1
            node.value = ast.copy_location(ast.Constant(self.csv), node.value)
        return self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "GridSearchCV":
            for keyword in node.keywords:
                if keyword.arg == "n_jobs":
                    keyword.value = ast.copy_location(ast.Constant(self.jobs), keyword.value)
        return self.generic_visit(node)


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
    source = REPOSITORY / "baseline.ipynb"
    notebook = json.loads(source.read_text(encoding="utf-8"))
    config = ConfigureReplay(csv, args.jobs)
    cells = []
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] == "code":
            name = f"{source}: cell {number}"
            tree = config.visit(ast.parse("".join(cell["source"]), filename=name))
            cells.append((number, compile(tree, name, "exec")))
    if config.csv_assignments != 1:
        raise ValueError("Expected exactly one CSV_PATH assignment in baseline.ipynb")

    namespace = {"__name__": "__main__"}
    os.chdir(output)
    start = perf_counter()
    for number, code in cells:
        print(f"[baseline] Cell {number}", flush=True)
        exec(code, namespace)

    for table in (
        "mean_cv_results", "linear_cv_results", "mlp_cv_results", "poly_cv_results",
        "mlp_ext_cv_results", "linear_oof_predictions", "mlp_oof_predictions",
    ):
        namespace[table].to_csv(output / f"{table}.csv", index=False)
    summary = {
        "linear_alphas": namespace["linear_best_alphas"],
        "polynomial_alphas": namespace["poly_best_alphas"],
        "mlp_original": namespace["mlp_best_params"],
        "mlp_expanded": namespace["mlp_ext_best"],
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
