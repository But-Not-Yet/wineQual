"""Run the legacy split-fraction and coverage simulations, then render their figure."""
import os
import subprocess
import sys
from time import perf_counter

from arguments import DIRECTORY, parser


if __name__ == "__main__":
    args = parser(__doc__, csv=True).parse_args()
    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
    )
    path_args = ["--output-dir", str(args.output_dir.resolve())]
    data_args = ["--csv", str(args.csv.resolve(strict=True))]
    stages = (
        ("validate_split_theory.py", data_args),
        ("cv_coverage_v3.py", data_args),
        ("plot_validation.py", []),
    )
    for script, extra in stages:
        start = perf_counter()
        subprocess.run([sys.executable, str(DIRECTORY / script), *path_args, *extra], env=env, check=True)
        print(f"{script}: {perf_counter() - start:.1f} seconds", flush=True)
