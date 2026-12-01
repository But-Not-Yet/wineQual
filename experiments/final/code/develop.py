"""Reproduce the notebook's development-only nested CV and fit candidate final models."""
import argparse
import io
import hashlib
import json
import os
import platform
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVE = Path(__file__).resolve().parents[1]
REPO = ARCHIVE.parents[1]
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
DEV = ROOT / "development"
FROZEN = ROOT / "frozen"
CSV_HASH = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
NAMES = ("ridge", "lasso", "mlp_original", "mlp_expanded")
SEEDS = range(42, 47)
PRIMARY = ("ridge", "lasso", "mlp_expanded")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def workers():
    return int(os.environ.get("WINE_WORKERS", "2"))


def raw_frame(csv):
    # Windows Git may check out the canonical LF file with CRLF line endings.
    canonical = Path(csv).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(canonical).hexdigest() == CSV_HASH, "Unexpected source CSV."
    raw = pd.read_csv(io.BytesIO(canonical), sep=None, engine="python")
    wines = raw.drop_duplicates().reset_index(drop=True)
    assert raw.shape == (1599, 12) and len(wines) == 1359 and not raw.isna().any().any()
    return wines


def prepare(csv):
    wines = raw_frame(csv)
    dev, test = train_test_split(np.arange(len(wines)), test_size=0.20, random_state=42)
    assert len(dev) == 1087 and len(test) == 272 and not set(dev).intersection(test)
    data = wines.iloc[dev].copy()
    data.insert(0, "wine_id", dev)
    data.to_csv(DEV / "wines.csv", index=False, lineterminator="\n")
    pd.DataFrame({"wine_id": test}).to_csv(FROZEN / "holdout_ids.csv", index=False, lineterminator="\n")
    notebook = REPO / "all_experiments.ipynb"
    save_json(DEV / "design.json", {
        "raw_sha256": CSV_HASH, "development_sha256": digest(DEV / "wines.csv"),
        "holdout_id_sha256": digest(FROZEN / "holdout_ids.csv"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "notebook_sha256": digest(notebook) if notebook.is_file() else None,
        "primary": "continuous MAE", "secondary": "nearest integer MAE, ties to even, no clipping",
        "contrasts": ["mlp_expanded-ridge", "mlp_expanded-lasso"],
        "bootstrap": [10000, 54201], "sign_flips": [100000, 54202], "holm_alpha": 0.05,
        "outer_seeds": list(SEEDS), "inner_seed": 42, "folds": 5,
    })


def wine_data():
    df = pd.read_csv(DEV / "wines.csv", float_precision="round_trip")
    return df.drop(columns=["wine_id", "quality"]), df.quality, df.wine_id


def search(model):
    if model == "ridge":
        estimator, grid = Ridge(), {"model__alpha": np.logspace(-3, 5, 9)}
    elif model == "lasso":
        estimator, grid = Lasso(max_iter=20_000), {"model__alpha": np.logspace(-5, -1, 9)}
    else:
        estimator = MLPRegressor(random_state=42, learning_rate_init=0.01,
                                 max_iter=500, tol=1e-3, n_iter_no_change=15)
        widths, penalties = ((8, 16, 32), (0.01, 0.1, 1.0)) if model == "mlp_original" else ((32, 64, 128), (1.0, 2.0, 5.0))
        grid = {"model__hidden_layer_sizes": [(k,) for k in widths], "model__alpha": penalties}
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    return GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error",
                        cv=KFold(5, shuffle=True, random_state=42), n_jobs=1, error_score="raise")


def fit(model, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = search(model).fit(X, y)
    config = {k.removeprefix("model__"): v for k, v in result.best_params_.items()}
    report = {"settings": config, "inner_mae": -result.best_score_,
              "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}
    return result.best_estimator_, report


def one_fold(seed, fold):
    X, y, ids = wine_data()
    tr, va = list(KFold(5, shuffle=True, random_state=seed).split(X))[fold-1]
    train = y.iloc[tr]
    rows = pd.DataFrame({"seed": seed, "fold": fold, "wine_id": ids.iloc[va].to_numpy(),
                         "quality": y.iloc[va].to_numpy(), "mean": train.mean(),
                         "median": float(np.sort(train)[(len(train)-1)//2])})
    reports = {}
    for model in NAMES:
        estimator, reports[model] = fit(model, X.iloc[tr], train)
        rows[model] = estimator.predict(X.iloc[va])
    assert np.isfinite(rows.to_numpy()).all()
    prefix = DEV / f"fold_{seed}_{fold}"
    save_json(prefix.with_suffix(".json"), reports)
    path = prefix.with_suffix(".csv")
    rows.to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)
    return f"seed={seed} fold={fold} n={len(va)}"


def final_fit():
    X, y, _ = wine_data()
    reports = {}
    for model in PRIMARY:
        estimator, reports[model] = fit(model, X, y)
        joblib.dump(estimator, FROZEN / f"{model}.joblib")
    reports["mean"] = float(y.mean())
    reports["median"] = int(np.sort(y)[(len(y)-1)//2])
    save_json(FROZEN / "training.json", reports)


def run():
    with ProcessPoolExecutor(max_workers=workers()) as pool:
        for seeds in [(42,), (43, 44, 45, 46)]:
            jobs = [pool.submit(one_fold, seed, fold) for seed in seeds for fold in range(1, 6)
                    if not (DEV / f"fold_{seed}_{fold}.csv").exists()]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    final_fit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    if ROOT == ARCHIVE:
        parser.error("Set WINE_RUN to a fresh output directory.")
    DEV.mkdir(parents=True, exist_ok=True)
    FROZEN.mkdir(parents=True, exist_ok=True)
    if not (DEV / "design.json").exists():
        prepare(args.csv)
    assert digest(DEV / "wines.csv") == json.loads((DEV / "design.json").read_text())["development_sha256"]
    if (FROZEN / "lock.json").exists():
        parser.error("This run is frozen. Choose a new WINE_RUN directory to refit.")
    run()
