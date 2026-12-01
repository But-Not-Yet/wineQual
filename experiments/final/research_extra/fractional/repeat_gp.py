"""Repeat the frozen development kernel grid on existing outer folds."""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parents[1]
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
OUT = ROOT / "research_extra" / "fractional"
sys.path.insert(0, str(ARCHIVE / "code"))
from research_gp import ALPHAS, KERNELS, Geometry, kernel_predictions
from develop import wine_data, save_json, workers


def repeat_fold(seed, fold):
    x, y, ids = wine_data()
    train, val = list(KFold(5, shuffle=True, random_state=seed).split(x))[fold - 1]
    x_train, y_train = x.iloc[train].to_numpy(), y.iloc[train].to_numpy()
    outer = Geometry(x_train, x.iloc[val].to_numpy())
    scores = np.zeros((len(KERNELS), len(ALPHAS)))
    for subtrain, subval in KFold(5, shuffle=True, random_state=42).split(x_train):
        geometry = Geometry(x_train[subtrain], x_train[subval])
        for i, kernel in enumerate(KERNELS):
            pred = kernel_predictions(geometry, y_train[subtrain], kernel, ALPHAS)
            scores[i] += np.abs(pred - y_train[subval, None]).mean(axis=0) / 5
    grid = pd.DataFrame(
        [(family, h, scale, alpha, scores[i, j])
         for i, (family, h, scale) in enumerate(KERNELS) for j, alpha in enumerate(ALPHAS)],
        columns=["kind", "h", "scale", "alpha", "inner_mae"],
    )
    groups = {f"{family}_tuned": g for family, g in grid.groupby("kind")}
    groups.update({f"{family}_{h:g}": g for (family, h), g in grid.groupby(["kind", "h"])})
    predictions = pd.DataFrame(dict(seed=seed, fold=fold, wine_id=ids.iloc[val].to_numpy()))
    choices = {}
    cache = {}
    for name, group in groups.items():
        best = group.loc[group.inner_mae.idxmin()]
        key = (best.kind, float(best.h), float(best.scale))
        if key not in cache:
            cache[key] = kernel_predictions(outer, y_train, key, ALPHAS)
        predictions[name] = cache[key][:, np.flatnonzero(ALPHAS == best.alpha)[0]]
        choices[name] = {col: float(best[col]) for col in ("h", "scale", "alpha", "inner_mae")}
    primal = Ridge(alpha=10).fit(outer.x, y_train).predict(outer.v)
    dual = cache[("field", 1., 1.)][:, -1]
    choices["ridge_endpoint_max_abs"] = float(np.max(np.abs(primal - dual)))
    assert choices["ridge_endpoint_max_abs"] < 1e-9
    path = OUT / "folds" / f"{seed}_{fold}"
    predictions.to_csv(path.with_suffix(".tmp"), index=False)
    grid.assign(seed=seed, fold=fold).to_csv(path.with_suffix(".grid.csv"), index=False)
    save_json(path.with_suffix(".json"), choices)
    path.with_suffix(".tmp").replace(path.with_suffix(".csv"))
    return seed, fold


if __name__ == "__main__":
    if ROOT == ARCHIVE:
        raise SystemExit("Set WINE_RUN to a reproduction directory.")
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers()) as pool:
        jobs = [pool.submit(repeat_fold, s, f) for s in range(43, 47) for f in range(1, 6)
                if not (OUT / "folds" / f"{s}_{f}.csv").is_file()]
        for job in as_completed(jobs):
            print(*job.result(), flush=True)
