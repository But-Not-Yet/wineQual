"""Geometric ordinal class switching, Gutiérrez et al., IWANN 2017, Eqs. 2–3.
Run from final_run. Reproduce the cleaned split, separately from the course fit.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from develop import ARCHIVE, REPO, ROOT, DEV, FROZEN, digest, raw_frame, wine_data, save_json, workers

OUT = ROOT / "research"
N_TREES = 1001
P_STAR = .6
CLASSES = np.arange(3, 9)
RAW = REPO / "data/winequality-red.csv"


def transitions():
    distances = np.abs(CLASSES[:, None] - CLASSES)
    weights = (1-P_STAR) / np.exp2(distances)
    np.fill_diagonal(weights, P_STAR)
    return weights / weights.sum(axis=1, keepdims=True)


def predict(x, y, xv, seed):
    scaler = StandardScaler().fit(x)
    x, xv = scaler.transform(x), scaler.transform(xv)
    rng = np.random.default_rng(seed)
    cdf = transitions().cumsum(1)[np.asarray(y, dtype=int)-CLASSES[0]]
    cdf[:, -1] = 1.
    scores = np.zeros((len(xv), len(CLASSES)))
    for _ in range(N_TREES):
        switched = (cdf < rng.random((len(y), 1))).sum(1)
        tree = DecisionTreeClassifier(random_state=int(rng.integers(2**31-1)))
        tree.fit(x, switched)
        scores[:, tree.classes_] += tree.predict_proba(xv)
    scores /= N_TREES
    assert np.allclose(scores.sum(1), 1)
    frame = pd.DataFrame(scores, columns=[f"p{k}" for k in CLASSES])
    frame["gocs"] = CLASSES[scores.argmax(1)]
    return frame


def fold_predictions(pair):
    seed, fold = pair
    x, y, ids = wine_data()
    tr, va = list(KFold(5, shuffle=True, random_state=seed).split(x))[fold-1]
    frame = predict(x.iloc[tr], y.iloc[tr], x.iloc[va], np.random.SeedSequence([42, seed, fold]))
    return frame.assign(wine_id=ids.iloc[va].to_numpy(), seed=seed, fold=fold)


def metrics(y, pred):
    d = np.abs(np.asarray(y)-np.asarray(pred))
    return {"integer_mae": d.mean(), "accuracy": (d==0).mean(),
            "amae": np.mean([d[np.asarray(y)==k].mean() for k in np.unique(y)])}


def clean_run(raw):
    # Lock local implementation and original scoring receipt before fitting GOCS.
    lockfile = OUT/"gocs_lock.json"
    if lockfile.exists():
        raise FileExistsError("GOCS experiment is already locked; use a separate output directory to repeat.")
    files = [DEV/"wines.csv", FROZEN/"holdout_ids.csv", ROOT/"course/score_receipt.json", Path(__file__)]
    save_json(lockfile, {"utc": datetime.now(timezone.utc).isoformat(), "p_star": P_STAR,
                        "trees": N_TREES, "classes": CLASSES.tolist(), "seed":42,
                        "rule":"soft mode, lowest grade on ties", "preprocessing":"training-only standardization",
                        "selection":"fixed published specification; added after primary test",
                        "files":{p.name:digest(p) for p in files}})
    with ProcessPoolExecutor(workers()) as ex:
        data = pd.concat(ex.map(fold_predictions, [(s,f) for s in range(42,47) for f in range(1,6)]))
    data.to_csv(OUT/"gocs_oof.csv", index=False)
    development = pd.read_csv(DEV / "oof_predictions.csv")
    keys = ["seed", "fold", "wine_id"]
    observed = data.merge(development[keys + ["quality"]], on=keys, validate="one_to_one")
    assert len(observed) == len(data) == len(development)
    absolute_error = (observed.gocs - observed.quality).abs()
    observed.assign(integer_mae=absolute_error, accuracy=absolute_error.eq(0)).groupby(
        ["seed", "fold"]
    )[["integer_mae", "accuracy"]].mean().to_csv(OUT/"gocs_fold_metrics.csv")
    x, y, ids = wine_data()
    test_ids = pd.read_csv(FROZEN/"holdout_ids.csv").wine_id
    assert not set(ids).intersection(test_ids)
    features = raw_frame(raw).drop(columns="quality").iloc[test_ids]
    pred = predict(x, y, features, 42).assign(wine_id=test_ids.to_numpy())
    blind = OUT/"gocs_test_blind.csv"
    pred.to_csv(blind, index=False)
    save_json(OUT/"gocs_prediction_receipt.json",
              {"utc": datetime.now(timezone.utc).isoformat(), "blind_sha256":digest(blind),
               "design_sha256":digest(lockfile)})
    original = pd.read_csv(ROOT/"course/test_scored.csv", float_precision="round_trip")
    assert original.wine_id.tolist()==pred.wine_id.tolist() and original.wine_id.is_unique
    scored = pred.merge(original[["wine_id","quality","mlp_expanded"]], on="wine_id", validate="1:1")
    scored["mlp_rounded"] = np.rint(scored.mlp_expanded).astype(int)
    scored.to_csv(OUT/"gocs_test_scored.csv", index=False)
    stats = {m:metrics(scored.quality,scored[m]) for m in ["gocs","mlp_rounded"]}
    d = (scored.gocs-scored.quality).abs() - (scored.mlp_rounded-scored.quality).abs()
    rng = np.random.default_rng(54201)
    samples = rng.choice(d.to_numpy(),size=(10000,len(d))).mean(1)
    stats["posthoc_gocs_minus_rounded_mlp"] = {"delta":d.mean(),"ci":np.quantile(samples,[.025,.975]).tolist()}
    save_json(OUT/"gocs_test_results.json", stats)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RAW)
    args = parser.parse_args()
    if ROOT == ARCHIVE:
        parser.error("Set WINE_RUN to a reproduction directory.")
    OUT.mkdir(parents=True,exist_ok=True)
    clean_run(args.csv)
