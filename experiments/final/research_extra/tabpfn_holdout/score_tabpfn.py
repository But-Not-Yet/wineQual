"""Independently score a SHA-256-committed blind TabPFN prediction file."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
GRADES = np.arange(3, 9)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def load_json(path):
    return json.loads(Path(path).read_text())


def exact_ids(frame, ids):
    assert not frame.wine_id.duplicated().any()
    assert set(frame.wine_id) == set(ids) and len(frame) == len(ids)


def checked_metrics(y, predictions):
    d = np.abs(predictions - y)
    return {"n": len(d), "absolute_error_sum": float(d.sum()),
            "mae": float(d.mean()), "accuracy": float((d == 0).mean())}


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("blind", type=Path)
    arg.add_argument("sha256")
    arg.add_argument("--producer-receipt", type=Path, required=True)
    arg.add_argument("--mean-column", default="mean")
    arg.add_argument("--median-column", default="median")
    args = arg.parse_args()

    lockfile = HERE / "scoring_lock.json"
    lock = load_json(lockfile)
    assert digest(__file__) == lock["scorer_sha256"]
    assert not (HERE / "scoring_receipt.json").exists()
    assert digest(args.blind) == args.sha256
    producer = load_json(args.producer_receipt)
    assert producer["predictions_sha256"] == args.sha256
    assert producer["design_sha256"] == digest(HERE / "design.json")
    ids_path = RUN / "frozen/holdout_ids.csv"
    assert digest(ids_path) == lock["holdout_id_sha256"]
    ids = read_csv(ids_path).wine_id.to_numpy()
    assert len(ids) == 272 and len(set(ids)) == 272
    blind = read_csv(args.blind)
    assert not any(x.lower() in {"quality","label","target","y","y_true"} for x in blind.columns)
    exact_ids(blind, ids)
    blind = blind.set_index("wine_id").loc[ids]
    p = blind[[f"p{i}" for i in GRADES]].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    mean = blind[args.mean_column].to_numpy()
    median = blind[args.median_column].to_numpy()
    np.testing.assert_allclose(mean, p @ GRADES, atol=5e-6, rtol=0)
    np.testing.assert_array_equal(median, GRADES[(p.cumsum(1) >= .5).argmax(1)])
    assert np.isfinite(mean).all() and ((mean >= 3-1e-5) & (mean <= 8+1e-5)).all()

    original_path = RUN / "course/test_scored.csv"
    paper_receipt_path = RUN / "course/score_receipt.json"
    course_receipt = load_json(paper_receipt_path)
    assert digest(paper_receipt_path) == lock["course_receipt_sha256"]
    assert digest(original_path) == course_receipt["scored_sha256"]
    original = read_csv(original_path)
    exact_ids(original, ids)
    original = original.set_index("wine_id").loc[ids]
    y = original.quality.to_numpy()
    assert np.isin(y, GRADES).all()
    mlp = original.mlp_expanded.to_numpy()
    mlp_rounded = np.rint(mlp).astype(int)

    gocs_blind_path = RUN / "research/gocs_test_blind.csv"
    gocs_scored_path = RUN / "research/gocs_test_scored.csv"
    gocs_receipt_path = RUN / "research/gocs_prediction_receipt.json"
    assert digest(gocs_receipt_path) == lock["gocs_receipt_sha256"]
    assert digest(gocs_blind_path) == load_json(gocs_receipt_path)["blind_sha256"]
    gocs_blind, gocs_scored = read_csv(gocs_blind_path), read_csv(gocs_scored_path)
    exact_ids(gocs_blind, ids)
    exact_ids(gocs_scored, ids)
    gocs_blind = gocs_blind.set_index("wine_id").loc[ids]
    gocs_scored = gocs_scored.set_index("wine_id").loc[ids]
    gocs = gocs_blind.gocs.to_numpy()
    assert np.isin(gocs, GRADES).all()
    np.testing.assert_array_equal(gocs, GRADES[gocs_blind[[f"p{i}" for i in GRADES]].to_numpy().argmax(1)])
    np.testing.assert_array_equal(gocs, gocs_scored.gocs)
    np.testing.assert_array_equal(y, gocs_scored.quality)
    np.testing.assert_array_equal(mlp_rounded, gocs_scored.mlp_rounded)
    gocs_metrics = checked_metrics(y, gocs)
    assert gocs_metrics["absolute_error_sum"] == 111 and round(gocs_metrics["accuracy"]*272)==179
    assert checked_metrics(y, mlp_rounded)["absolute_error_sum"] == 113

    data = pd.DataFrame(dict(wine_id=ids, quality=y, tabpfn_mean=mean, tabpfn_median=median,
                             mlp_expanded=mlp, mlp_rounded=mlp_rounded, gocs=gocs))
    comparisons = []
    bootstrap = np.random.default_rng(lock["seed"]).integers(len(data), size=(lock["draws"], len(data)))
    for first, second in lock["comparisons"]:
        d = (data[first]-y).abs().to_numpy() - (data[second]-y).abs().to_numpy()
        data[f"delta_{first}_minus_{second}"] = d
        lower, upper = np.quantile(d[bootstrap].mean(1), [.025, .975])
        comparisons.append(dict(first=first, second=second, n=len(d), difference=d.mean(),
                                ci_low=lower, ci_high=upper, lower_wines=int((d<0).sum()),
                                higher_wines=int((d>0).sum()), equal_wines=int((d==0).sum())))
    models = []
    for name in ["tabpfn_mean", "mlp_expanded", "tabpfn_median", "mlp_rounded", "gocs"]:
        metrics = checked_metrics(y, data[name].to_numpy())
        if name in ("tabpfn_mean","mlp_expanded"):
            metrics["accuracy"] = None
        models.append({"model":name, **metrics})

    outputs = {
        "tabpfn_independent_wine_scores.csv":data,
        "tabpfn_independent_metrics.csv":pd.DataFrame(models),
        "tabpfn_independent_contrasts.csv":pd.DataFrame(comparisons),
    }
    for name, frame in outputs.items():
        pending = HERE / (name + ".tmp")
        frame.to_csv(pending, index=False)
        pending.replace(HERE / name)
    receipt = {"scored_utc": datetime.now(timezone.utc).isoformat(),"scope":lock["scope"],
               "n":len(data),"producer_receipt_sha256":digest(args.producer_receipt),
               "scorer_lock_sha256":digest(lockfile),
               "scored_inputs":{str(x.name):digest(x) for x in
                   (args.blind, ids_path, original_path, gocs_blind_path, gocs_scored_path)},
               "models":models,"contrasts":comparisons,
               "output_sha256":{x:digest(HERE/x) for x in outputs}}
    pending = HERE / "scoring_receipt.json.tmp"
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    pending.replace(HERE / "scoring_receipt.json")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
