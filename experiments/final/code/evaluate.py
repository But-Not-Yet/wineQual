"""Freeze a reproduced protocol, evaluate once, and summarize saved paired predictions."""
import argparse
import errno
import os
import time
from contextlib import contextmanager
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from develop import ARCHIVE, DEV, FROZEN, ROOT, PRIMARY, SEEDS, digest, raw_frame, save_json, wine_data
from paired_stats import paired, self_check

COURSE = ROOT / "course"
MODELS = ["mean", "median", "ridge", "lasso", "mlp_original", "mlp_expanded"]
SCORING_MODELS = [n for n in MODELS if n != "mlp_original"]
EXPECTED = {"mean": [.6916, .6913], "median": [.6650, .6651], "ridge": [.5174, .5171],
            "lasso": [.5175, .5169], "mlp_original": [.5170, .5208], "mlp_expanded": [.5110, .5121]}


@contextmanager
def evaluation_lock():
    """Serialize writes to the freeze and scoring receipts across processes."""
    with (FROZEN / ".evaluation.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def save_frame(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def fold_scores(frame, names):
    folds = []
    for (seed, fold), rows in frame.groupby(["seed", "fold"]):
        y = rows.quality.to_numpy()
        for name in names:
            p = rows[name].to_numpy()
            folds.append(dict(seed=seed, fold=fold, model=name, n=len(y),
                              continuous=np.mean(np.abs(y-p)), rounded=np.mean(np.abs(y-np.rint(p)))))
    return pd.DataFrame(folds)


def audit_development():
    X, y, ids = wine_data()
    paths = [DEV / f"fold_{s}_{v}.csv" for s in SEEDS for v in range(1, 6)]
    oof = pd.concat([read(path) for path in paths], ignore_index=True)
    assert len(oof) == 5435 and not oof.duplicated(["seed", "wine_id"]).any()
    assert np.isfinite(oof[MODELS]).all().all()
    for seed in SEEDS:
        for fold, (_, va) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X), 1):
            rows = oof[(oof.seed == seed) & (oof.fold == fold)]
            np.testing.assert_array_equal(rows.wine_id, ids.iloc[va])
            np.testing.assert_array_equal(rows.quality, y.iloc[va])
    score = fold_scores(oof, MODELS)
    for m, expected in EXPECTED.items():
        part = score[score.model == m]
        actual = [part[part.seed == 42].continuous.mean(), part.continuous.mean()]
        if [f"{v:.4f}" for v in actual] != [f"{v:.4f}" for v in expected]:
            raise ValueError(f"Development discrepancy: {m}, measured {actual}, expected {expected}")
    train = json.loads((FROZEN / "training.json").read_text())
    assert train["ridge"]["settings"] == {"alpha": 10}
    np.testing.assert_allclose(train["lasso"]["settings"]["alpha"], 10**-2.5)
    assert train["mlp_expanded"]["settings"] == {"alpha": 2., "hidden_layer_sizes": [64]}
    save_frame(oof, DEV / "oof_predictions.csv")
    save_frame(score, DEV / "fold_metrics.csv")


def immutable_files():
    paths = [DEV / "design.json", DEV / "wines.csv", DEV / "oof_predictions.csv", DEV / "fold_metrics.csv",
             FROZEN / "training.json", FROZEN / "holdout_ids.csv",
             *(FROZEN / f"{m}.joblib" for m in PRIMARY),
             *(ARCHIVE / "code" / f for f in ["develop.py", "evaluate.py", "paired_stats.py"])]
    return {f"{p.parent.name}/{p.name}": digest(p) for p in paths}


def freeze():
    path = FROZEN / "lock.json"
    if path.exists():
        check_lock()
        return
    assert self_check()
    audit_development()
    save_json(path, {"frozen_utc": datetime.now(timezone.utc).isoformat(),
                     "files": immutable_files(), "decision": "continuous MAE primary; two MLP-minus-linear contrasts",
                     "matched_seed42_and_25_fold_mae": True, "synthetic_tests_passed": True})


def check_lock():
    lock = json.loads((FROZEN / "lock.json").read_text())
    assert lock["files"] == immutable_files(), "Frozen artifacts changed."


def score_once(csv):
    check_lock()
    scored_path = COURSE / "test_scored.csv"
    blind_path = COURSE / "test_predictions_blind.csv"
    if scored_path.exists():
        receipt = COURSE / "score_receipt.json"
        if not receipt.exists():
            recovered = read(scored_path)
            pd.testing.assert_frame_equal(recovered.drop(columns="quality"), read(blind_path))
            assert len(recovered) == 272 and recovered.quality.notna().all()
            write_receipt(scored_path, blind_path)
        return
    raw = raw_frame(csv)
    ids = read(FROZEN / "holdout_ids.csv").wine_id.to_numpy()
    dev_ids = set(read(DEV / "wines.csv").wine_id)
    assert len(set(ids)) == 272 and not set(ids).intersection(dev_ids)
    if not blind_path.exists():
        blind = pd.DataFrame({"wine_id": ids})
        x = raw.drop(columns="quality").iloc[ids]
        config = json.loads((FROZEN / "training.json").read_text())
        for name in ["mean", "median"]:
            blind[name] = config[name]
        for name in PRIMARY:
            model = joblib.load(FROZEN / f"{name}.joblib")
            blind[name] = model.predict(x)
        assert np.isfinite(blind[SCORING_MODELS]).all().all()
        save_frame(blind, blind_path)
    scored = read(blind_path)
    np.testing.assert_array_equal(scored.wine_id, ids)
    assert not scored.wine_id.duplicated().any() and len(scored) == 272
    scored.insert(1, "quality", raw.quality.iloc[ids].to_numpy())
    save_frame(scored, scored_path)
    write_receipt(scored_path, blind_path)


def write_receipt(scored_path, blind_path):
    timestamp = datetime.fromtimestamp(scored_path.stat().st_mtime, timezone.utc).isoformat()
    save_json(COURSE / "score_receipt.json", {"scored_utc": timestamp,
              "test_rows": 272, "freeze_sha256": digest(FROZEN / "lock.json"),
              "blind_sha256": digest(blind_path), "scored_sha256": digest(scored_path)})


def summarize(*, output=COURSE, archived=False):
    if archived:
        assert ROOT == ARCHIVE
        receipt = json.loads((COURSE / "score_receipt.json").read_text())
        assert digest(FROZEN / "lock.json") == receipt["freeze_sha256"]
    else:
        check_lock()
    output.mkdir(parents=True, exist_ok=True)
    path = COURSE / "test_scored.csv"
    receipt = json.loads((COURSE / "score_receipt.json").read_text())
    assert digest(path) == receipt["scored_sha256"]
    test = read(path)
    folds = read(DEV / "fold_metrics.csv")
    y = test.quality.to_numpy()
    table, pairs, counts = [], [], []
    for name in SCORING_MODELS:
        p = test[name].to_numpy()
        ds = folds[folds.model == name]
        table.append(dict(model=name, dev_continuous=ds.continuous.mean(), dev_rounded=ds.rounded.mean(),
                          dev_fold_sd=ds.continuous.std(ddof=1), test_continuous=np.abs(y-p).mean(),
                          test_rounded=np.abs(y-np.rint(p)).mean()))
        for (truth, predicted), n in pd.DataFrame({"quality": y, "grade": np.rint(p).astype(int)}).value_counts().items():
            counts.append(dict(model=name, quality=truth, prediction=predicted, count=n))
        sub = [a for a in counts if a["model"] == name]
        assert sum(a["count"] for a in sub) == len(test)
        np.testing.assert_allclose(sum(abs(a["quality"]-a["prediction"])*a["count"] for a in sub)/len(test),
                                   table[-1]["test_rounded"])
    for metric, action in [("continuous", np.asarray), ("rounded", np.rint)]:
        e = {m: np.abs(y-action(test[m].to_numpy())) for m in PRIMARY}
        direct = np.array([e["mlp_expanded"].mean()-e[m].mean() for m in ["ridge", "lasso"]])
        diff = np.column_stack([e["mlp_expanded"]-e[m] for m in ["ridge", "lasso"]])
        np.testing.assert_allclose(direct, diff.mean(axis=0), atol=1e-14)
        for model, result in zip(["ridge","lasso"], paired(diff, permutations=(metric=="continuous"))):
            pairs.append(dict(metric=metric, comparison="mlp_expanded-"+model, **result))
    save_frame(pd.DataFrame(table), output / "results.csv")
    save_frame(pd.DataFrame(pairs), output / "contrasts.csv")
    save_frame(pd.DataFrame(counts), output / "rounded_counts.csv")

    mdl_error = np.abs(y - test.mlp_expanded.to_numpy())
    diagnostics = []
    for reference in ("ridge", "lasso"):
        d = mdl_error - np.abs(y - test[reference].to_numpy())
        sd = d.std(ddof=1)
        se = sd / np.sqrt(len(d))
        diagnostics.append(dict(reference=reference, n=len(d), mlp_lower=(d < 0).sum(),
                                mlp_higher=(d > 0).sum(), equal=(d == 0).sum(),
                                mean_difference=d.mean(), paired_sd=sd, paired_se=se,
                                mean_difference_in_se=d.mean()/se))
    save_frame(pd.DataFrame(diagnostics), output / "tie_diagnostics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "score", "summarize"))
    parser.add_argument("--csv")
    args = parser.parse_args()
    if ROOT == ARCHIVE:
        parser.error("Use verify.py for archived results. Set WINE_RUN for a reproduction.")
    COURSE.mkdir(parents=True, exist_ok=True)
    if not FROZEN.is_dir():
        parser.error("Run develop.py before evaluation.")
    with evaluation_lock():
        if args.mode == "freeze":
            freeze()
        elif args.mode == "score":
            if not args.csv:
                parser.error("Score requires the original --csv.")
            score_once(args.csv)
        else:
            summarize()
