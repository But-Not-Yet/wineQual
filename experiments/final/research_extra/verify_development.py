"""Recompute fold metrics on exactly matched development observations."""
import argparse
import os
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parent
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
HERE = ROOT / "research_extra"
KEY = ["seed", "fold", "wine_id"]
FOLD = KEY[:2]
SEEDS = list(range(42, 47))
GRADES = np.arange(3, 9)
PK = [f"p{k}" for k in GRADES]

inputs = {}
checks = []
results = []


def read(path):
    path = Path(path)
    inputs[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def keyed(df):
    df = df.set_index(KEY).sort_index()
    assert df.index.is_unique
    return df


def compare(actual, expected, metrics, component, *, atol=2e-8):
    lhs, rhs = actual.sort_index(), expected.sort_index()
    pd.testing.assert_index_equal(lhs.index, rhs.index)
    maximum = {}
    for a, b in metrics.items():
        np.testing.assert_allclose(lhs[a], rhs[b], atol=atol, rtol=0)
        maximum[a] = float(np.abs(lhs[a]-rhs[b]).max())
    checks.append({"component": component, "fold_rows": len(lhs), "max_absolute_difference": maximum})


def fit_from_prob(df, *, normalize=False):
    p = df[PK].to_numpy()
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-6)
    if normalize:
        p = p / p.sum(axis=1, keepdims=True)
    return p @ GRADES, GRADES[(p.cumsum(1) < .5).sum(1)], GRADES[p.argmax(1)]


def align(df, target):
    df = keyed(df)
    pd.testing.assert_index_equal(df.index, target.index)
    if "quality" in df:
        np.testing.assert_array_equal(df.quality, target.quality)
    return df


def metrics(y, raw, integer):
    frame = pd.DataFrame(index=y.index)
    frame["n"] = 1
    frame["continuous_mae"] = (np.abs(raw - y.to_numpy()) if raw is not None else np.nan)
    frame["integer_mae"] = np.abs(integer - y.to_numpy())
    frame["accuracy"] = (integer == y.to_numpy())
    assert np.isfinite(frame.integer_mae).all()
    if raw is not None:
        assert np.isfinite(frame.continuous_mae).all()
    return frame.groupby(level=FOLD).agg(n=("n","sum"),
        continuous_mae=("continuous_mae","mean"), integer_mae=("integer_mae","mean"),
        accuracy=("accuracy","mean"))


def append(route, model, y, raw, integer, continuous_action, integer_action):
    folds = metrics(y, raw, integer)
    summary = folds.drop(columns="n").mean().to_dict()
    results.append({"route": route, "model": model, "seeds": folds.index.get_level_values("seed").nunique(),
                    "folds": len(folds), "wine_predictions": len(y),
                    "continuous_action": continuous_action, "integer_action": integer_action, **summary})
    return folds


def main(*, write=False, cpu_only=False):
    inputs.clear()
    checks.clear()
    results.clear()
    course = keyed(read(ROOT/"development/oof_predictions.csv"))
    wines = read(ROOT/"development/wines.csv")
    truth = []
    for seed in SEEDS:
        for fold, (_, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(wines), 1):
            truth.append(wines.iloc[val][["wine_id","quality"]].assign(seed=seed,fold=fold))
    truth = keyed(pd.concat(truth))
    pd.testing.assert_series_equal(course.quality, truth.quality)
    assert len(truth) == 5435
    seed42 = course.xs(42,level="seed",drop_level=False)
    course_folds = read(ROOT/"development/fold_metrics.csv").set_index(FOLD+["model"])
    for model in course.drop(columns="quality"):
        raw = course[model].to_numpy()
        folds = append("course",model,course.quality,raw,np.rint(raw),"raw regressor","rounded regressor")
        compare(folds,course_folds.xs(model,level="model"),
                {"n":"n","continuous_mae":"continuous","integer_mae":"rounded"},"course/"+model)

    ordinal_folds = read(HERE/"ordinal/fold_metrics.csv").set_index(FOLD+["model"])
    ordinal_whole = read(HERE/"ordinal/overall_metrics.csv").set_index("model")
    for route in ("ordinal","catboost"):
        for model,group in read(HERE/f"ordinal/{route}_predictions.csv").groupby("model"):
            frame = align(group,course)
            if route == "ordinal":
                raw, integer, _ = fit_from_prob(frame)
                np.testing.assert_allclose(raw,frame.raw,rtol=0,atol=1e-8)
                np.testing.assert_array_equal(integer,frame.integer)
                actions = ("posterior mean","lower posterior median")
            else:
                raw = frame.raw.to_numpy()
                integer = np.clip(np.rint(raw), 3, 8)
                np.testing.assert_array_equal(integer,frame.integer)
                actions = ("raw regressor","rounded and clipped regressor")
            folds = append(route,model,course.quality,raw,integer,*actions)
            compare(folds,ordinal_folds.xs(model,level="model"),
                    {"n":"n","continuous_mae":"raw_mae","integer_mae":"integer_mae","accuracy":"accuracy"},route+"/"+model)
            np.testing.assert_allclose(folds[["continuous_mae","integer_mae","accuracy"]].mean(),
                                       ordinal_whole.loc[model,["raw_mae","integer_mae","accuracy"]],atol=2e-8)

    if not cpu_only:
        foundation_folds = read(HERE/"foundation/fold_metrics.csv").set_index(FOLD+["model"])
        for model in ("tabicl", "tabpfn"):
            directory = HERE / "foundation" / f"{model}_extra"
            legacy_tabicl = model == "tabicl" and not (directory / "s42_f1.csv").is_file()
            seeds = SEEDS[1:] if legacy_tabicl else SEEDS
            frames = [read(directory / f"s{seed}_f{fold}.csv")
                      for seed in seeds for fold in range(1, 6)]
            if legacy_tabicl:
                frames.append(read(ROOT / "research/tabicl_oof.csv").assign(seed=42))
            frame = align(pd.concat(frames), course)
            mean, median, mode = fit_from_prob(frame, normalize=True)
            if legacy_tabicl:
                ix = frame.index.get_level_values("seed") == 42
                np.testing.assert_array_equal(median[ix], frame.loc[ix, "median"])
                np.testing.assert_array_equal(mode[ix], frame.loc[ix, "mode"])
            folds = append("foundation",model,course.quality,mean,median,"posterior mean","lower posterior median")
            expected = foundation_folds.xs(model,level="model")
            compare(folds,expected,{"n":"n","continuous_mae":"mean_continuous_mae",
                    "integer_mae":"median_mae","accuracy":"median_accuracy"},"foundation/"+model)
            for action, decision in (("mode",mode),("rounded_mean",np.rint(mean))):
                auxiliary = metrics(course.quality,None,decision)
                compare(auxiliary,expected,{"integer_mae":f"{action}_mae","accuracy":f"{action}_accuracy"},
                        f"foundation/{model}/{action}")

    nb = align(read(ROOT/"research/nb_oof.csv").assign(seed=42),seed42)
    mean, median, _ = fit_from_prob(nb)
    np.testing.assert_array_equal(median,nb["median"])
    nb_folds = append("ordinal","gaussian_nb",seed42.quality,mean,median,"posterior mean","lower posterior median")
    compare(nb_folds,ordinal_folds.xs("gaussian_nb",level="model"),
            {"n":"n","continuous_mae":"raw_mae","integer_mae":"integer_mae","accuracy":"accuracy"},"ordinal/gaussian_nb")

    gocs = align(read(ROOT/"research/gocs_oof.csv"),course)
    _, _, mode = fit_from_prob(gocs)
    np.testing.assert_array_equal(mode,gocs.gocs)
    folds = append("ordinal","gocs",course.quality,None,mode,"","published soft vote mode")
    compare(folds,read(ROOT/"research/gocs_fold_metrics.csv").set_index(FOLD),
            {"integer_mae":"integer_mae","accuracy":"accuracy"},"ordinal/gocs")

    frac = align(read(HERE/"fractional/matched_oof.csv"),course)
    scores = read(HERE/"fractional/fold_scores.csv").set_index(FOLD)
    for model, name in {"field_tuned":"field","exp_tuned":"powered","exp_0.5":"laplace","exp_1":"rbf"}.items():
        raw = frac[model].to_numpy()
        folds = append("fractional",model,course.quality,raw,np.rint(raw),"raw regressor","rounded regressor")
        compare(folds,scores,{"continuous_mae":name},"fractional/"+model)
    for comparator in ("ridge","mlp_expanded"):
        np.testing.assert_allclose(frac[comparator],course[comparator],rtol=0,atol=1e-14)

    table = pd.DataFrame(results)
    assert table.model.is_unique
    tag = "_cpu" if cpu_only else ""
    comparison_path = HERE / f"comparison_25fold{tag}.csv"
    if write:
        table.to_csv(comparison_path, index=False)
    else:
        expected = read(comparison_path).fillna({"continuous_action":""})
        pd.testing.assert_frame_equal(table,expected,check_dtype=False,rtol=0,atol=2e-8)
    measured_max = max(v for item in checks for v in item["max_absolute_difference"].values())
    receipt = {"status":"passed","reference_wine_count":len(wines),"reference_key_count":len(course),
               "reference_folds":len(course.groupby(level=FOLD)),"models":len(table),
               "model_wine_rows_aligned":int(table.wine_predictions.sum()),
               "development_only":True,"fold_aggregation":"equal weight per fold",
               "probability_models":["linear_probit","ordinal_gp","gaussian_nb","gocs"] + ([] if cpu_only else ["tabicl","tabpfn"]),
               "max_absolute_score_difference_allowed":2e-8,
               "max_absolute_score_difference_observed":measured_max,
               "comparisons":checks,"input_sha256":inputs}
    if write:
        (HERE/f"verification{tag}.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="Verify and summarize the CPU models only.")
    parser.add_argument("--write", action="store_true", help="Write a new comparison table and verification receipt.")
    args = parser.parse_args()
    if args.write and ROOT == ARCHIVE:
        parser.error("Set WINE_RUN to a reproduction directory before writing.")
    receipt = main(write=args.write, cpu_only=args.cpu_only)
    print(f"Verified {receipt['models']} models on {receipt['reference_folds']} matched folds.")
