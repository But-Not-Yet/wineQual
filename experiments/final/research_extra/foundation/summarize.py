"""Compute OOF ordinal decisions, threshold calibration and plug-in risks."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRADES = np.arange(3, 9)
PROB = [f"p{k}" for k in GRADES]


def evaluate(model, rows, wines):
    output, calibration = [], []
    rows = rows.merge(wines[["wine_id","quality"]], on="wine_id", validate="m:1")
    for seed, group in rows.groupby("seed"):
        expected = {}
        for i, (_, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(wines), 1):
            expected[i] = set(wines.iloc[val].wine_id)
        assert len(group) == len(wines) and group.wine_id.is_unique
        assert all(set(group[group.fold == i].wine_id) == ids for i, ids in expected.items())
        pr = group[PROB].to_numpy()
        assert np.isfinite(pr).all() and (pr >= 0).all()
        assert np.allclose(pr.sum(axis=1), 1, atol=1e-6)
        pr /= pr.sum(axis=1, keepdims=True)
        cdf = pr.cumsum(axis=1)[:, :-1]
        y = group.quality.to_numpy()
        mean = pr @ GRADES
        median = GRADES[(cdf < .5).sum(axis=1)]
        mode = GRADES[pr.argmax(axis=1)]
        for action, pred in {"mean": mean, "rounded_mean": np.rint(mean), "median": median, "mode": mode}.items():
            group[action] = pred
        group["plugin_risk"] = np.minimum(cdf, 1-cdf).sum(axis=1)
        group["median_loss"] = abs(median-y)
        np.testing.assert_allclose(group.plugin_risk, (pr*abs(median[:,None]-GRADES)).sum(axis=1), atol=1e-12)
        for fold, part in group.groupby("fold"):
            raw, true = part["mean"], part.quality
            result = dict(model=model, seed=seed, fold=fold, n=len(part),
                          mean_continuous_mae=float(np.mean(abs(raw-true))),
                          plugin_risk=float(part.plugin_risk.mean()))
            for action in ("rounded_mean","median","mode"):
                error = abs(part[action]-true)
                result[f"{action}_mae"] = float(error.mean())
                result[f"{action}_accuracy"] = float((error==0).mean())
            result["plugin_gap"] = result["median_mae"]-result["plugin_risk"]
            output.append(result)
        for k,c in zip(GRADES[:-1], cdf.T):
            true = y<=k
            for index in range(5):
                mask = np.minimum(np.floor(c*5).astype(int),4) == index
                if mask.any():
                    calibration.append(dict(model=model,seed=seed,target=f"Y<={k}",bin=index,
                        n=int(mask.sum()),prediction=c[mask].mean(),observed=true[mask].mean()))
        r = group.plugin_risk.to_numpy()
        bins = np.minimum(np.floor(r/.2).astype(int), 4)
        for i in range(5):
            mask = bins==i
            if mask.any():
                calibration.append(dict(model=model,seed=seed,target="median_absolute_loss",bin=i,
                    n=int(mask.sum()),prediction=r[mask].mean(),observed=group.median_loss.to_numpy()[mask].mean()))
    return output,calibration


def main():
    wines = pd.read_csv(ROOT/"development/wines.csv")
    frames = []
    for model in ("tabicl", "tabpfn"):
        paths = sorted((HERE/(model+"_extra")).glob("s*_f*.csv"))
        predictions = [pd.read_csv(p) for p in paths]
        if model == "tabicl":
            old = pd.read_csv(ROOT/"research/tabicl_oof.csv").assign(seed=42)
            assert np.array_equal(old["median"], GRADES[(old[PROB].cumsum(axis=1)<.5).sum(axis=1)])
            assert np.array_equal(old["mode"], GRADES[old[PROB].to_numpy().argmax(axis=1)])
            predictions.insert(0, old[["seed","fold","wine_id",*PROB]])
        if predictions:
            frames.append((model,pd.concat(predictions,ignore_index=True)))
    metrics, checks = [], []
    for model, data in frames:
        values, calib = evaluate(model, data, wines)
        metrics.extend(values)
        checks.extend(calib)
    result = pd.DataFrame(metrics)
    result.to_csv(HERE/"fold_metrics.csv",index=False)
    result.drop(columns=["fold","n"]).groupby(["model","seed"]).mean().to_csv(HERE/"seed_metrics.csv")
    pd.DataFrame(checks).to_csv(HERE/"calibration.csv",index=False)


if __name__ == "__main__":
    main()
