"""Calculate a development-only semivariogram of same-fold Ridge residuals."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parents[1]
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
OUT = ROOT / "research_extra" / "fractional"
KEYS = ["seed", "fold"]
EDGES = np.array([0, .25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, np.inf])
PROFILE_H = np.arange(.05, 1.001, .025)


def dev_pairs(wines, oof):
    for (seed, fold), predictions in oof.groupby(KEYS):
        val = wines.loc[predictions.wine_id]
        train = wines.drop(predictions.wine_id)
        coords = StandardScaler().fit(train).transform(val)
        distance = pdist(coords)
        left, right = np.triu_indices(len(val), k=1)
        mean_residual = pdist(predictions.residual.to_numpy()[:, None], metric="sqeuclidean") / 2
        yield pd.DataFrame(dict(
            seed=seed, fold=fold, distance=distance, semivariance=mean_residual,
            wine_left=predictions.wine_id.to_numpy()[left],
            wine_right=predictions.wine_id.to_numpy()[right],
        ))


def summarize(group):
    n_wines = len(np.union1d(group.wine_left, group.wine_right))
    return {"n_pairs":len(group), "n_wines":n_wines,
            "mean_distance":group.distance.mean(), "semivariance":group.semivariance.mean()}


def profile_group(pairs, cutoff):
    subset = pairs.loc[pairs.distance.between(0, cutoff, inclusive="right")].copy()
    groups = [g for _, g in subset.groupby("bin") if len(g) >= 30]
    if len(groups) < 3:
        return []
    observed = np.array([g.semivariance.mean() for g in groups])
    weight = np.sqrt([len(g) for g in groups])
    weight /= np.linalg.norm(weight)
    flat = np.average(observed, weights=weight**2)
    error_flat = np.linalg.norm(weight * (observed - flat))
    result = []
    for h in PROFILE_H:
        transformed = np.array([(g.distance**(2*h)).mean() for g in groups])
        design = np.column_stack([np.ones(len(groups)), transformed])
        params, err = nnls(weight[:, None]*design, weight*observed)
        result.append(dict(cutoff=cutoff, H=h, intercept=params[0], coefficient=params[1],
                           rmse=err, constant_rmse=error_flat, bins=len(groups)))
    return result


def plot(by_seed, profiles):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6,3.2), layout="constrained")
    for seed, group in by_seed.groupby("seed"):
        solid = group.loc[group.n_pairs>=30]
        sparse = group.loc[group.n_pairs<30]
        line, = left.plot(solid.mean_distance,solid.semivariance,"o-",ms=3,lw=1,label=seed)
        left.scatter(sparse.mean_distance,sparse.semivariance,s=13,
                     edgecolor=line.get_color(),facecolor="none",alpha=.65)
    left.set(xscale="log",xlabel="Standardized feature distance (bin mean)",
             ylabel="Ridge residual semivariance (score²)")
    left.set_title("Same-fold residual pairs",loc="left")
    left.legend(frameon=False,ncols=2,fontsize=7)
    plotted = profiles.loc[(profiles.seed==42)&(profiles.fold==0)]
    for cutoff, group in plotted.groupby("cutoff"):
        right.plot(group.H,group.rmse / group.constant_rmse,label=f"d ≤ {cutoff:g}")
    right.axhline(1,color="0.65",lw=1,ls="--")
    right.set(xlabel="Candidate H",ylabel="Weighted RMSE / flat-model RMSE")
    right.set_title("Seed 42, power-law sensitivity",loc="left")
    right.legend(frameon=False,fontsize=7)
    fig.savefig(OUT/"semivariogram.pdf")
    fig.savefig(OUT/"semivariogram.png",dpi=180)


if __name__ == "__main__":
    if ROOT == ARCHIVE:
        raise SystemExit("Set WINE_RUN to a reproduction directory.")
    OUT.mkdir(parents=True, exist_ok=True)
    wines=pd.read_csv(ROOT/"development/wines.csv").set_index("wine_id")
    oof=pd.read_csv(ROOT/"development/oof_predictions.csv")
    assert len(wines)==1087 and len(oof)==5435 and not oof.duplicated(["seed","wine_id"]).any()
    assert np.array_equal(wines.loc[oof.wine_id, "quality"],oof.quality)
    oof["residual"]=oof.quality-oof.ridge
    pairs=pd.concat(dev_pairs(wines.drop(columns="quality"),oof),ignore_index=True)
    assert len(pairs)==sum(n*(n-1)//2 for n in oof.groupby(KEYS).size())
    zero=pairs.loc[pairs.distance==0]
    zero.groupby(KEYS).semivariance.agg(["count","mean"]).to_csv(OUT/"zero_distance.csv")
    pairs=pairs.loc[pairs.distance>0].copy()
    pairs["bin"]=np.searchsorted(EDGES[1:],pairs.distance,side="left")
    by_seed=pd.DataFrame([{"seed":s,"bin":b,**summarize(g)}
                          for (s,b),g in pairs.groupby(["seed","bin"])])
    by_fold=pd.DataFrame([{"seed":s,"fold":f,"bin":b,**summarize(g)}
                          for (s,f,b),g in pairs.groupby(KEYS+["bin"])])
    for name, table in [("semivariogram_by_seed.csv",by_seed),("semivariogram_bins.csv",by_fold)]:
        table["distance_lower"]=EDGES[table.bin]
        table["distance_upper"]=EDGES[table.bin+1]
        table.to_csv(OUT/name,index=False)
    records = []
    for seed,g in pairs.groupby("seed"):
        for fold,group in [(0,g),*g.groupby("fold")]:
            for cutoff in (1.5,2.,3.,6.):
                records.extend({"seed":seed,"fold":fold,**p} for p in profile_group(group,cutoff))
    profiles=pd.DataFrame(records)
    profiles.to_csv(OUT/"power_profiles.csv",index=False)
    minimum=profiles.loc[profiles.groupby(KEYS+["cutoff"]).rmse.idxmin()].copy()
    minimum.loc[minimum.coefficient <= 1e-10, "H"] = np.nan
    minimum.to_csv(OUT/"power_best.csv",index=False)
    plot(by_seed,profiles)
    print(by_seed.loc[by_seed.seed==42].to_string(index=False))
    print(minimum.loc[minimum.fold==0].round(4).to_string(index=False))
