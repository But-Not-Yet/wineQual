"""Audit prediction keys and summarize matched nested-CV scores."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parents[1]
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
OUT = ROOT / "research_extra" / "fractional"
KEYS = ["seed","fold","wine_id"]
MODELS = {"ridge":"ridge", "mlp":"mlp_expanded", "field":"field_tuned",
          "powered":"exp_tuned", "laplace":"exp_0.5", "rbf":"exp_1"}


def load_folds():
    prior = ROOT / "research"
    old_predictions = pd.read_csv(prior / "gp_oof.csv").assign(seed=42)
    old_grid = pd.read_csv(prior / "gp_inner.csv").assign(seed=42)
    old_choices = json.loads((prior / "gp_choices.json").read_text())
    predictions, grids = [old_predictions], [old_grid]
    choices = {(42,int(fold)):values for fold,values in old_choices.items()}
    for seed in range(43,47):
        for fold in range(1,6):
            prefix=OUT/"folds"/f"{seed}_{fold}"
            if prefix.with_suffix(".csv").is_file():
                predictions.append(pd.read_csv(prefix.with_suffix(".csv")))
                grids.append(pd.read_csv(prefix.with_suffix(".grid.csv")))
                choices[seed,fold] = json.loads(prefix.with_suffix(".json").read_text())
    return pd.concat(predictions,ignore_index=True), pd.concat(grids,ignore_index=True), choices


if __name__=="__main__":
    if ROOT == ARCHIVE:
        raise SystemExit("Set WINE_RUN to a reproduction directory.")
    predictions, grid, choices = load_folds()
    oof = pd.read_csv(ROOT/"development/oof_predictions.csv")
    matched = predictions.merge(oof,on=KEYS,validate="one_to_one",how="left")
    assert matched.quality.notna().all()
    assert len(grid)==24*4*len(choices)
    sizes = oof.groupby(KEYS[:2]).size()
    for key, n in matched.groupby(KEYS[:2]).size().items():
        assert n==sizes[key]
    assert np.isfinite(matched[list(MODELS.values())]).all().all()
    matched[KEYS+["quality",*MODELS.values()]].to_csv(OUT/"matched_oof.csv",index=False)
    grid.to_csv(OUT/"inner_grid.csv",index=False)
    fold_choices = pd.DataFrame([{"seed":s,"fold":f,
                                  "field_h":c["field_tuned"]["h"],
                                  "powered_h":c["exp_tuned"]["h"],
                                  "ridge_endpoint_max_abs":c["ridge_endpoint_max_abs"]}
                                 for (s,f),c in choices.items()])
    fold_choices.to_csv(OUT/"fold_choices.csv",index=False)
    assert fold_choices.ridge_endpoint_max_abs.max() < 1e-9
    frame = matched[KEYS[:2]].assign(**{
        name: (matched[col]-matched.quality).abs() for name,col in MODELS.items()})
    fold_scores=frame.groupby(KEYS[:2]).mean()
    comparison_pairs=[("powered",m) for m in ("ridge","rbf","laplace","mlp")]
    comparison_pairs += [("field",m) for m in ("ridge","rbf","laplace","mlp")]
    for left,right in comparison_pairs:
        fold_scores[left+"_minus_"+right]=fold_scores[left]-fold_scores[right]
    fold_scores.to_csv(OUT/"fold_scores.csv")
    per_seed=fold_scores.groupby("seed").mean().join(fold_scores.groupby("seed").size().rename("folds"))
    per_seed.to_csv(OUT/"per_seed_mae.csv")
    rounded=matched[KEYS[:2]].assign(**{
        name: (np.rint(matched[col])-matched.quality).abs() for name,col in MODELS.items()})
    rounded.groupby(KEYS[:2]).mean().groupby("seed").mean().to_csv(OUT/"per_seed_rounded_mae.csv")
    aggregate=fold_scores.mean().rename("mean_fold_mae_or_delta")
    aggregate.to_csv(OUT/"aggregate.csv")
    print(f"Matched folds: {len(fold_scores)}/25")
    print(per_seed.round(5).to_string())
    print(aggregate.round(5).to_string())
    print(fold_choices[["field_h","powered_h"]].apply(pd.Series.value_counts).fillna(0).to_string())
    print("H=1 maximum difference",fold_choices.ridge_endpoint_max_abs.max())

    if len(fold_scores)==25:
        plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
        fig,axes=plt.subplots(1,2,figsize=(8.6,2.9),sharey=True,layout="constrained")
        for ax,model,title in zip(axes,("powered","field"),("Powered exponential","Fractional Brownian field")):
            for comparator,label in (("ridge","Ridge"),("rbf","RBF"),("laplace","Laplace"),("mlp","MLP")):
                ax.plot(per_seed.index,per_seed[model+"_minus_"+comparator],"o-",ms=3,lw=1,label=label)
            ax.axhline(0,c="0.65",linestyle="--",linewidth=.8)
            ax.set(xticks=per_seed.index,xlabel="Outer split seed")
            ax.set_title(title,loc="left")
        axes[0].set_ylabel("MAE difference (score points)")
        axes[1].legend(frameon=False,ncols=2,fontsize=7)
        fig.savefig(OUT/"repeat_deltas.pdf")
