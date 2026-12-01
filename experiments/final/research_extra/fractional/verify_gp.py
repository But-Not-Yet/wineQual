"""Verify final nested fits with a positive-definite solve and fresh splits."""
import json
import sys
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import KFold

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parents[1]
ROOT = Path(os.environ.get("WINE_RUN", ARCHIVE)).resolve()
OUT = ROOT / "research_extra" / "fractional"
sys.path.insert(0,str(ARCHIVE/"code"))
from develop import wine_data
from research_gp import Geometry
from summarize_gp import load_folds


if ROOT == ARCHIVE:
    raise SystemExit("Set WINE_RUN to a reproduction directory.")

predictions, grid, choices = load_folds()
assert len(choices)==25 and len(predictions)==5435
x,y,ids=wine_data()
maximum_errors={}
for (seed, fold), config in choices.items():
    train, val=list(KFold(5,shuffle=True,random_state=seed).split(x))[fold-1]
    subset=grid.loc[(grid.seed==seed)&(grid.fold==fold)]
    actual=predictions.loc[(predictions.seed==seed)&(predictions.fold==fold)]
    assert np.array_equal(ids.iloc[val],actual.wine_id)
    geom=Geometry(x.iloc[train].to_numpy(),x.iloc[val].to_numpy())
    y_train=y.iloc[train].to_numpy()
    error=[]
    for family in ("field","exp"):
        candidates=subset.loc[subset.kind==family]
        chosen=config[family+"_tuned"]
        minimum=candidates.loc[candidates.inner_mae.idxmin()]
        assert all(np.isclose(minimum[k],chosen[k],rtol=0,atol=1e-13)
                   for k in ("h","scale","alpha","inner_mae"))
        k,kv=geom.centered(family,chosen["h"],chosen["scale"])
        k.flat[::len(k)+1]+=chosen["alpha"]
        expected=y_train.mean()+kv@solve(k,y_train-y_train.mean(),assume_a="pos")
        error.append(float(np.max(np.abs(expected-actual[family+"_tuned"]))))
    maximum_errors[str(seed)+"_"+str(fold)]=max(error)
assert max(maximum_errors.values())<1e-10
(OUT/"verification.json").write_text(json.dumps({
    "folds":len(choices),"matched_predictions":len(predictions),
    "max_eigensolve_vs_cholesky":max(maximum_errors.values()),"per_fold":maximum_errors},
    indent=2)+"\n")
print("Verified 25 split keys, inner-grid minima, and both outer predictions by Cholesky.")
