"""Development-only nested CV for two fractional kernel families."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist, pdist
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from develop import ARCHIVE, ROOT, DEV, digest, save_json, wine_data, workers

OUT = ROOT/"research"
ORDERS = (0.1, 0.25, 0.5, 0.75, 0.9, 1.)
ALPHAS = np.array([.01,.1,1.,10.])
SCALES = (.5,1.,2.)
KERNELS = [(kind,h,s) for kind in ("field","exp") for h in ORDERS
           for s in ((1.,) if kind=="field" else SCALES)]


class Geometry:
    def __init__(self,x,v):
        scaler = StandardScaler().fit(x)
        self.x, self.v = scaler.transform(x), scaler.transform(v)
        self.d, self.dv = cdist(self.x,self.x), cdist(self.v,self.x)
        self.median = np.median(self.d[np.triu_indices(len(x),1)])
        self.norm, self.normv = np.linalg.norm(self.x,axis=1), np.linalg.norm(self.v,axis=1)

    def centered(self,kind,h,scale):
        r = 2*h
        if kind=="field":
            norm, normv = self.norm**r, self.normv**r
            k = (norm[:,None]+norm[None,:]-self.d**r)*.5
            kv = (normv[:,None]+norm[None,:]-self.dv**r)*.5
        else:
            ell = self.median*scale
            k = np.exp(-(self.d/ell)**r)
            kv = np.exp(-(self.dv/ell)**r)
        col = k.mean(0)
        return k-col[:,None]-col[None,:]+col.mean(), kv-kv.mean(1)[:,None]-col[None,:]+col.mean()


def kernel_predictions(geo,t,key,alphas):
    k, kv = geo.centered(*key)
    eig, u = eigh(k, check_finite=False,driver="evd")
    assert eig.min() > -1e-8 * max(1.,eig.max())
    weights = u.T@(t-t.mean())
    coef = u@(weights[:,None]/(np.maximum(eig,0)[:,None]+np.asarray(alphas)))
    return t.mean()+kv@coef


def outer_fold(fold):
    x,y,ids=wine_data()
    tr,va=list(KFold(5,shuffle=True,random_state=42).split(x))[fold-1]
    xt,yt=x.iloc[tr].to_numpy(),y.iloc[tr].to_numpy()
    outer=Geometry(xt,x.iloc[va].to_numpy())
    losses=np.zeros((len(KERNELS),len(ALPHAS)))
    for train,val in KFold(5,shuffle=True,random_state=42).split(xt):
        geo=Geometry(xt[train],xt[val])
        for i,key in enumerate(KERNELS):
            pred=kernel_predictions(geo,yt[train],key,ALPHAS)
            losses[i] += np.abs(pred-yt[val,None]).mean(0)/5
    grid=pd.DataFrame([dict(kind=k[0],h=k[1],scale=k[2],alpha=a,inner_mae=losses[i,j])
                       for i,k in enumerate(KERNELS) for j,a in enumerate(ALPHAS)])
    groups={f"{kind}_tuned":g for kind,g in grid.groupby("kind")}
    groups.update({f"{kind}_{h:g}":g for (kind,h),g in grid.groupby(["kind","h"])})
    rows=pd.DataFrame({"fold":fold,"wine_id":ids.iloc[va].to_numpy()})
    choices={}
    cache={}
    for name,g in groups.items():
        best=g.loc[g.inner_mae.idxmin()]
        key=(str(best.kind),float(best.h),float(best.scale))
        if key not in cache:
            cache[key]=kernel_predictions(outer,yt,key,ALPHAS)
        rows[name]=cache[key][:,int(np.flatnonzero(ALPHAS==best.alpha)[0])]
        choices[name]={k:float(best[k]) for k in ("h","scale","alpha","inner_mae")}
    primal = Ridge(alpha=10.).fit(outer.x,yt).predict(outer.v)
    dual = kernel_predictions(outer,yt,("field",1.,1.),[10.])[:,0]
    err=np.abs(primal-dual).max()
    assert err<1e-9
    choices["ridge_endpoint_max_abs"]=float(err)
    return rows,choices,grid.assign(fold=fold)


if __name__ == "__main__":
    if ROOT == ARCHIVE:
        raise SystemExit("Set WINE_RUN to a reproduction directory.")
    OUT.mkdir(parents=True, exist_ok=True)
    lock=OUT/"gp_lock.json"
    if lock.exists():
        raise FileExistsError(lock)
    save_json(lock,{"utc":datetime.now(timezone.utc).isoformat(),"orders":list(ORDERS),
                    "noise_to_signal":ALPHAS.tolist(),"length_factors":list(SCALES),"outer_seed":42,
                    "inner_seed":42,"score":"mean fold continuous MAE","tie":"grid order, first minimum",
                    "code_sha":digest(Path(__file__)),"dev_sha":digest(DEV/"wines.csv")})
    with ProcessPoolExecutor(workers()) as pool:
        parts=list(pool.map(outer_fold,range(1,6)))
    pd.concat([p[0] for p in parts]).to_csv(OUT/"gp_oof.csv",index=False)
    pd.concat([p[2] for p in parts]).to_csv(OUT/"gp_inner.csv",index=False)
    save_json(OUT/"gp_choices.json",{str(i):v[1] for i,v in enumerate(parts,1)})
    print("Completed five nested folds.",flush=True)
