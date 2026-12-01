"""验证《数据划分的决策理论》公式在 wine quality 数据上的表现。
档1：配对 vs 独立 bootstrap（dev OOF，n=272 模拟）
档2：半合成 DGP 验证 γ* 公式 + CV 区间覆盖率 + NB 校正
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from arguments import parser

args = parser(__doc__, csv=True).parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
output = args.output_dir / "split_theory_validation.json"
rng_global = np.random.default_rng(20261116)
out = {}

raw = pd.read_csv(args.csv, sep=';')
wines = raw.drop_duplicates().reset_index(drop=True)
Xall = wines.drop(columns=['quality']).to_numpy(float)
yall = wines['quality'].to_numpy(float)
N, p = Xall.shape
print(f'[data] raw={len(raw)} dedup={N} p={p}', flush=True)

# ============ 档 1：配对 vs 独立 bootstrap ============
dev_idx, test_idx = train_test_split(np.arange(N), test_size=0.20, random_state=42)
X, y = Xall[dev_idx], yall[dev_idx]
print(f'[tier1] dev={len(y)} heldout_test={len(test_idx)} (test 不碰)', flush=True)

def oof_pred(make_model, X, y, K=5, seed=42):
    kf = KFold(K, shuffle=True, random_state=seed)
    pred = np.zeros(len(y))
    for tr, va in kf.split(X):
        sc = StandardScaler().fit(X[tr])
        m = make_model()
        m.fit(sc.transform(X[tr]), y[tr])
        pred[va] = m.predict(sc.transform(X[va]))
    return pred

models = {
    'Ridge': lambda: Ridge(alpha=10.0),
    'Lasso': lambda: Lasso(alpha=0.00316228, max_iter=20000),
    'MLP':   lambda: MLPRegressor(hidden_layer_sizes=(32,), alpha=1.0, random_state=42,
                                  max_iter=500, tol=1e-3, n_iter_no_change=15,
                                  learning_rate_init=0.01),
}
errs = {}
for name, mk in models.items():
    pr = oof_pred(mk, X, y)
    errs[name] = np.abs(y - pr)
    print(f'[tier1] {name} OOF MAE={errs[name].mean():.4f}', flush=True)

n_b, B = 272, 4000
tier1 = []
for a, b in [('Ridge', 'Lasso'), ('Ridge', 'MLP'), ('Lasso', 'MLP')]:
    ea, eb = errs[a], errs[b]
    d = ea - eb
    sd_d, sd_a, sd_b = d.std(ddof=1), ea.std(ddof=1), eb.std(ddof=1)
    paired_se = sd_d / np.sqrt(n_b)
    unpaired_se = np.sqrt(sd_a**2 + sd_b**2) / np.sqrt(n_b)
    idx = rng_global.integers(0, len(d), size=(B, n_b))
    bp = d[idx].mean(1)
    ia = rng_global.integers(0, len(d), size=(B, n_b))
    ib = rng_global.integers(0, len(d), size=(B, n_b))
    bu = ea[ia].mean(1) - eb[ib].mean(1)
    n_req = (1.96 * sd_d / 0.004) ** 2
    rec = dict(pair=f'{a}-{b}', mae_a=float(ea.mean()), mae_b=float(eb.mean()),
               diff=float(ea.mean() - eb.mean()), sd_d=float(sd_d),
               paired_se_analytic=float(paired_se), paired_boot_sd=float(bp.std(ddof=1)),
               unpaired_se_analytic=float(unpaired_se), unpaired_boot_sd=float(bu.std(ddof=1)),
               ratio_unpaired_over_paired=float(unpaired_se / paired_se),
               n_req_for_0004=float(n_req))
    tier1.append(rec)
    print(f"[tier1] {a}-{b}: diff={rec['diff']:+.4f} sd_d={sd_d:.4f} "
          f"paired_se={paired_se:.5f} (boot {rec['paired_boot_sd']:.5f}) "
          f"unpaired_se={unpaired_se:.5f} (boot {rec['unpaired_boot_sd']:.5f}) "
          f"ratio={rec['ratio_unpaired_over_paired']:.2f}x n_req(0.004)={n_req:.0f}", flush=True)
out['tier1'] = dict(n_bootstrap=B, n_rows=n_b, pairs=tier1)

# ============ 档 2：半合成 DGP ============
# 标准化真实特征（保留相关结构），y = 线性 f(X) + 噪声
mu_, sd_ = Xall.mean(0), Xall.std(0)
Xs = (Xall - mu_) / sd_
b_ols = np.linalg.lstsq(np.c_[np.ones(N), Xs], yall, rcond=None)[0]
f_lin = lambda Xn: np.c_[np.ones(len(Xn)), Xn] @ b_ols
resid = yall - f_lin(Xs)
sigma = float(resid.std())
print(f'[tier2] sigma={sigma:.4f} R2={1 - resid.var()/yall.var():.4f}', flush=True)

def gen(n, rng):
    i = rng.integers(0, N, n)          # bootstrap 行，保留真实 X 相关结构
    Xn = Xs[i]
    yn = f_lin(Xn) + rng.normal(0, sigma, n)
    return Xn, yn

def sq_risk(model, Xn, yn):
    return float(np.mean((yn - model.predict(Xn)) ** 2))

ALPHA = 1.0
Xbig, ybig = gen(200000, np.random.default_rng(7))
# mu_N：20 个 bootstrap 全量训练集的平均风险（估期望表现）
mu_Ns = []
for r in range(20):
    rb = np.random.default_rng(500 + r)
    i = rb.integers(0, N, N)
    m = Ridge(alpha=ALPHA).fit(Xs[i], yall[i])
    mu_Ns.append(sq_risk(m, Xbig, ybig))
mu_N = float(np.mean(mu_Ns))
print(f'[tier2] mu_N={mu_N:.5f} (sd over 20 bootstrap fits {np.std(mu_Ns):.5f})', flush=True)

gammas = np.round(np.arange(0.10, 0.76, 0.05), 2)
M = 400
curve = []
for g in gammas:
    m = int(round(g * N)); n = N - m
    Rs = np.empty(M)
    for r in range(M):
        rr = np.random.default_rng(10000 + r)
        perm = rr.permutation(N)
        tr, te = perm[:n], perm[n:]
        mo = Ridge(alpha=ALPHA).fit(Xs[tr], yall[tr])
        Rs[r] = sq_risk(mo, Xs[te], yall[te])
    mse = float(np.mean((Rs - mu_N) ** 2))
    curve.append(dict(gamma=float(g), m=m, mse=mse, mean_R=float(Rs.mean()), sd_R=float(Rs.std(ddof=1))))
    print(f'[tier2] gamma={g:.2f} m={m:4d} MSE={mse:.6f} meanR={Rs.mean():.5f}', flush=True)

best = min(curve, key=lambda t: t['mse'])
gamma_theory = 1.0 / (1.0 + (p * p / N) ** (1.0 / 3.0))
gamma_joseph = 1.0 / (1.0 + np.sqrt(p))
print(f'[tier2] best gamma={best["gamma"]:.2f} | theory={gamma_theory:.4f} | Joseph={gamma_joseph:.4f}', flush=True)
out['tier2_gamma'] = dict(curve=curve, best=best, gamma_theory=float(gamma_theory),
                          gamma_joseph=float(gamma_joseph), mu_N=mu_N, sigma=sigma, alpha=ALPHA)

# ---- 覆盖率：5-fold CV 的朴素 fold-SE vs NB 校正 ----
K = 5; M2 = 800
cov_naive = cov_nb = 0
se_ratio = []
for r in range(M2):
    rr = np.random.default_rng(20000 + r)
    perm = rr.permutation(N)
    folds = np.array_split(perm, K)
    fr = []
    for k in range(K):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(K) if j != k])
        mo = Ridge(alpha=ALPHA).fit(Xs[tr], yall[tr])
        fr.append(sq_risk(mo, Xs[te], yall[te]))
    fr = np.array(fr)
    Rhat = fr.mean(); se_n = fr.std(ddof=1) / np.sqrt(K)
    n_te = N / K; n_tr = N - n_te
    se_nb_ = se_n * np.sqrt(1 + K * n_te / n_tr)
    cov_naive += abs(Rhat - mu_N) <= 1.96 * se_n
    cov_nb += abs(Rhat - mu_N) <= 1.96 * se_nb_
    se_ratio.append(se_nb_ / se_n)
out['tier2_coverage'] = dict(K=K, reps=M2, cov_naive=float(cov_naive / M2),
                             cov_nb=float(cov_nb / M2), se_inflation=float(np.mean(se_ratio)),
                             n_te_over_n_tr=float(n_te / n_tr))
print(f"[tier2] coverage: naive={cov_naive/M2:.3f} NB={cov_nb/M2:.3f} "
      f"SE inflation={np.mean(se_ratio):.3f} (n_te/n_tr={n_te/n_tr:.3f})", flush=True)

with output.open("w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f"[done] {output}", flush=True)
