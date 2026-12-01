"""覆盖率修正 v3：oracle SE = sd(Rhat over independent datasets)，而不是 sd(mu_n)。
论文口径：Rhat 的变异 = V_inf（数据集抽样）+ 划分噪声。真 SE 必须从 Rhat 的实测分布取。
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from arguments import parser

args = parser(__doc__, csv=True).parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
output = args.output_dir / "cv_coverage_v3.json"
raw = pd.read_csv(args.csv, sep=';')
wines = raw.drop_duplicates().reset_index(drop=True)
Xall = wines.drop(columns=['quality']).to_numpy(float)
yall = wines['quality'].to_numpy(float)
N, p = Xall.shape
mu_, sd_ = Xall.mean(0), Xall.std(0)
Xs = (Xall - mu_) / sd_
b_ols = np.linalg.lstsq(np.c_[np.ones(N), Xs], yall, rcond=None)[0]
f_lin = lambda Xn: np.c_[np.ones(len(Xn)), Xn] @ b_ols
sigma = float((yall - f_lin(Xs)).std())
sq = lambda m, Xn, yn: float(np.mean((yn - m.predict(Xn)) ** 2))

K, ALPHA = 5, 1.0
n_te = N // K; n_tr = N - n_te
Xbig = Xs[np.random.default_rng(7).integers(0, N, 200000)]
ybig = f_lin(Xbig) + np.random.default_rng(8).normal(0, sigma, len(Xbig))

# 目标：mu_n = 训练规模 n_tr 时算法的平均风险
mus = [sq(Ridge(alpha=ALPHA).fit(Xs[i], yall[i]), Xbig, ybig)
       for i in [np.random.default_rng(30000 + r).integers(0, N, n_tr) for r in range(300)]]
mu_n = float(np.mean(mus))

M2 = 600
Rhats, ses = [], []
for r in range(M2):
    rd = np.random.default_rng(40000 + r)
    i = rd.integers(0, N, N)
    Xd, yd = Xs[i], f_lin(Xs[i]) + rd.normal(0, sigma, N)
    perm = rd.permutation(N); folds = np.array_split(perm, K)
    fr = []
    for k in range(K):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(K) if j != k])
        fr.append(sq(Ridge(alpha=ALPHA).fit(Xd[tr], yd[tr]), Xd[te], yd[te]))
    fr = np.array(fr); Rhats.append(fr.mean())
    ses.append(fr.std(ddof=1) / np.sqrt(K))

Rhats = np.array(Rhats); ses = np.array(ses)
se_oracle = float(Rhats.std(ddof=1))            # 真 SE：跨独立数据集的 Rhat 波动
se_naive_mean = float(ses.mean())
se_nb_mean = float((ses * np.sqrt(1 + K * n_te / n_tr)).mean())
cov_naive = float(np.mean(np.abs(Rhats - mu_n) <= 1.96 * ses))
cov_nb = float(np.mean(np.abs(Rhats - mu_n) <= 1.96 * ses * np.sqrt(1 + K * n_te / n_tr)))
cov_or = float(np.mean(np.abs(Rhats - mu_n) <= 1.96 * se_oracle))

# 方差分解核对：Var(Rhat) 应 ≈ V_inf + W/K
V_inf = float(np.var(mus, ddof=1))
print(f'[v3] mu_n={mu_n:.5f}  Var(Rhat)={Rhats.var(ddof=1):.3e}  V_inf={V_inf:.3e}  '
      f'mean(within-var/K)={np.mean(ses**2):.3e}  sum={V_inf + np.mean(ses**2):.3e}')
print(f'[v3] SE: naive={se_naive_mean:.5f}  NB={se_nb_mean:.5f}  oracle={se_oracle:.5f}  '
      f'(NB/naive={se_nb_mean/se_naive_mean:.2f}, oracle/naive={se_oracle/se_naive_mean:.2f})')
print(f'[v3] coverage: naive={cov_naive:.3f}  NB={cov_nb:.3f}  oracle={cov_or:.3f}')
result = dict(K=K, reps=M2, n_tr=n_tr, n_te=n_te, mu_n=mu_n,
              var_Rhat=float(Rhats.var(ddof=1)), V_inf=V_inf,
              mean_within_var_over_K=float(np.mean(ses ** 2)),
              se_naive=se_naive_mean, se_nb=se_nb_mean, se_oracle=se_oracle,
              cov_naive=cov_naive, cov_nb=cov_nb, cov_oracle=cov_or)
output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(f"[done] {output}")
