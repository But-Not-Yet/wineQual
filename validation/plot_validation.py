"""画验证图：左=gamma* 曲线，右=CV 覆盖率"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arguments import parser

args = parser(__doc__).parse_args()

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                     "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})

d = json.loads((args.output_dir / "split_theory_validation.json").read_text(encoding="utf-8"))
c = json.loads((args.output_dir / "cv_coverage_v3.json").read_text(encoding="utf-8"))

cur = d['tier2_gamma']['curve']
g = np.array([t['gamma'] for t in cur])
mse = np.array([t['mse'] for t in cur])
best = d['tier2_gamma']['best']
th = d['tier2_gamma']['gamma_theory']
jo = d['tier2_gamma']['gamma_joseph']

fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6))

# --- 左：MSE vs gamma ---
ax[0].plot(g, mse * 1e3, 'o-', c='#1f77b4', ms=4, lw=1.4, label='measured MSE$(\\hat R;\\mu_N)$')
ax[0].axvline(th, c='#d62728', ls='--', lw=1.2, label=f'theory $\\gamma^*$={th:.3f}')
ax[0].axvline(jo, c='#2ca02c', ls=':', lw=1.2, label=f'Joseph {jo:.3f}')
ax[0].axvline(0.20, c='k', ls='-.', lw=1.0, label='course split 0.20')
ax[0].plot(best['gamma'], best['mse'] * 1e3, '*', ms=13, c='#ff7f0e',
           label=f"measured min {best['gamma']:.2f}")
ax[0].set_xlabel('test fraction $\\gamma$')
ax[0].set_ylabel('MSE$(\\hat R;\\mu_N)$  ($\\times10^{-3}$)')
ax[0].set_title('(a) Optimal test fraction on real feature structure', fontsize=9)
ax[0].legend(fontsize=6.5, loc='upper right')

# --- 右：覆盖率 ---
labels = ['naive\nfold-SE', 'Nadeau-Bengio\ncorrected', 'true SE\n(oracle)']
vals = [c['cov_naive'], c['cov_nb'], c['cov_oracle']]
cols = ['#d62728', '#2ca02c', '#7f7f7f']
ax[1].bar(range(3), vals, color=cols, width=.5)
ax[1].axhline(.95, c='k', ls='--', lw=1)
ax[1].text(2.42, .955, 'nominal 0.95', fontsize=7.5, va='bottom', ha='right')
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(labels, fontsize=7)
ax[1].set_xlim(-.6, 2.6)
ax[1].set_ylim(0, 1.08)
ax[1].set_ylabel('coverage of nominal 95% interval')
ax[1].set_title(f'(b) CV interval coverage ({c["reps"]} independent datasets)', fontsize=9)
for i, v in enumerate(vals):
    ax[1].text(i, v - .06, f'{v:.3f}', ha='center', fontsize=8.5,
               color='white', fontweight='bold')

png = args.output_dir / "split_theory_validation.png"
fig.savefig(png, dpi=160)
fig.savefig(args.output_dir / "split_theory_validation.pdf")
print(f"saved {png}")
print(f"gamma: measured_min={best['gamma']:.2f} theory={th:.4f} joseph={jo:.4f}")
print(f"coverage: naive={c['cov_naive']:.3f} nb={c['cov_nb']:.3f} "
      f"se_naive={c['se_naive']:.5f} se_nb={c['se_nb']:.5f}")
