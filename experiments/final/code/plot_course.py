"""Render the course figure and its numerical TeX inputs from the locked result files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import COURSE, read

LABELS = {"mean": "Training mean", "median": "Training median", "ridge": "Ridge",
          "lasso": "Lasso", "mlp_expanded": "Expanded MLP"}
COLOR = {"ridge": "#21587e", "lasso": "#ad6127", "mlp_expanded": "#157260"}


def figure(test, comparisons, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.35), gridspec_kw={"width_ratios": [1.35, 1]},
                               layout="constrained")
    a.plot([2.85,8.15], [2.85,8.15], ls="--", color="#888", lw=.8)
    rng = np.random.default_rng(4217)
    jitter = rng.uniform(-.04, .04, len(test))
    for k, name in enumerate(COLOR):
        offset = .17*(k-1)
        a.scatter(test.quality + offset + jitter, test[name], s=5, alpha=.22, color=COLOR[name],
                  edgecolors="none", rasterized=True)
        median = test.groupby("quality")[name].median()
        a.plot(median.index + offset, median, linestyle="none", marker="_", ms=9, mew=1.8,
               label=LABELS[name], color=COLOR[name])
    a.set(xticks=sorted(test.quality.unique()), xlabel="Observed grade", ylabel="Raw predicted score")
    a.set_title("(a)  Held-out predictions", loc="left", fontsize=10, weight="bold")
    a.legend(frameon=False, loc="upper left", fontsize=7)
    b.axvline(0, ls="--", color="#656565", lw=1)
    primary = comparisons[comparisons.metric == "continuous"].set_index("comparison")
    for row, (model, label) in enumerate([("ridge","Ridge"),("lasso","Lasso")]):
        v = primary.loc["mlp_expanded-"+model]
        b.plot([v.ci_lo, v.ci_hi], [row,row], lw=2.5, color=COLOR[model], solid_capstyle="round")
        b.plot(v.delta,row, marker="o", ms=5.5, color=COLOR[model])
    lower = min(0, primary.ci_lo.min())
    upper = max(0, primary.ci_hi.max())
    padding = .18*max(upper-lower,.01)
    b.set(xlim=(lower-padding, upper+padding), yticks=[0,1], yticklabels=[f"MLP − {m}\n(p = {primary.loc['mlp_expanded-'+m,'p']:.3f})" for m in ("ridge","lasso")],
          ylim=(1.65,-.65), xlabel="Difference in continuous MAE (points)")
    b.set_title("(b)  Paired MAE differences", loc="left", fontsize=10, weight="bold")
    b.xaxis.set_major_locator(plt.MaxNLocator(4)); b.grid(axis="x", color="#ddd", lw=.5)
    fig.savefig(output/"test_figure.pdf",dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    test = read(COURSE/"test_scored.csv")
    table = read(COURSE/"results.csv")
    contrasts = read(COURSE/"contrasts.csv")
    figure(test, contrasts, args.output)
    fmt=lambda x: f"{x:.4f}"
    rows = ['\\begin{tabular}{@{}lrrrr@{}}\\toprule\n &\\multicolumn{2}{c}{Development MAE}&\\multicolumn{2}{c}{Test MAE}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nModel & Raw (primary) & Rounded & Raw (primary) & Rounded\\\\\\midrule']
    for r in table.itertuples():
        vals = [r.dev_continuous, r.dev_rounded, r.test_continuous, r.test_rounded]
        rows.append(LABELS[r.model] + " & " + " & ".join(map(fmt, vals)) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (args.output/"table_rows.tex").write_text("\n".join(rows)+"\n")
    lines = []
    for m in ["ridge","lasso"]:
        c=contrasts[(contrasts.metric=="continuous") & (contrasts.comparison=="mlp_expanded-"+m)].iloc[0]
        lines.append(rf"\newcommand{{\{m}Stats}}{{\({c.delta:+.4f}\) (95\% CI \([{c.ci_lo:+.4f},{c.ci_hi:+.4f}]\), "
                     + rf"\(p={c.p:.4f}\), Holm \(p={c.p_holm:.4f}\))}}")
    for row in table.itertuples():
        if row.model in ["ridge","lasso","mlp_expanded"]:
            key="mlp" if row.model=="mlp_expanded" else row.model
            lines.append(rf"\newcommand{{\{key}MAE}}{{{row.test_continuous:.4f}}}")
    nmid=int(test.quality.isin([5,6]).sum())
    counts=test.quality.value_counts()
    lines.append(rf"\newcommand{{\middleCount}}{{{nmid}}}")
    lines.append(rf"\newcommand{{\lowCount}}{{{int(counts.get(3,0))}}}")
    lines.append(rf"\newcommand{{\highCount}}{{{int(counts.get(8,0))}}}")
    (args.output/"numbers.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
