"""Step 9: significance tests and confidence intervals.  python -m src.stats"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config
from src.metrics import bootstrap_ci

R = config.RESULTS


def baselines():
    f = pd.read_csv(R / "baselines_folds.csv")
    mean = f.groupby("model").f1.mean()
    best = mean.idxmax()
    rows = []
    for m in mean.index:
        if m == best:
            continue
        a = f[f.model == best].sort_values("fold").f1.to_numpy()
        b = f[f.model == m].sort_values("fold").f1.to_numpy()
        try:
            p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
        except ValueError:
            p = 1.0
        rows.append({"best_model": best, "vs": m, "f1_best": a.mean(), "f1_other": b.mean(), "wilcoxon_p": p})
    pd.DataFrame(rows).to_csv(R / "stats_baselines.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())


def cascade():
    o = pd.read_csv(R / "cascade_ops.csv")
    rows = []
    for (v, cs, d), g in o.groupby(["variant", "cost_schedule", "delta"]):
        g = g.sort_values("seed")
        red, lo, hi = bootstrap_ci(g.cost_reduction_pct)
        df1 = g.test_f1.to_numpy() - g.full_test_f1.to_numpy()
        try:
            p = wilcoxon(g.test_f1, g.full_test_f1).pvalue if np.any(df1 != 0) else 1.0
        except ValueError:
            p = 1.0
        rows.append({"variant": v, "cost_schedule": cs, "delta": d, "n_seeds": len(g),
                     "cost_reduction_pct": red, "cr_ci_lo": lo, "cr_ci_hi": hi,
                     "d_f1_mean": df1.mean(), "d_f1_ci_lo": bootstrap_ci(df1)[1],
                     "d_f1_ci_hi": bootstrap_ci(df1)[2], "wilcoxon_p_f1": p,
                     "test_recall": g.test_recall.mean(), "full_recall": g.full_test_recall.mean(),
                     "test_fpr": g.test_fpr.mean(), "full_fpr": g.full_test_fpr.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(R / "summary_cascade.csv", index=False)
    print(out[(out.delta == 0.01) & (out.variant == "all")].round(3).to_string())


if __name__ == "__main__":
    baselines()
    cascade()
