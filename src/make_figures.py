"""Step 10: build every figure from saved results (never by hand).  python -m src.make_figures"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.pareto import pareto_front

R, F = config.RESULTS, config.FIGS
SCHED = "main"

# IEEE two-column sizes (inches): one column = 3.4 wide, full page width = 7.0 wide
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2})
COL, FULL = (3.4, 2.4), (7.0, 2.5)


def _save(name):
    plt.tight_layout(); plt.savefig(F / f"{name}.png", dpi=300); plt.savefig(F / f"{name}.pdf"); plt.close()
    print("[figures] wrote", name)


def fig_selection():
    d = pd.read_csv(R / "selection.csv")
    d = d[(d.sel_schedule.isna()) | (d.sel_schedule == SCHED)]
    m = d.groupby(["method", "param"], dropna=False)[[f"cost_{SCHED}", "f1", "n_features"]].mean().reset_index()
    plt.figure(figsize=COL)
    for name, g in m.groupby("method"):
        f = pareto_front(g, f"cost_{SCHED}", "f1")
        plt.plot(f[f"cost_{SCHED}"], f.f1, marker="o", ms=3, label=name)
    plt.xscale("log"); plt.xlabel(f"Feature cost ({SCHED} schedule, log scale)"); plt.ylabel("Test F1 (phishing)")
    plt.legend(loc="lower right"); _save("fig_selection_pareto")


def fig_cascade_vs_selection():
    g = pd.read_csv(R / "cascade_grid.csv")
    g = g[(g.variant == "all") & (g.cost_schedule == SCHED)]
    c = g.groupby(["m1", "m2"])[["test_cost", "test_f1"]].mean().reset_index()
    s = pd.read_csv(R / "selection.csv")
    s = s[(s.sel_schedule.isna()) | (s.sel_schedule == SCHED)]
    sm = s.groupby(["method", "param"], dropna=False)[[f"cost_{SCHED}", "f1"]].mean().reset_index()
    sf = pareto_front(sm, f"cost_{SCHED}", "f1"); cf = pareto_front(c, "test_cost", "test_f1")
    plt.figure(figsize=COL)
    plt.scatter(c.test_cost, c.test_f1, s=6, alpha=.25, label="cascade configs")
    plt.plot(cf.test_cost, cf.test_f1, "o-", ms=3, label="cascade front")
    plt.plot(sf[f"cost_{SCHED}"], sf.f1, "s--", ms=3, label="best static selection front")
    plt.xscale("log"); plt.xlabel(f"Average cost per site ({SCHED} schedule, log scale)"); plt.ylabel("Test F1")
    plt.legend(loc="lower right"); _save("fig_cascade_vs_selection")


def fig_sensitivity():
    s = pd.read_csv(R / "summary_cascade.csv")
    s = s[(s.variant == "all") & (s.delta == 0.01)]
    plt.figure(figsize=COL)
    x = np.arange(len(s))
    plt.bar(x, s.cost_reduction_pct, yerr=[s.cost_reduction_pct - s.cr_ci_lo, s.cr_ci_hi - s.cost_reduction_pct], capsize=3)
    plt.xticks(x, s.cost_schedule); plt.xlabel("Cost schedule"); plt.ylabel("Cost reduction vs. all features (%)")
    _save("fig_schedule_sensitivity")


def fig_evasion():
    e = pd.read_csv(R / "evasion.csv")
    fig, ax = plt.subplots(1, 2, figsize=FULL, sharey=True)
    for a, tiers in zip(ax, ["0", "0+1"]):
        d = e[(e.attack_tiers == tiers) & (e.order == "informed")]
        for model, g in d.groupby("model"):
            m = g.groupby("K").recall.mean(); a.plot(m.index, m.values, marker="o", ms=3, label=model)
        a.set_title(f"Attacker controls tier(s) {tiers}"); a.set_xlabel("Number of features flipped (informed order)")
    ax[0].set_ylabel("Phishing recall"); ax[0].legend(); _save("fig_evasion")


def fig_compression():
    c = pd.read_csv(R / "compression.csv")
    m = c.groupby(["family", "model"])[["f1", "size_kb", "lat_us_median"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=FULL)
    for fam, g in m.groupby("family"):
        ax[0].scatter(g.size_kb, g.f1, label=fam); ax[1].scatter(g.lat_us_median, g.f1)
    ax[0].set_xscale("log"); ax[1].set_xscale("log")
    ax[0].set_xlabel("Model size (KB)"); ax[1].set_xlabel("Single-sample latency (us)"); ax[0].set_ylabel("Test F1")
    ax[0].legend(fontsize=5.5); _save("fig_compression")


if __name__ == "__main__":
    for fn in (fig_selection, fig_cascade_vs_selection, fig_sensitivity, fig_evasion, fig_compression):
        try:
            fn()
        except FileNotFoundError as e:
            print("[figures] skipped", fn.__name__, "- missing", e.filename)
