"""Step 3: cost-aware feature selection.  python -m src.selection

Every selected subset is evaluated with the SAME downstream model (random forest, 100 trees),
so differences come from the feature sets only. Selection uses the training split only.
Output: results/selection.csv (one row per seed x method x parameter x selection-schedule).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src import config, costs
from src.data import load_uci, split
from src.metrics import score_binary
from src.models import sparse_logreg

COLS = config.ALL_COLS
CS = np.logspace(-2.5, 3.5, 24)
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24, 27, 30]


def _names(idx):
    return [COLS[i] for i in idx]


def l1_sets(Xtr, ytr, weights=None, l1_ratio=1.0):
    A = Xtr[COLS].to_numpy(float)
    if weights is not None:
        A = A / weights                   # penalty on original scale becomes cost_j * |w_j|
    for C in CS:
        m = sparse_logreg(C, l1_ratio).fit(A, ytr)
        idx = np.flatnonzero(m.coef_[0] != 0)
        if len(idx):
            yield C, _names(idx)


def topk_sets(order, ks=KS):
    for k in ks:
        yield k, _names(order[:k])


def rfe_sets(Xtr, ytr):
    A = Xtr[COLS].to_numpy(float)
    for k in KS:
        sel = RFE(LogisticRegression(max_iter=2000), n_features_to_select=k).fit(A, ytr)
        yield k, _names(np.flatnonzero(sel.support_))


def greedy_ratio_sets(Xtr, ytr, schedule, seed):
    """Forward selection by (validation F1 gain) / (marginal cost). Baseline cost-aware method."""
    Xa, Xb, ya, yb = train_test_split(Xtr, ytr, test_size=0.3, stratify=ytr, random_state=seed)
    chosen, remaining, cur = [], list(COLS), 0.0
    while remaining:
        best, best_ratio, best_f1 = None, -np.inf, cur
        for f in remaining:
            cols = chosen + [f]
            t = DecisionTreeClassifier(max_depth=8, random_state=seed).fit(Xa[cols], ya)
            f1 = score_binary(yb, t.predict(Xb[cols]))["f1"]
            marg = max(costs.set_cost(cols, schedule) - costs.set_cost(chosen, schedule), 1e-9)
            ratio = (f1 - cur + 1e-6) / marg
            if ratio > best_ratio:
                best, best_ratio, best_f1 = f, ratio, f1
        chosen.append(best); remaining.remove(best); cur = best_f1
        yield len(chosen), list(chosen)


def main():
    X, y = load_uci()
    rows = []
    for seed in config.SEEDS:
        Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed)
        cache = {}

        def evaluate(cols):
            key = tuple(sorted(cols))
            if key not in cache:
                rf = RandomForestClassifier(100, n_jobs=-1, random_state=seed).fit(Xtr[cols], ytr)
                p = rf.predict_proba(Xte[cols])[:, 1]
                cache[key] = score_binary(yte, (p >= .5).astype(int), p)
            return cache[key]

        def record(method, param, cols, sel_sched=""):
            r = evaluate(cols)
            row = {"seed": seed, "method": method, "param": param, "sel_schedule": sel_sched,
                   "n_features": len(cols), "cols": "|".join(cols), **r}
            for s in costs.SCHEDULES:
                row[f"cost_{s}"] = costs.set_cost(cols, s)
            rows.append(row)

        # schedule-independent methods
        for C, cols in l1_sets(Xtr, ytr):
            record("l1", C, cols)
        for C, cols in l1_sets(Xtr, ytr, l1_ratio=0.5):
            record("elastic_net", C, cols)
        rf0 = RandomForestClassifier(200, n_jobs=-1, random_state=seed).fit(Xtr[COLS], ytr)
        for k, cols in topk_sets(np.argsort(-rf0.feature_importances_)):
            record("tree_importance", k, cols)
        mi = mutual_info_classif(Xtr[COLS], ytr, discrete_features=True, random_state=seed)
        for k, cols in topk_sets(np.argsort(-mi)):
            record("mutual_info", k, cols)
        for k, cols in rfe_sets(Xtr, ytr):
            record("rfe", k, cols)
        # schedule-dependent (cost-aware) methods
        for s in costs.SCHEDULES:
            w = costs.amortized_costs(COLS, s)
            for C, cols in l1_sets(Xtr, ytr, weights=w):
                record("cost_weighted_l1", C, cols, s)
            for k, cols in greedy_ratio_sets(Xtr, ytr, s, seed):
                record("greedy_gain_per_cost", k, cols, s)
        record("all_features", 30, COLS)
        print(f"[selection] seed {seed} done ({len(rows)} rows)")
    pd.DataFrame(rows).to_csv(config.RESULTS / "selection.csv", index=False)


if __name__ == "__main__":
    main()
