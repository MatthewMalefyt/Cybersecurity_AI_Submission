"""Step 4: three-stage confidence-gated cascade.  python -m src.cascade

Stage 1 = Tier-0 features, stage 2 = Tier 0+1, stage 3 = all features. A site is decided at the
first stage whose calibrated phishing probability is at least `margin` away from 0.5; otherwise
it escalates (and pays for the next tier's features). Margins are chosen on the VALIDATION split
only; test metrics are reported at those margins.

Variants: "all" (no feature selection) and "cwl1:<schedule>" (cost-weighted-L1 selection under
that schedule, then the cascade is built on the surviving features). Every variant is costed
under EVERY schedule, which gives the cost-schedule sensitivity analysis.

Outputs: cascade_grid.csv, cascade_ops.csv, cascade_refs.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config, costs
from src.data import load_uci, split
from src.metrics import score_binary
from src.models import sparse_logreg

MARGINS = np.round(np.arange(0.0, 0.5001, 0.025), 3)
DELTAS = [0.002, 0.005, 0.01, 0.02]      # allowed validation-F1 drop vs the full model


def _logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Stage:
    """Random forest + Platt calibration fitted on out-of-fold training probabilities."""

    def __init__(self, cols, seed):
        self.cols, self.seed = list(cols), seed

    def fit(self, X, y):
        self.prior = float(np.mean(y))
        if not self.cols:
            return self
        rf = RandomForestClassifier(100, n_jobs=-1, random_state=self.seed)
        oof = cross_val_predict(rf, X[self.cols], y, method="predict_proba",
                                cv=StratifiedKFold(5, shuffle=True, random_state=self.seed))[:, 1]
        self.cal = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof), y)
        self.rf = rf.fit(X[self.cols], y)
        return self

    def proba(self, X):
        if not self.cols:
            return np.full(len(X), self.prior)
        return self.cal.predict_proba(_logit(self.rf.predict_proba(X[self.cols])[:, 1]))[:, 1]


def fit_stages(Xtr, ytr, stage_cols, seed):
    return [Stage(c, seed).fit(Xtr, ytr) for c in stage_cols]


def stage_probs(stages, X):
    return np.column_stack([s.proba(X) for s in stages])


def route(P, m1, m2):
    """Returns (prediction, stage index that decided each sample)."""
    n = len(P)
    stage = np.full(n, 2)
    d1 = np.abs(P[:, 0] - .5) >= m1
    d2 = (~d1) & (np.abs(P[:, 1] - .5) >= m2)
    stage[d2], stage[d1] = 1, 0
    return (P[np.arange(n), stage] >= .5).astype(int), stage


def grid(P, y, stage_cost):
    out = []
    for m1 in MARGINS:
        for m2 in MARGINS:
            pred, st = route(P, m1, m2)
            r = score_binary(y, pred)
            out.append({"m1": m1, "m2": m2, "cost": float(stage_cost[st].mean()),
                        "reach2": float((st >= 1).mean()), "reach3": float((st == 2).mean()), **r})
    return pd.DataFrame(out)


def pick_op(val_grid, ref_f1, delta):
    ok = val_grid[val_grid.f1 >= ref_f1 - delta]
    if ok.empty:
        return val_grid.sort_values("f1", ascending=False).index[0]
    return ok.sort_values(["cost", "f1"], ascending=[True, False]).index[0]


def cwl1_selection(Xtr, ytr, schedule, C):
    A = Xtr[config.ALL_COLS].to_numpy(float) / costs.amortized_costs(config.ALL_COLS, schedule)
    m = sparse_logreg(C).fit(A, ytr)
    return {config.ALL_COLS[i] for i in np.flatnonzero(m.coef_[0] != 0)}


def main(cwl1_C):
    X, y = load_uci()
    grids, ops, refs = [], [], []
    for seed in config.SEEDS:
        Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed)
        variants = {"all": None}
        for s in costs.SCHEDULES:
            variants[f"cwl1:{s}"] = cwl1_selection(Xtr, ytr, s, cwl1_C)
        for vname, selected in variants.items():
            scols = costs.stage_columns(selected)
            stages = fit_stages(Xtr, ytr, scols, seed)
            Pva, Pte = stage_probs(stages, Xva), stage_probs(stages, Xte)
            for cs in costs.SCHEDULES:
                sc = np.array([costs.set_cost(c, cs) for c in scols])
                gv, gt = grid(Pva, yva, sc), grid(Pte, yte, sc)
                g = gt.add_prefix("test_").join(gv.add_prefix("val_"))
                g.insert(0, "seed", seed); g.insert(1, "variant", vname); g.insert(2, "cost_schedule", cs)
                g["m1"], g["m2"] = gt.m1, gt.m2
                grids.append(g.drop(columns=["test_m1", "test_m2", "val_m1", "val_m2"]))
                ref_val = score_binary(yva, (Pva[:, 2] >= .5).astype(int))["f1"]
                for k, name in enumerate(["stage1_only", "stage2_only", "full_stage3"]):
                    refs.append({"seed": seed, "variant": vname, "cost_schedule": cs, "ref": name,
                                 "cost": sc[k], "n_features": len(scols[k]),
                                 **score_binary(yte, (Pte[:, k] >= .5).astype(int), Pte[:, k])})
                for d in DELTAS:
                    i = pick_op(gv, ref_val, d)
                    ops.append({"seed": seed, "variant": vname, "cost_schedule": cs, "delta": d,
                                "m1": gt.m1[i], "m2": gt.m2[i], "full_cost": sc[2],
                                "cost_reduction_pct": 100 * (1 - gt.cost[i] / sc[2]) if sc[2] else 0.0,
                                **{f"test_{k}": v for k, v in gt.loc[i].items() if k not in ("m1", "m2")},
                                "full_test_f1": refs[-1]["f1"], "full_test_fpr": refs[-1]["fpr"],
                                "full_test_recall": refs[-1]["recall"]})
        print(f"[cascade] seed {seed} done")
    pd.concat(grids).to_csv(config.RESULTS / "cascade_grid.csv", index=False)
    pd.DataFrame(ops).to_csv(config.RESULTS / "cascade_ops.csv", index=False)
    pd.DataFrame(refs).to_csv(config.RESULTS / "cascade_refs.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwl1-C", type=float, default=0.1, help="L1 strength for the cwl1 variants")
    main(ap.parse_args().cwl1_C)
