"""Step 6: robustness of cheap features to feature-space evasion.  python -m src.evasion

Threat model (deliberately simple, state it as such in the paper): an attacker who controls the
phishing page can push chosen features of phishing samples to the value most common among legitimate
training samples. Only attackable tiers are modified; legitimate rows are untouched.
  - attack_tiers = [0]    : the attacker can only tamper with URL-string features
  - attack_tiers = [0, 1] : URL features + page-content features
  - order = "informed"    : attacker flips the most important features first (model-aware)
  - order = "random"      : random feature order (mean of 3 permutations)
Compares: stage-1-only (cheapest detector), full all-feature model, and the cascade (operating
point chosen on clean validation data, then NOT re-tuned under attack).
"""
import numpy as np
import pandas as pd

from src import config, costs
from src.cascade import fit_stages, pick_op, route, grid, stage_probs, DELTAS
from src.data import load_uci, split
from src.metrics import score_binary

SCHED, DELTA = "main", 0.01


def main():
    X, y = load_uci()
    rows = []
    scols = costs.stage_columns(None)
    sc = np.array([costs.set_cost(c, SCHED) for c in scols])
    for seed in config.SEEDS:
        Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed)
        stages = fit_stages(Xtr, ytr, scols, seed)
        Pva = stage_probs(stages, Xva)
        gv = grid(Pva, yva, sc)
        ref = score_binary(yva, (Pva[:, 2] >= .5).astype(int))["f1"]
        i = pick_op(gv, ref, DELTA)
        m1, m2 = gv.m1[i], gv.m2[i]
        imp = pd.Series(stages[2].rf.feature_importances_, index=stages[2].cols)
        legit_val = {c: int(Xtr.loc[ytr == 0, c].mode()[0]) for c in config.ALL_COLS}
        rng = np.random.default_rng(seed)

        for tiers in ([0], [0, 1]):
            attackable = [c for t in tiers for c in config.TIERS[t]]
            orders = [("informed", 0, list(imp[attackable].sort_values(ascending=False).index))]
            orders += [("random", j, list(rng.permutation(attackable))) for j in range(3)]
            for oname, oid, order in orders:
                for K in range(len(order) + 1):
                    Xa = Xte.copy()
                    phish = (yte == 1)
                    for c in order[:K]:
                        Xa.loc[phish, c] = legit_val[c]
                    P = stage_probs(stages, Xa)
                    preds = {
                        "stage1_only": (P[:, 0] >= .5).astype(int),
                        "full_model": (P[:, 2] >= .5).astype(int),
                    }
                    pc, st = route(P, m1, m2)
                    preds["cascade"] = pc
                    for name, pr in preds.items():
                        cost = float(sc[st].mean()) if name == "cascade" else \
                            float(sc[0] if name == "stage1_only" else sc[2])
                        rows.append({"seed": seed, "attack_tiers": "+".join(map(str, tiers)),
                                     "order": oname, "perm": oid, "K": K, "model": name,
                                     "cost": cost, **score_binary(yte, pr)})
        print(f"[evasion] seed {seed} done")
    pd.DataFrame(rows).to_csv(config.RESULTS / "evasion.csv", index=False)


if __name__ == "__main__":
    main()
