"""Step 5 (small ablation): model compression.  python -m src.compress

Teacher = 300-tree random forest. Students are trained on the teacher's OUT-OF-BAG probabilities
(distillation) and compared with same-size students trained on hard labels (the fair control).
All models use all 30 features; size = joblib bytes, latency = single-sample, single-thread.
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src import config
from src.data import load_uci, split
from src.metrics import score_binary
from src.models import latency_us, model_size_kb


def main():
    X, y = load_uci()
    rows = []
    for seed in config.SEEDS:
        Xtr, ytr, Xva, yva, Xte, yte = split(X, y, seed)
        A, T = Xtr.to_numpy(float), Xte.to_numpy(float)

        def record(family, name, model, predict, t_fit):
            pred = predict(T)
            rows.append({"seed": seed, "family": family, "model": name, "fit_s": t_fit,
                         "size_kb": model_size_kb(model),
                         "lat_us_median": latency_us(predict, T)[0],
                         **score_binary(yte, pred)})

        t0 = time.perf_counter()
        teacher = RandomForestClassifier(300, oob_score=True, n_jobs=1, random_state=seed).fit(A, ytr)
        record("teacher", "rf_300_full", teacher, teacher.predict, time.perf_counter() - t0)

        for n_trees, depth in [(100, None), (50, 12), (25, 8), (10, 6), (5, 4)]:
            t0 = time.perf_counter()
            m = RandomForestClassifier(n_trees, max_depth=depth, n_jobs=1, random_state=seed).fit(A, ytr)
            record("smaller_rf", f"rf_{n_trees}_d{depth}", m, m.predict, time.perf_counter() - t0)

        soft = teacher.oob_decision_function_[:, 1]
        soft = np.where(np.isnan(soft), ytr, soft)
        for d in (3, 5, 8, 12):
            t0 = time.perf_counter()
            hard = DecisionTreeClassifier(max_depth=d, random_state=seed).fit(A, ytr)
            record("tree_hard", f"tree_d{d}_hard", hard, hard.predict, time.perf_counter() - t0)
            t0 = time.perf_counter()
            dist = DecisionTreeRegressor(max_depth=d, random_state=seed).fit(A, soft)
            record("tree_distilled", f"tree_d{d}_distilled", dist,
                   lambda Z, m=dist: (m.predict(Z) >= .5).astype(int), time.perf_counter() - t0)

        logit = np.log(np.clip(soft, .02, .98) / (1 - np.clip(soft, .02, .98)))
        for hid in [(16, 8), (8,)]:
            t0 = time.perf_counter()
            h = MLPClassifier(hidden_layer_sizes=hid, max_iter=1000, early_stopping=True, random_state=seed).fit(A, ytr)
            record("mlp_hard", f"mlp_{hid}_hard", h, h.predict, time.perf_counter() - t0)
            t0 = time.perf_counter()
            d_ = MLPRegressor(hidden_layer_sizes=hid, max_iter=1000, early_stopping=True, random_state=seed).fit(A, logit)
            record("mlp_distilled", f"mlp_{hid}_distilled", d_,
                   lambda Z, m=d_: (m.predict(Z) >= 0).astype(int), time.perf_counter() - t0)
        print(f"[compress] seed {seed} done")
    pd.DataFrame(rows).to_csv(config.RESULTS / "compression.csv", index=False)


if __name__ == "__main__":
    main()
