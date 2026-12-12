"""Step 2: all-features baselines, 10-fold stratified CV.  python -m src.baselines"""
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data import load_uci
from src.metrics import score_binary
from src.models import latency_us

MODELS = {
    "logreg_l2": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "linear_svm": make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=10000)),
    "rbf_svm": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf")),
    "tree_d5": DecisionTreeClassifier(max_depth=5, random_state=0),
    "rf": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
    "gboost": GradientBoostingClassifier(random_state=0),
    "mlp": make_pipeline(StandardScaler(), MLPClassifier((32, 16), max_iter=500,
                                                         early_stopping=True, random_state=0)),
}


def get_score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def main():
    X, y = load_uci()
    Xn = X.to_numpy(dtype=float)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=config.SEEDS[0])
    rows = []
    for name, proto in MODELS.items():
        for fold, (tr, te) in enumerate(skf.split(Xn, y)):
            m = clone(proto)
            t0 = time.perf_counter(); m.fit(Xn[tr], y[tr]); fit_s = time.perf_counter() - t0
            pred = m.predict(Xn[te])
            r = score_binary(y[te], pred, get_score(m, Xn[te]))
            if fold == 0:
                if "n_jobs" in m.get_params():
                    m.set_params(n_jobs=1)          # single-thread latency (thread overhead would inflate RF)
                lat_med, lat_p95 = latency_us(m.predict, Xn[te])
            rows.append({"model": name, "fold": fold, "fit_s": fit_s,
                         "lat_us_median": lat_med, "lat_us_p95": lat_p95, **r})
        print("[baselines]", name, "done")
    folds = pd.DataFrame(rows)
    folds.to_csv(config.RESULTS / "baselines_folds.csv", index=False)
    summ = folds.groupby("model").agg(["mean", "std"]).drop(columns="fold")
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.reset_index().to_csv(config.RESULTS / "baselines.csv", index=False)
    print(summ[["f1_mean", "f1_std", "fpr_mean", "auc_mean"]].round(4))


if __name__ == "__main__":
    main()
