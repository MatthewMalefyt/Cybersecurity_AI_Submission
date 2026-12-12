"""Small helpers shared by several experiments."""
import io
import time
import numpy as np
import sklearn
import joblib
from sklearn.linear_model import LogisticRegression

_NEW = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)


def sparse_logreg(C, l1_ratio=1.0, solver=None):
    """L1 (l1_ratio=1) or elastic-net logistic regression, across sklearn versions."""
    solver = solver or ("liblinear" if l1_ratio == 1.0 else "saga")
    if _NEW:
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=3000, tol=1e-3)
    pen = "l1" if l1_ratio == 1.0 else "elasticnet"
    kw = {} if l1_ratio == 1.0 else {"l1_ratio": l1_ratio}
    return LogisticRegression(C=C, penalty=pen, solver=solver, max_iter=3000, tol=1e-3, **kw)


def model_size_kb(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes / 1024


def latency_us(predict_fn, X, n=200):
    """Median / p95 single-sample latency in microseconds. X: 2-D numpy array."""
    X = np.asarray(X)
    idx = np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)
    for i in idx[:10]:
        predict_fn(X[i:i + 1])           # warm-up
    t = []
    for i in idx:
        t0 = time.perf_counter()
        predict_fn(X[i:i + 1])
        t.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(t)), float(np.percentile(t, 95))
