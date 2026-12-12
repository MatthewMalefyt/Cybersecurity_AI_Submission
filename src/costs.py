"""Feature-cost model.

cost(feature set) = sum over tiers used of [ fixed[t] + per[t] * (#features used in tier t) ]
 - fixed[t]: paid once if ANY feature of tier t is used (e.g. fetching the page)
 - per[t]  : marginal cost per extra feature of that tier
Units are arbitrary but consistent within a schedule. A "measured" schedule (in
microseconds) is added automatically if results/measured_costs.json exists.
"""
import json
import numpy as np
from src import config

SCHEDULES = {
    "main":  {"fixed": (0, 100, 0),  "per": (1, 5, 100)},
    "mild":  {"fixed": (0, 20, 0),   "per": (1, 2, 10)},
    "steep": {"fixed": (0, 200, 0),  "per": (1, 10, 1000)},
    "flat":  {"fixed": (0, 0, 0),    "per": (1, 1, 1)},   # control: cost == #features
}
_measured = config.RESULTS / "measured_costs.json"
if _measured.exists():
    SCHEDULES["measured"] = json.loads(_measured.read_text())

TIER_OF = {c: t for t, cols in config.TIERS.items() for c in cols}


def set_cost(cols, schedule):
    s = SCHEDULES[schedule]
    total = 0.0
    for t in (0, 1, 2):
        n = sum(1 for c in cols if TIER_OF[c] == t)
        if n:
            total += s["fixed"][t] + s["per"][t] * n
    return float(total)


def amortized_costs(cols, schedule, normalize=True):
    """Per-feature cost vector (fixed cost spread over the tier) for cost-weighted L1.
    normalize=True divides by the mean so one value of C means a similar amount of
    regularization under every schedule (relative costs are unchanged)."""
    s = SCHEDULES[schedule]
    out = []
    for c in cols:
        t = TIER_OF[c]
        out.append(s["per"][t] + s["fixed"][t] / len(config.TIERS[t]))
    out = np.asarray(out, dtype=float)
    return out / out.mean() if normalize else out


def stage_columns(selected=None):
    """Cumulative column lists for stage 0 (T0), stage 1 (T0+T1), stage 2 (all)."""
    cols, out = [], []
    for t in (0, 1, 2):
        cols = cols + config.TIERS[t]
        out.append([c for c in cols if selected is None or c in selected])
    return out
