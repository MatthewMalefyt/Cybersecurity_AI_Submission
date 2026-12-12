import pandas as pd


def pareto_front(df, cost_col, perf_col):
    """Non-dominated points: minimise cost, maximise performance."""
    d = df.sort_values([cost_col, perf_col], ascending=[True, False])
    best, keep = -float("inf"), []
    for i, r in d.iterrows():
        if r[perf_col] > best + 1e-12:
            keep.append(i)
            best = r[perf_col]
    return d.loc[keep]
