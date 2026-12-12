"""Shared helpers for the notebooks. Each notebook calls init() FIRST, before importing from src."""
import os
import runpy
import sys
from pathlib import Path

import pandas as pd


def find_root():
    p = Path.cwd().resolve()
    for q in [p, *p.parents]:
        if (q / "src" / "config.py").exists():
            return q
    raise RuntimeError("Open this notebook from inside the repository folder (the one containing src/).")


def init(mode="real", nseeds=10):
    """mode: 'real' (final results) or 'synthetic' (fake data, testing only; kept in separate folders)."""
    assert mode in ("real", "synthetic"), "MODE must be 'real' or 'synthetic'"
    root = find_root()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    sfx = "" if mode == "real" else "_synthetic"
    want = {"PHISH_DATA": root / f"data{sfx}", "PHISH_RESULTS": root / f"results{sfx}",
            "PHISH_FIGS": root / f"figures{sfx}"}
    if "src.config" in sys.modules and str(sys.modules["src.config"].RESULTS) != str(want["PHISH_RESULTS"]):
        raise RuntimeError("This kernel already loaded the project with different settings. "
                           "Use Kernel > Restart, then run the first cell again.")
    for k, v in want.items():
        os.environ[k] = str(v)
    os.environ["PHISH_NSEEDS"] = str(nseeds)

    from src import config
    if not config.UCI_CSV.exists() or not config.PHIUSIIL_CSV.exists():
        script = "make_synthetic_data.py" if mode == "synthetic" else "download_data.py"
        print(f"[setup] data files missing -> running scripts/{script}")
        runpy.run_path(str(root / "scripts" / script), run_name="__main__")
    (config.RESULTS / "tables").mkdir(exist_ok=True)
    flag = "REAL DATA" if mode == "real" else "SYNTHETIC (FAKE) DATA - DO NOT REPORT THESE NUMBERS"
    print("=" * 70, f"\n MODE: {flag}\n seeds: {len(config.SEEDS)}   results -> {config.RESULTS}\n" + "=" * 70)
    if mode == "real" and len(config.SEEDS) < 10:
        print(" NOTE: fewer than 10 seeds. Fine for development; use 10 for the final run.")
    return config


def run_step(func, outputs, rerun=False, **kwargs):
    """Run an experiment unless its output files already exist (set RERUN=True to force)."""
    if not rerun and all(Path(o).exists() for o in outputs):
        print(f"[skip] results already exist for {getattr(func, '__module__', func)} (set RERUN = True to recompute)")
        return
    func(**kwargs)


def show_img(config, name):
    from IPython.display import Image, display
    display(Image(filename=str(config.FIGS / f"{name}.png")))


_ESC = [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")]


def _esc(s):
    for a, b in _ESC:
        s = s.replace(a, b)
    return s


def to_latex(df, caption, label, fmt="{:.3f}"):
    spec = "".join("r" if pd.api.types.is_numeric_dtype(df[c]) else "l" for c in df.columns)
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{_esc(caption)}}}", rf"\label{{{label}}}", r"\small",
           rf"\begin{{tabular}}{{{spec}}}", r"\hline",
           " & ".join(_esc(str(c)) for c in df.columns) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, float):
                if pd.isna(v):
                    cells.append("--")
                elif float(v).is_integer():
                    cells.append(f"{v:,.0f}")
                else:
                    cells.append(fmt.format(v))
            else:
                cells.append(_esc(str(v)))
        out.append(" & ".join(cells) + r" \\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def save_table(config, df, name, caption, label, fmt="{:.3f}"):
    """Saves results*/tables/<name>.csv and .tex, and returns the dataframe for display."""
    d = config.RESULTS / "tables"
    d.mkdir(exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    (d / f"{name}.tex").write_text(to_latex(df, caption, label, fmt))
    print(f"[saved] {d / (name + '.tex')}")
    return df


def seed_report(config):
    for f in ["selection.csv", "cascade_ops.csv", "evasion.csv", "compression.csv"]:
        p = config.RESULTS / f
        if p.exists():
            print(f"{f:20s} seeds in file: {pd.read_csv(p, usecols=['seed']).seed.nunique()}")
        else:
            print(f"{f:20s} MISSING")
