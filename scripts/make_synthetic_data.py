"""SYNTHETIC stand-in data so you can smoke-test the whole pipeline offline.
Never report results from this data. Usage:  PHISH_DATA=/tmp/syn python scripts/make_synthetic_data.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config


def main(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)                       # 1 = phishing
    cols = {}
    for i, c in enumerate(config.ALL_COLS):
        strength = 0.15 + 0.5 * ((i * 7) % 10) / 10   # varied signal strength per feature
        p_phish = np.array([0.55, 0.15, 0.30]) * (1 - strength) + np.array([0.9, 0.05, 0.05]) * strength
        p_legit = np.array([0.1, 0.1, 0.8]) * strength + np.array([0.35, 0.3, 0.35]) * (1 - strength)
        v = np.where(y == 1, rng.choice([-1, 0, 1], n, p=p_phish / p_phish.sum()),
                     rng.choice([-1, 0, 1], n, p=p_legit / p_legit.sum()))
        cols[c] = v
    df = pd.DataFrame(cols)
    df[config.TARGET] = np.where(y == 1, -1, 1)
    df = pd.concat([df, df.sample(500, random_state=1)])    # inject exact duplicates
    df.to_csv(config.UCI_CSV, index=False)

    legit_hosts = ["example.com", "python.org", "wikipedia.org", "github.com", "mozilla.org", "nytimes.com"]
    rows = []
    for k in range(4000):
        if rng.random() < 0.5:
            h = rng.choice(legit_hosts)
            url = f"https://{'www.' if rng.random() < .5 else ''}{h}/{'a' * rng.integers(1, 20)}"
            rows.append((url, h, 1))
        else:
            style = rng.integers(0, 4)
            h = f"{rng.integers(1,255)}.{rng.integers(1,255)}.1.{rng.integers(1,255)}" if style == 0 else \
                f"secure-login-{k}.{'a.b.' if style == 1 else ''}example{k % 50}.xyz"
            url = f"http://{h}/{'x' * rng.integers(20, 80)}{'@' if style == 2 else ''}"
            rows.append((url, h, 0))
    pd.DataFrame(rows, columns=["URL", "Domain", "label"]).to_csv(config.PHIUSIIL_CSV, index=False)
    print("synthetic data written to", config.DATA)


if __name__ == "__main__":
    main()
