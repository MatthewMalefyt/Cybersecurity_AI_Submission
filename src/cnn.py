"""Step 8 (OPTIONAL, cut first): URL-only character CNN on PhiUSIIL.  python -m src.cnn

Compares global max pooling vs. average pooling vs. flatten, and a char-n-gram TF-IDF + logistic
regression baseline. Split is grouped by domain so a domain never appears in both train and test.
Requires: pip install torch.  (Written for clarity; not executed in the environment that produced
this repo, so run a 1-epoch smoke test first:  python -m src.cnn --epochs 1 --n 5000)
"""
import argparse
import time
import numpy as np
import pandas as pd

from src import config
from src.data import load_phiusiil
from src.metrics import score_binary


def encode(urls, L):
    out = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        b = u.encode("ascii", "ignore")[:L]
        out[i, :len(b)] = np.frombuffer(b, dtype=np.uint8).astype(np.int64) % 128 + 1   # 0 = padding
    return out


def build(torch, pool, L, filters, dropout, emb=32):
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(130, emb, padding_idx=0)
            self.conv = nn.Conv1d(emb, filters, kernel_size=5, padding=2)
            self.drop = nn.Dropout(dropout)
            self.fc1 = nn.Linear(filters * (L if pool == "flatten" else 1), 64)
            self.out = nn.Linear(64, 1)

        def forward(self, x):
            h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
            if pool == "max":
                h = h.max(dim=2).values
            elif pool == "avg":
                h = h.mean(dim=2)
            else:
                h = h.flatten(1)
            return self.out(self.drop(torch.relu(self.fc1(h)))).squeeze(1)

    return Net()


def main(n, epochs, L_list, filter_list, dropout_list):
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit

    phi = load_phiusiil()
    if n and n < len(phi):
        phi = phi.sample(n, random_state=0).reset_index(drop=True)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(phi, phi.y, groups=phi.Domain))
    y = phi.y.to_numpy(); rows = []

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=100000, sublinear_tf=True)
    A = vec.fit_transform(phi.URL.iloc[tr]); B = vec.transform(phi.URL.iloc[te])
    lr = LogisticRegression(max_iter=1000).fit(A, y[tr]); p = lr.predict_proba(B)[:, 1]
    rows.append({"model": "tfidf_char_ngram_logreg", "params": lr.coef_.size, **score_binary(y[te], (p >= .5).astype(int), p)})

    for L in L_list:
        Xall = torch.tensor(encode(phi.URL.tolist(), L)); yall = torch.tensor(y, dtype=torch.float32)
        for pool in ("max", "avg", "flatten"):
            for filters in filter_list:
                for dp in dropout_list:
                    torch.manual_seed(0)
                    net = build(torch, pool, L, filters, dp)
                    opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = torch.nn.BCEWithLogitsLoss()
                    t0 = time.perf_counter()
                    for _ in range(epochs):
                        net.train(); perm = torch.randperm(len(tr))
                        for i in range(0, len(tr), 256):
                            b = torch.tensor(tr)[perm[i:i + 256]]
                            opt.zero_grad(); lossf(net(Xall[b]), yall[b]).backward(); opt.step()
                    fit_s = time.perf_counter() - t0
                    net.eval()
                    with torch.no_grad():
                        p = torch.sigmoid(net(Xall[torch.tensor(te)])).numpy()
                        one = Xall[torch.tensor(te[:1])]; ts = []
                        for _ in range(200):
                            t1 = time.perf_counter(); net(one); ts.append((time.perf_counter() - t1) * 1e6)
                    rows.append({"model": f"cnn_{pool}", "L": L, "filters": filters, "dropout": dp,
                                 "params": sum(q.numel() for q in net.parameters()),
                                 "lat_us_median": float(np.median(ts)), "fit_s": fit_s,
                                 **score_binary(y[te], (p >= .5).astype(int), p)})
                    print("[cnn]", rows[-1]["model"], L, filters, dp, round(rows[-1]["f1"], 4))
    pd.DataFrame(rows).to_csv(config.RESULTS / "cnn.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lengths", type=int, nargs="+", default=[100, 200])
    ap.add_argument("--filters", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--dropout", type=float, nargs="+", default=[0.2])
    a = ap.parse_args()
    main(a.n, a.epochs, a.lengths, a.filters, a.dropout)
