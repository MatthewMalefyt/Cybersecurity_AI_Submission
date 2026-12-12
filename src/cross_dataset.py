"""Step 7: cross-dataset test + measured Tier-0 cost.  python -m src.cross_dataset

Trains on UCI Tier-0 features, tests on PhiUSIIL URLs whose Tier-0 features are computed from the
raw URL string (src/url_features.py). Also times the extractor and writes results/measured_costs.json.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src import config
from src.data import load_phiusiil, load_uci
from src.metrics import score_binary
from src.url_features import TIER0, extract_batch, time_extraction_us

N_SAMPLE = 60000


def rf():
    return RandomForestClassifier(200, n_jobs=-1, random_state=0)


def main():
    Xu, yu = load_uci()
    phi = load_phiusiil()
    if len(phi) > N_SAMPLE:
        _, phi = train_test_split(phi, test_size=N_SAMPLE, stratify=phi.y, random_state=0)
        phi = phi.reset_index(drop=True)
    Xp = pd.DataFrame(extract_batch(phi.URL.tolist()), columns=TIER0).astype(np.int8)
    yp = phi.y.to_numpy()
    rows = []

    m = rf().fit(Xu[TIER0], yu)
    p = m.predict_proba(Xp[TIER0])[:, 1]
    rows.append({"setting": "train UCI -> test PhiUSIIL (Tier 0)", "n_train": len(Xu), "n_test": len(Xp),
                 **score_binary(yp, (p >= .5).astype(int), p)})

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    tr, te = next(gss.split(Xp, yp, groups=phi.Domain))
    m = rf().fit(Xp.iloc[tr], yp[tr])
    p = m.predict_proba(Xp.iloc[te])[:, 1]
    rows.append({"setting": "PhiUSIIL -> PhiUSIIL, domain-grouped split (Tier 0)", "n_train": len(tr),
                 "n_test": len(te), **score_binary(yp[te], (p >= .5).astype(int), p)})

    m = rf().fit(Xp[TIER0], yp)
    p = m.predict_proba(Xu[TIER0])[:, 1]
    rows.append({"setting": "train PhiUSIIL -> test UCI (Tier 0)", "n_train": len(Xp), "n_test": len(Xu),
                 **score_binary(yu, (p >= .5).astype(int), p)})
    pd.DataFrame(rows).to_csv(config.RESULTS / "cross_dataset.csv", index=False)
    print(pd.DataFrame(rows)[["setting", "f1", "recall", "fpr", "auc"]].round(3).to_string())

    us = time_extraction_us(phi.URL.tolist()[:5000])
    print(f"[measured] Tier-0 extraction: {us:.1f} us per URL ({us/len(TIER0):.2f} us per feature)")
    (config.RESULTS / "tier0_timing.json").write_text(json.dumps({"us_per_url": us}))


if __name__ == "__main__":
    main()
