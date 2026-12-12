"""Download both datasets from the UCI repository and convert them to CSV.

If the automatic download fails (network / URL change), download manually:
  UCI Phishing Websites (ID 327)      -> unzip, convert "Training Dataset.arff" -> data/uci_phishing.csv
  PhiUSIIL Phishing URL (ID 967)      -> unzip, copy the CSV -> data/phiusiil.csv
Page: https://archive.ics.uci.edu/dataset/327  and  https://archive.ics.uci.edu/dataset/967
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from scipy.io import arff

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config

URLS = {
    "uci": "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip",
    "phiusiil": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
}


def fetch(url):
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def _arff_to_df(raw_text):
    data, _ = arff.loadarff(io.StringIO(raw_text))
    df = pd.DataFrame(data)
    for c in df.columns:
        df[c] = df[c].apply(lambda v: int(v.decode() if isinstance(v, bytes) else v))
    return df


def main():
    z = fetch(URLS["uci"])
    print("files in zip:", z.namelist())
    # The zip can hold an older, smaller version of the data too: keep the ARFF with the MOST rows.
    best, best_name = None, None
    for n in z.namelist():
        if n.lower().endswith(".arff"):
            df = _arff_to_df(z.read(n).decode("utf-8", "ignore"))
            print(f"  {n}: {len(df)} rows, {df.shape[1]} columns")
            if best is None or len(df) > len(best):
                best, best_name = df, n
    best.to_csv(config.UCI_CSV, index=False)
    print("using", best_name, "->", config.UCI_CSV, best.shape)
    if len(best) != 11055:
        print("WARNING: expected 11055 rows for the UCI Phishing Websites dataset; check the file.")

    z = fetch(URLS["phiusiil"])
    csvs = [i for i in z.infolist() if i.filename.lower().endswith(".csv")]
    big = max(csvs, key=lambda i: i.file_size)           # the largest CSV is the dataset
    with z.open(big.filename) as f:
        pd.read_csv(f).to_csv(config.PHIUSIIL_CSV, index=False)
    print("wrote", config.PHIUSIIL_CSV, "from", big.filename)


if __name__ == "__main__":
    main()
