# Cost-Aware Phishing Detection

Code, notebooks, and results for the paper **"Cost-Aware Phishing Detection: Feature Selection, Confidence-Gated Cascades, and Robustness"** (Matthew Malefyt, Fordham University; course project for CISC 6670, AI for Cybersecurity, Fall 2026).

Phishing detectors are usually ranked by accuracy alone, but the features they use differ greatly in how costly they are to obtain: some come from the URL string, some require fetching and parsing the page, and some require external lookups (TLS, WHOIS, DNS, traffic rank, search index). This project assigns the 30 features of the UCI Phishing Websites dataset to three acquisition tiers and studies how much detection quality survives when fewer or cheaper features are used.

## What is studied

1. **Baselines:** seven classifiers on all 30 features.
2. **Cost-aware feature selection:** L1, elastic net, tree importance, mutual information, RFE, a greedy gain-per-cost method, and cost-weighted L1 (the penalty on each feature is scaled by its acquisition cost).
3. **Confidence-gated cascade:** stage 1 uses tier-0 (URL) features, stage 2 adds tier 1 (page fetch), stage 3 adds tier 2 (external lookups). A site is decided at the first stage whose calibrated probability is far enough from 0.5. Thresholds are chosen on validation data only.
4. **Cost-schedule sensitivity:** four assumed cost schedules (main, mild, steep, flat).
5. **Evasion robustness:** an idealized feature-space attacker who sets some features of phishing sites to the most common legitimate value.
6. **Cross-dataset transfer:** tier-0 features recomputed from raw URLs, trained on one dataset and tested on the other.
7. **Compression:** smaller random forests, and decision trees and MLPs trained by distillation versus on hard labels.

Costs are assumed (arbitrary units); only the tier-0 extraction time is measured.

## Main results (10 seeds)

| Result | Value |
|---|---|
| All-feature F1 (random forest) | 0.949 (10-fold CV); 0.945 on the 60/20/20 test split |
| Cost-weighted L1, 15 features | F1 0.936 at cost 234 (about 20% of the cost of all features, main schedule) |
| Cascade, main schedule | cost reduced by 67.3% (95% CI 63.5-71.3), F1 change -0.011 |
| Cascade across the four schedules | cost reduction 30.4% to 75.2% |
| Tiers 0+1 attacked, 9 features flipped | cascade recall 0.414 vs. 0.639 for the full model |
| UCI to PhiUSIIL (tier-0 features) | F1 0.379 (0.684 within PhiUSIIL, domain-grouped split) |
| 50-tree, depth-12 forest | F1 0.946, 90% smaller and 82% faster than the 300-tree teacher |

The cascade does not outperform the best static feature subset, and distillation did not help small decision trees. See the paper for details.

## Datasets

Neither dataset is stored in this repository. `scripts/download_data.py` downloads both from the UCI Machine Learning Repository (accessed December 2026) and saves them as `data/uci_phishing.csv` and `data/phiusiil.csv`.

| Dataset | Source | Used for |
|---|---|---|
| **Phishing Websites** (UCI ID 327) | https://archive.ics.uci.edu/dataset/327/phishing+websites | Main experiments. 11,055 rows, 30 ternary features (5,849 unique rows after exact-duplicate removal; 51.6% phishing). Creators: R. Mohammad, L. McCluskey, F. Thabtah. DOI: 10.24432/C51W2X |
| **PhiUSIIL Phishing URL** (UCI ID 967) | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset | Cross-dataset transfer. 235,795 rows (235,370 after URL de-duplication; 42.7% phishing). Creators: A. Prasad, S. Chandra. Paper: Computers & Security, 2024, DOI 10.1016/j.cose.2023.103545 |

If the automatic download fails, download the two zip files from the pages above and follow the manual instructions at the top of `scripts/download_data.py`. The datasets remain under their original terms; see each dataset page.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
```

Results were produced with Python 3.14.6, scikit-learn 1.9.0, pandas 3.0.3, and NumPy 2.4.6 on Windows 10 (Intel Core i5-10210U, 8 GB RAM).

## Running the notebooks

Run the notebooks in `notebooks/` in order. Each starts with a settings cell (`MODE`, `NSEEDS`, `RERUN`); the reported results use `MODE = "real"` and `NSEEDS = 10`.

| Notebook | Content | Main outputs |
|---|---|---|
| `00_setup_and_data` | environment, datasets, feature tiers, cost schedules, tier-0 timing | `tiers`, `schedules` tables |
| `01_baselines` | seven classifiers, 10-fold CV | `baselines.csv` |
| `02_feature_selection` | feature-selection methods and Pareto fronts | `selection.csv` |
| `03_cascade` | three-stage cascade and cost-schedule sensitivity (`CWL1_C = 0.034953`) | `cascade_*.csv`, `summary_cascade.csv` |
| `04_robustness_and_generalization` | evasion test and cross-dataset transfer | `evasion.csv`, `cross_dataset.csv` |
| `05_compression_and_cnn` | forest, tree, and MLP compression; distillation | `compression.csv` |
| `06_paper_tables_and_figures` | seed check, statistics, figures, LaTeX tables | `results/tables/`, `figures/` |

The repository includes the saved result files in `results/`. With `RERUN = False` (the default), the notebooks load them and reproduce the numbers in the paper. Set `RERUN = True` to recompute from scratch. The scores should be the same because all seeds are fixed, but latency and fit-time numbers depend on the machine and will differ.

## Running from the command line

```bash
bash run_all.sh
```

This runs every step with all 10 seeds. To use fewer seeds for a quick test, set `PHISH_NSEEDS=2`. Note that the paper uses `--cwl1-C 0.034953` for the cost-weighted L1 cascade variants (see `run_all.sh`).

## Repository layout

```
src/                 experiment code (baselines, selection, cascade, evasion, cross_dataset, compress, stats, figures)
scripts/             data download
notebooks/           the seven notebooks and a small setup helper (nbsetup.py)
results/             saved result CSVs and LaTeX tables
figures/             figures used in the paper
data/                downloaded datasets (not tracked)
paper/               final paper (PDF and LaTeX source)
```

## Statistics

Differences across seeds are tested with the Wilcoxon signed-rank test, and confidence intervals are bootstrap 95% intervals over seeds. The baseline comparison is over the ten cross-validation folds, which share training data, so those p-values are approximate.

## Limitations

Costs are assumed rather than measured; the datasets are static and roughly class-balanced; the attacker is idealized and acts directly in feature space; the tier assignment is a modeling judgment; and the evasion test covers only the random-forest-based models.

## License

Code is released under the MIT License (see `LICENSE`).

## Citation

If you use this code, please cite the accompanying paper (Malefyt, 2026) and the two datasets above.

## AI use

Anthropic's Claude was used to help format the code and the report text. All experiments were run and reviewed by the author.
