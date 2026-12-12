#!/usr/bin/env bash
# Full pipeline. Usage:  bash run_all.sh            (real data, all seeds)
#                        PHISH_NSEEDS=2 bash run_all.sh   (quick dry run)
set -euo pipefail
python -c "import sys; from src import config; sys.exit(0 if config.UCI_CSV.exists() and config.PHIUSIIL_CSV.exists() else 1)" \
  || python scripts/download_data.py
python -m src.baselines
python -m src.selection
python -m src.cascade
python -m src.evasion
python -m src.cross_dataset
python -m src.compress
python -m src.stats
python -m src.make_figures
# optional extras (run separately):
#   python scripts/measure_network_costs.py && python -m src.cascade --cwl1-C 0.034953   # adds the 'measured' schedule
#   python -m src.cnn
