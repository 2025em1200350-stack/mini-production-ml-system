#!/usr/bin/env bash
# Reproduce every artifact, metric, figure and test result from scratch.
set -euo pipefail
cd "$(dirname "$0")"
python -m src.data_pipeline          # download (MD5-checked), split, leakage audit
python -m src.train                  # CV tuning, selection, threshold, export artifacts
python -m src.evaluate               # one-shot held-out test evaluation + figures
python -m src.monitoring.simulate_drift
python -m src.make_architecture_diagram
python -m pytest -q
python -m src.benchmark              # ~3 min on 1 vCPU; add --quick for a shorter run
echo "All steps completed."
