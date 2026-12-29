#!/usr/bin/env bash
#
# MFEA-ML baseline. Flags: mfea_ml_baseline.py.
# Normally invoked via run.sh --method mfea_ml.

set -euo pipefail

python mfea_ml_baseline.py "$@"
