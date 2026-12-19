#!/usr/bin/env bash
#
# Meta-learning baseline (Reptile). Flags: meta_baseline.py.
# Normally invoked via run.sh --method meta.

set -euo pipefail

python meta_baseline.py "$@"
