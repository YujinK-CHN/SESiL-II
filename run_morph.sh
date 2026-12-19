#!/usr/bin/env bash
#
# Morph baseline. Flags: morph_baseline.py.
# Normally invoked via run.sh --method morph.

set -euo pipefail

python morph_baseline.py "$@"
