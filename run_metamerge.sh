#!/usr/bin/env bash
#
# MetaMerging baseline. Flags: metamerge_baseline.py.
# Normally invoked via run.sh --method metamerge.

set -euo pipefail

python metamerge_baseline.py "$@"
