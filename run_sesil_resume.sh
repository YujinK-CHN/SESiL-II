#!/usr/bin/env bash
#
# SESiL-GS that continues across jobs (resume_sesil.py). Same flags as
# run_sesil.sh; reached as  run.sh --method sesil_resume ...  so a Trillium
# chain (submit_trillium.sh --chain K) can run the same command in every link.
#
#   bash run.sh --dataset resisc45 --budget 400 --seeds 0 --method sesil_resume ...
#
set -euo pipefail
python resume_sesil.py --method sesil "$@"
