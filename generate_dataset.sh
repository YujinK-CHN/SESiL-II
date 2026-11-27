#!/usr/bin/env bash
#
# Dataset generator (generate_dataset.py -> datagen/pairs.py). No evolution:
# per round, a fresh population of --pop-size agents, each trained from one
# SSL backbone (phase A once per seed) on k ~ U{2..--max-classes} random
# CIFAR-100 classes as SESiL's phase B trains them; certified with SESiL's
# rule; then the GLOBA child of EVERY ordered pair (380 at pop 20), measured
# and certified against the population's bar.
#
# Output, one file per seed, one row per ordered pair (base, donor):
#   <out-root>/<exp>/cifar100/globa_labelhead/seed<N>/samples.csv   (head label;
#   .../globa/seed<N>/ for head average)
#   round, share_A .. share_D_minus,
#   coverage_base, coverage_donor, commonality, coverage_child, gained,
#   base_val_overall, donor_val_overall, child_val_overall,
#   retention, retention_base, retention_donor, head
# coverage_* = certificate sizes; commonality = |cert_base & cert_donor|;
# gained = classes the child is certified on that neither parent is.
# retention = sum over the parents' certified classes of the child's accuracy /
# the same sum for the parent certified on each class (better one if both);
# _base / _donor use one parent's certificate. 1 = kept, <1 lost, >1 improved.
# While running it is samples.partial.csv; a round's rows arrive together.
#
#   bash generate_dataset.sh <head> <seeds> [--rounds N] [--max-classes K]
#        [--pop-size P] [--pool C] [--cluster nibi|trillium] [submit flags...]
#
#   bash generate_dataset.sh label 0,1,3 --rounds 10 --cluster trillium --account def-zinovi
#   bash generate_dataset.sh label 0,1,3 --pool 40 --cluster trillium --account def-zinovi
#
#   --pool C: agents draw their classes from a fixed pool of C classes per seed
#   (--society-classes; default 100 = all of CIFAR-100). A smaller pool raises
#   the parents' overlap (commonality): mean trained overlap ~1.2 at 100, ~3 at
#   40, ~4 at 30. A pool other than 100 adds _pool<C> to --exp-name.
#
#   Each agent trains --agent-epochs passes (default 10) over its own data.
#   <head>  label | average      (defaults: --rounds 10, --max-classes 20,
#                                 --pop-size 20; pop and max-classes go in
#                                 --exp-name; --rounds can be raised later and
#                                 a --resume run adds the missing rounds)
#   trillium: submit_trillium.sh, results in $SCRATCH/SESiL-II/results/datagen,
#   one 1-GPU chain of 24 h jobs per seed (--chain, default 4), each --resume.
#
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n 2,43p "$0"; exit 1
fi
HEAD="$1"; SEEDS="$2"; shift 2
case "$HEAD" in label|average) ;; *) echo "head must be label or average"; exit 1;; esac

HERE="$(cd "$(dirname "$0")" && pwd)"

CLUSTER="nibi"
ROUNDS=10; MAXK=20; POP=20; POOL=100
REST=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cluster)     CLUSTER="$2"; shift 2;;
    --rounds)      ROUNDS="$2";  shift 2;;
    --max-classes) MAXK="$2";    shift 2;;
    --pop-size)    POP="$2";     shift 2;;
    --pool|--society-classes) POOL="$2"; shift 2;;
    *)             REST+=("$1"); shift;;
  esac
done
if (( MAXK > POOL )); then
  echo "--max-classes $MAXK exceeds --pool $POOL"; exit 1
fi
# The pool-100 runs keep their original name (no suffix).
POOL_TAG=""
(( POOL != 100 )) && POOL_TAG="_pool${POOL}"

case "$CLUSTER" in
  nibi)
    SUBMIT=("$HERE/submit.sh" --out-root "$HERE/results/datagen");;
  trillium)
    # Defaults go first, so a --chain or --out-root given in REST wins.
    SUBMIT=("$HERE/submit_trillium.sh" --chain 4
            --out-root "${SCRATCH:-/scratch/$USER}/SESiL-II/results/datagen"
            --resume);;
  *) echo "cluster must be nibi or trillium"; exit 1;;
esac

bash "${SUBMIT[@]}" \
  --exp-name "datagen_ssl_globa(${HEAD})_pop${POP}_k${MAXK}${POOL_TAG}" \
  --dataset cifar100 --seeds "$SEEDS" \
  --method datagen --pretrain-mode ssl \
  --merger globa --globa-preset globa --merge-head "$HEAD" \
  --certify-top-frac 0.3 --society-classes "$POOL" \
  --pop-size "$POP" --rounds "$ROUNDS" --max-classes "$MAXK" \
  ${REST[@]+"${REST[@]}"}
