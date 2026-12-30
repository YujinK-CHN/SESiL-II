"""
MFEA-ML baseline (metalearn/mfea_ml.py): evolutionary multitasking whose
cross-task crossover is guided by a network trained on which children survive.

    bash run.sh --method mfea_ml --tasks replay \
        --from-run "results/<sesil exp>/cifar100/globa_labelhead" \
        --dataset cifar100 --budget 400 --seeds 0,1,3 --exp-name <name>

Flags read here (config.py is SESiL's and is not changed):
  --from-run DIR       the SESiL run to match: its seed folder, or the parent
  --tasks T            replay (its agents' class lists, generation by
                       generation) | fixed (its initial lists throughout)
  --per-task N         individuals per task (default 20)
  --eval-images M      training images per fitness evaluation (default 1000)
  --bound B            decoded weights lie in [-B, B] (default 0.0625: PyTorch's
                       default initial range for a 256-input layer; chosen
                       over 0.25 and 1 by a budget-50 pilot on seed 0)
  --pca P              encode individuals on the P main directions of the
                       backbone features (whitened PCA; default 0 = all 256)
  --k K                FNN retrained every ceil(K * t_max) generations (0.1)
  --eta-c, --eta-m     SBX and polynomial-mutation indices (2, 5)
  --fnn-hidden H       hidden sizes as multiples of D (default 3,2,1 = NN1)
  --fnn-lr, --fnn-batch, --fnn-epochs, --fnn-patience
                       FNN training (1e-3, 256, 1000, 6)

Writes <output root>/<exp>/<dataset>/mfea_ml_<tasks>/seed<N>/ with train.jsonl
and population/eval.jsonl (every individual, at the end of each stage of the
world).
"""

import argparse
import json
import os
import sys

from config import arch_name, get_config, resolve
from utils import set_seed

from metalearn.source import INHERITED, read_source, resolve_source
from sesil.budget import BudgetTracker
from sesil.data import DataBundle
from sesil.logging import RunLogger


def hidden(text):
    return tuple(float(v) for v in text.split(','))


def parse(argv=None):
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument('--from-run', required=True)
    own.add_argument('--tasks', choices=['replay', 'fixed'], default='replay')
    own.add_argument('--per-task', type=int, default=20)
    own.add_argument('--eval-images', type=int, default=1000)
    own.add_argument('--bound', type=float, default=0.0625)
    own.add_argument('--pca', type=int, default=0)
    own.add_argument('--k', type=float, default=0.1)
    own.add_argument('--eta-c', type=float, default=2.0)
    own.add_argument('--eta-m', type=float, default=5.0)
    own.add_argument('--fnn-hidden', type=hidden, default=(3.0, 2.0, 1.0))
    own.add_argument('--fnn-lr', type=float, default=1e-3)
    own.add_argument('--fnn-batch', type=int, default=256)
    own.add_argument('--fnn-epochs', type=int, default=1000)
    own.add_argument('--fnn-patience', type=int, default=6)
    mine, rest = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if (mine.per_task < 2 or mine.eval_images < 1 or mine.bound <= 0
            or not 0 < mine.k <= 1 or not mine.fnn_hidden):
        raise SystemExit('[mfea-ml] --per-task >= 2, --eval-images >= 1, '
                         '--bound > 0, 0 < --k <= 1, and --fnn-hidden non-empty.')
    args = get_config().parse_args(rest)

    path, config = resolve_source(mine.from_run, args.seed)
    if config['dataset'] != args.dataset:
        raise SystemExit(f'[mfea-ml] --from-run is {config["dataset"]}, '
                         f'--dataset is {args.dataset}.')
    source = read_source(path, config)

    args = resolve(args)
    for key in INHERITED:
        setattr(args, key, config[key])
    args.arch = arch_name(args)
    for key, value in vars(mine).items():
        setattr(args, key, value)
    args.from_run = path
    args.method = 'mfea_ml'
    args.run_dir = os.path.join(args.output_root, args.exp_name, args.dataset,
                                f'mfea_ml_{args.tasks}', f'seed{args.seed}')
    return args, source


def stages_of(source, pretrain_end, tasks):
    """[(budget mark, class list per task)]: phase B's lists, then each
    generation's (or phase B's again with --tasks fixed)."""
    out = [(float(pretrain_end), source['initial'])]
    for mark, lists in source['generations']:
        out.append((float(mark), lists if tasks == 'replay' else source['initial']))
    return out


def main(argv=None):
    args, source = parse(argv)
    if os.path.exists(os.path.join(args.run_dir, 'train.jsonl')):
        raise SystemExit(f'[mfea-ml] {args.run_dir} already holds a run. Delete '
                         f'it or use another --exp-name.')
    from metalearn.mfea_ml import PopulationEvaluator, run

    set_seed(args.seed)
    data = DataBundle(args)
    budget = BudgetTracker(total=args.budget, train_set_size=data.train_size,
                           test_set_size=data.test_size)
    stages = stages_of(source, args.pretrain_budget, args.tasks)

    logger = RunLogger(args.run_dir)
    out = os.path.join(args.run_dir, 'population')
    view = RunLogger(out)
    arm = (f'{args.tasks}, n/task={args.per_task}, m={args.eval_images}, '
           f'b={args.bound:g}, k={args.k:g}, pca={args.pca}, '
           f'nn={",".join(f"{h:g}" for h in args.fnn_hidden)}')
    evaluator = PopulationEvaluator(
        test_loader=data.test_loader(), num_classes=args.num_classes,
        eval_interval=args.eval_interval, logger=view, budget=budget,
        log_predictions=args.log_predictions, run_dir=out,
        meta={'method': f'mfea_ml ({arm})', 'seed': args.seed,
              'dataset': args.dataset, 'curriculum_from': args.from_run})

    print('=' * 70)
    print(f'method     : mfea_ml, tasks {args.tasks}')
    print(f'seed       : {args.seed}    device: {args.device}')
    print(f'matched to : {args.from_run}')
    print(f'model      : classifier layers over the {args.arch} backbone, '
          f'charged {source["backbone_cost"]:g}')
    print(f'tasks      : {len(source["initial"])}, {args.per_task} individuals each')
    print(f'stages     : {len(stages)}, the last ending at budget '
          f'{stages[-1][0]:g}')
    print(f'run dir    : {args.run_dir}')
    print('=' * 70, flush=True)

    try:
        return run(args, data, budget, stages, source, evaluator, logger)
    finally:
        with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
            json.dump({'config': vars(args), 'data': data.summary(),
                       'budget': budget.summary()}, f, indent=2, default=str)
        for each in (logger, view):
            each.close()


if __name__ == '__main__':
    main()
