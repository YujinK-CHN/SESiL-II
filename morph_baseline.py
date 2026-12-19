"""
Morph baseline (metalearn/morph.py): mate by weight dissimilarity, merge by
averaging.

    bash run.sh --method morph --tasks replay \
        --from-run "results/<sesil exp>/cifar100/globa_labelhead" \
        --dataset cifar100 --budget 400 --seeds 0,1,3 --exp-name <name>

Flags read here (config.py is SESiL's and is not changed):
  --from-run DIR         the SESiL run to match: its seed folder, or the parent
  --tasks T              replay | fixed (default), as in meta_baseline.py
  --round-budget B       epoch-equivalents per agent between two averagings.
                         Default: the source's --individual-budget, so agents
                         merge exactly as often as SESiL's do.
  --partners K           partners picked by dissimilarity (default 2)
  --random-partners R    partners picked at random (default 1)
  --beta B               selection sharpness (default 500, the paper's)
  --reselect-every N     rounds between partner choices (default 1)

Writes <output root>/<exp>/<dataset>/morph_<tasks>/seed<N>/ with
trained/eval.jsonl (before averaging) and merged/eval.jsonl (after).
"""

import argparse
import json
import os
import sys

from config import arch_name, get_config, resolve
from utils import set_seed

from metalearn.source import INHERITED, build_rounds, read_source, resolve_source
from sesil.budget import BudgetTracker
from sesil.data import DataBundle
from sesil.evaluator import Evaluator
from sesil.logging import RunLogger


def parse(argv=None):
    """(args, source), with the source run's settings copied onto args."""
    own = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    own.add_argument('--from-run', required=True)
    own.add_argument('--tasks', choices=['replay', 'fixed'], default='fixed')
    own.add_argument('--round-budget', type=float, default=None)
    own.add_argument('--partners', type=int, default=2)
    own.add_argument('--random-partners', type=int, default=1)
    own.add_argument('--beta', type=float, default=500.0)
    own.add_argument('--reselect-every', type=int, default=1)
    mine, rest = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if (mine.partners < 1 or mine.random_partners < 0 or mine.beta < 0
            or mine.reselect_every < 1
            or (mine.round_budget is not None and mine.round_budget <= 0)):
        raise SystemExit('[morph] --partners, --reselect-every and --round-budget '
                         'must be positive; --random-partners and --beta >= 0.')
    args = get_config().parse_args(rest)

    path, config = resolve_source(mine.from_run, args.seed)
    if config['dataset'] != args.dataset:
        raise SystemExit(f'[morph] --from-run is {config["dataset"]}, '
                         f'--dataset is {args.dataset}.')
    source = read_source(path, config)

    args = resolve(args)
    for key in INHERITED:
        setattr(args, key, config[key])
    args.arch = arch_name(args)
    for key, value in vars(mine).items():
        setattr(args, key, value)
    args.from_run = path
    if args.round_budget is None:
        args.round_budget = args.individual_budget
    if args.partners + args.random_partners > args.pop_size - 1:
        raise SystemExit(f'[morph] {args.partners} + {args.random_partners} '
                         f'partners, but only {args.pop_size - 1} other agents.')
    args.method = 'morph'
    args.run_dir = os.path.join(args.output_root, args.exp_name, args.dataset,
                                f'morph_{args.tasks}', f'seed{args.seed}')
    return args, source


def main(argv=None):
    args, source = parse(argv)
    # Logs are append-only, so a rerun would splice two curves into one file.
    if os.path.exists(os.path.join(args.run_dir, 'train.jsonl')):
        raise SystemExit(f'[morph] {args.run_dir} already holds a run. Delete it '
                         f'or use another --exp-name.')
    from metalearn.morph import run

    set_seed(args.seed)
    data = DataBundle(args)
    budget = BudgetTracker(total=args.budget, train_set_size=data.train_size,
                           test_set_size=data.test_size)
    rounds = build_rounds(source, args.pretrain_budget, args.tasks,
                          args.round_budget * args.pop_size, args.budget)
    planned = source['backbone_cost'] + sum(cost for cost, _ in rounds)
    seen = {c for _, lists in rounds for classes in lists for c in classes}

    logger = RunLogger(args.run_dir)
    # Anything that defines an arm goes in the label: plot_results averages
    # runs that share one.
    arm = (f'{args.tasks}, rb={args.round_budget:.3g}, '
           f'k={args.partners}+{args.random_partners}, b={args.beta:g}, '
           f're={args.reselect_every}')
    loggers, evaluators = {}, {}
    for view in ('trained', 'merged'):
        out = os.path.join(args.run_dir, view)
        loggers[view] = RunLogger(out)
        evaluators[view] = Evaluator(
            test_loader=data.test_loader(), num_classes=args.num_classes,
            eval_interval=args.eval_interval, logger=loggers[view],
            budget=budget, log_predictions=args.log_predictions, run_dir=out,
            meta={'method': f'morph {view} ({arm})', 'seed': args.seed,
                  'dataset': args.dataset, 'curriculum_from': args.from_run})

    print('=' * 70)
    print(f'method     : morph, tasks {args.tasks}')
    print(f'seed       : {args.seed}    device: {args.device}')
    print(f'matched to : {args.from_run}')
    print(f'model      : {args.arch}, backbone charged '
          f'{source["backbone_cost"]:g}')
    print(f'agents     : {args.pop_size}, {args.round_budget:.4g} epoch-equiv '
          f'each per round')
    print(f'partners   : {args.partners} dissimilar (beta {args.beta:g}) + '
          f'{args.random_partners} random, every {args.reselect_every} round(s)')
    print(f'rounds     : {len(rounds)}, ending at budget {planned:g} '
          f'(the SESiL run ended at {source["generations"][-1][0]:g})')
    print(f'classes    : {len(seen)} of {args.num_classes} are ever trained on')
    print(f'run dir    : {args.run_dir}')
    print('=' * 70, flush=True)

    try:
        return run(args, data, budget, rounds, source, evaluators, logger)
    finally:
        with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
            json.dump({'config': vars(args), 'data': data.summary(),
                       'budget': budget.summary()}, f, indent=2, default=str)
        for each in (logger, *loggers.values()):
            each.close()


if __name__ == '__main__':
    main()
