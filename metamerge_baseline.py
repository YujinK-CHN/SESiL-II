"""
MetaMerging baseline (metalearn/metamerge.py): agents follow SESiL's curriculum,
and are merged with learned weights instead of mating.

    bash run.sh --method metamerge --merge-when end --tasks replay \
        --from-run "results/<sesil exp>/cifar100/globa_labelhead" \
        --dataset cifar100 --budget 400 --seeds 0,1,3 --exp-name <name>

Flags read here (config.py is SESiL's and is not changed):
  --merge-when W       end: agents train alone, one merge at the end (default)
                       every: merge after every generation and continue from it
  --from-run DIR       the SESiL run to match: its seed folder, or the parent
  --tasks T            replay | fixed (default), as in meta_baseline.py
  --merge-steps N      steps that learn the merging weights, per full generation
                       (the shorter first stage gets its part). Default:
                       end 3000 (the paper's command), every 200 (its code's
                       default; 3000 would cost more than a generation has).
  --adapter-share S    share of a generation's budget that trains the adapters
                       (default 0.25: about 130 steps per agent)

Merging is paid from the same budget, so agents get a little less training.

Writes <output root>/<exp>/<dataset>/metamerge_<when>_<tasks>/seed<N>/ with
  nohint/eval.jsonl    best_agent_overall  = accuracy with no hint
  merged/eval.jsonl    val_routed_overall  = accuracy told which agent to use
                       (chosen per class on validation, as for SESiL)
  agents/eval.jsonl    the agents before merging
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
    own.add_argument('--merge-when', choices=['end', 'every'], default='end')
    own.add_argument('--merge-steps', type=int, default=None)
    own.add_argument('--adapter-share', type=float, default=0.25)
    mine, rest = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    if mine.merge_steps is None:
        mine.merge_steps = 3000 if mine.merge_when == 'end' else 200
    if mine.merge_steps < 1 or not 0 < mine.adapter_share < 1:
        raise SystemExit('[metamerge] --merge-steps must be positive and '
                         '--adapter-share between 0 and 1.')
    args = get_config().parse_args(rest)

    path, config = resolve_source(mine.from_run, args.seed)
    if config['dataset'] != args.dataset:
        raise SystemExit(f'[metamerge] --from-run is {config["dataset"]}, '
                         f'--dataset is {args.dataset}.')
    source = read_source(path, config)

    args = resolve(args)
    for key in INHERITED:
        setattr(args, key, config[key])
    args.arch = arch_name(args)
    for key, value in vars(mine).items():
        setattr(args, key, value)
    args.from_run = path
    args.method = 'metamerge'
    args.run_dir = os.path.join(args.output_root, args.exp_name, args.dataset,
                                f'metamerge_{args.merge_when}_{args.tasks}',
                                f'seed{args.seed}')
    return args, source


def main(argv=None):
    args, source = parse(argv)
    # Logs are append-only, so a rerun would splice two curves into one file.
    if os.path.exists(os.path.join(args.run_dir, 'train.jsonl')):
        raise SystemExit(f'[metamerge] {args.run_dir} already holds a run. Delete it '
                         f'or use another --exp-name.')
    from metalearn.metamerge import run

    set_seed(args.seed)
    data = DataBundle(args)
    budget = BudgetTracker(total=args.budget, train_set_size=data.train_size,
                           test_set_size=data.test_size)
    rounds = build_rounds(source, args.pretrain_budget, args.tasks,
                          args.individual_budget * args.pop_size, args.budget)
    planned = source['backbone_cost'] + sum(cost for cost, _ in rounds)
    seen = {c for _, lists in rounds for classes in lists for c in classes}

    logger = RunLogger(args.run_dir)
    # Anything that defines an arm goes in the label: plot_results averages
    # runs that share one.
    arm = (f'{args.merge_when}, {args.tasks}, steps={args.merge_steps}, '
           f'ad={args.adapter_share:g}')
    loggers, evaluators = {}, {}
    for view in ('agents', 'merged', 'nohint'):
        out = os.path.join(args.run_dir, view)
        loggers[view] = RunLogger(out)
        evaluators[view] = Evaluator(
            test_loader=data.test_loader(), num_classes=args.num_classes,
            eval_interval=args.eval_interval, logger=loggers[view],
            budget=budget, log_predictions=args.log_predictions, run_dir=out,
            meta={'method': f'metamerge {view} ({arm})', 'seed': args.seed,
                  'dataset': args.dataset, 'curriculum_from': args.from_run})

    print('=' * 70)
    print(f'method     : metamerge, tasks {args.tasks}')
    print(f'seed       : {args.seed}    device: {args.device}')
    print(f'matched to : {args.from_run}')
    print(f'model      : {args.arch}, backbone charged '
          f'{source["backbone_cost"]:g}')
    print(f'agents     : {args.pop_size}, merged: '
          + ('once, at the end' if args.merge_when == 'end'
             else 'after every round'))
    print(f'each merge : {args.merge_steps} weight steps, '
          f'{args.adapter_share:g} of the round trains adapters')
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
