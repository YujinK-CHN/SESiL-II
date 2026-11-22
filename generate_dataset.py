"""
Dataset generator entry point (datagen/pairs.py). No evolution: rounds of a
freshly sampled population, every ordered pair merged and measured.

    python generate_dataset.py --method sesil --dataset cifar100 --seed 0 \
        --pretrain-mode ssl --merger globa --globa-preset globa \
        --merge-head label --certify-top-frac 0.3 --society-classes 100 \
        --rounds 10 --max-classes 20 [--resume]

Normally launched by generate_dataset.sh -> submit.sh / submit_trillium.sh ->
run.sh -> run_datagen.sh.

Generator-only flags, read here (config.py is SESiL's and is not changed):
  --rounds N        populations to sample (default 10)
  --max-classes K   each agent draws k ~ U{2..K} classes (default 20)
  --agent-epochs E  each agent trains E passes over its own data (default 10,
                    what SESiL's default 3-class agent gets in phase B)
  --resume          keep the complete rounds already on disk and continue

Everything else is config.py's: --pop-size, --certify-top-frac / -floor,
--society-classes (the class pool), the pretrain flags (phase A once per
seed; phase B is how each agent is trained), --globa-preset, --merge-head and
the --probe-* GLOBA settings.
"""

import argparse
import json
import os
import sys

from config import get_config, resolve
from utils import set_seed

from sesil.budget import BudgetTracker
from sesil.data import DataBundle
from sesil.logging import RunLogger


def parse(argv=None):
    """(config args with the generator's own flags attached, resume)."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument('--rounds', type=int, default=10)
    own.add_argument('--max-classes', type=int, default=20)
    own.add_argument('--agent-epochs', type=float, default=10.0)
    own.add_argument('--resume', action='store_true')
    mine, rest = own.parse_known_args(list(sys.argv[1:] if argv is None else argv))
    args = resolve(get_config().parse_args(rest))
    if args.method != 'sesil' or args.merger != 'globa':
        raise SystemExit('[datagen] needs --method sesil --merger globa '
                         '(GLOBA children, from an SSL backbone).')
    if mine.rounds < 1 or mine.max_classes < 2 or mine.agent_epochs <= 0:
        raise SystemExit('[datagen] --rounds must be >= 1, --max-classes >= 2 '
                         'and --agent-epochs > 0')
    args.rounds, args.max_classes = mine.rounds, mine.max_classes
    args.agent_epochs = mine.agent_epochs
    return args, mine.resume


def main(argv=None):
    args, resume = parse(argv)
    from datagen.pairs import run

    set_seed(args.seed)
    data = DataBundle(args)
    # Only phase A / phase B spend it; nothing stops on it.
    budget = BudgetTracker(total=args.budget, train_set_size=data.train_size,
                           test_set_size=data.test_size)
    os.makedirs(args.run_dir, exist_ok=True)
    logger = RunLogger(args.run_dir)

    print('=' * 70)
    print(f'dataset generator (every ordered pair, no evolution)')
    print(f'seed       : {args.seed}    device: {args.device}')
    print(f'dataset    : {args.dataset}: {data.train_size} train / '
          f'{data.val_size} val (all measurements on val)')
    print(f'run dir    : {args.run_dir}')
    print(f'rounds     : {args.rounds} x {args.pop_size} agents '
          f'-> {args.pop_size * (args.pop_size - 1)} samples per round')
    print(f'classes    : k ~ U{{2..{args.max_classes}}} per agent, from a pool of '
          f'{args.society_classes or args.num_classes}')
    print(f'training   : {args.agent_epochs:g} passes over each agent\'s own data')
    print(f'certify    : top {args.certify_top_frac:g}, floor {args.certify_floor:g}')
    print(f'merge      : globa preset {args.globa_preset}, head {args.merge_head}')
    print('=' * 70)

    try:
        return run(args, data, budget, logger, resume=resume)
    finally:
        with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
            json.dump({'config': vars(args), 'data': data.summary(),
                       'budget': budget.summary()}, f, indent=2, default=str)
        logger.close()


if __name__ == '__main__':
    # Not sys.exit(main()): a row count as exit status would read as failure.
    main()
