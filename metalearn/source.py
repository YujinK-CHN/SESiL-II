"""
What a meta-learning baseline takes from the SESiL run it is compared with.

The baseline starts from that run's phase-A backbone (and is charged for it),
its agents start on the same initial class subsets, and it stops at the same
budget. With --tasks replay it also trains each agent, generation by
generation, on the classes that run's agents trained on.

Read-only: nothing in the SESiL run directory is ever written.
"""

import glob
import json
import os

from sesil.pretrain import backbone_cost

# Settings copied from the source run, so the two cannot differ by accident.
INHERITED = ('model_name', 'model_width', 'pop_size', 'val_fraction',
             'pretrain_batch_size', 'pretrain_budget', 'phase_a_ratio',
             'certify_top_frac', 'certify_floor', 'individual_budget')


def resolve_source(path, seed):
    """(seed directory, its config): `path` is that directory or its parent."""
    if not os.path.exists(os.path.join(path, 'config.json')):
        path = os.path.join(path, f'seed{seed}')
    own = os.path.join(path, 'config.json')
    if not os.path.exists(own):
        raise SystemExit(f'[meta] no finished SESiL run at {path!r} '
                         f'(config.json is written when a run ends).')
    with open(own) as f:
        config = json.load(f)['config']
    # The seed fixes the train/val split, and the backbone was trained on that
    # train split: another seed would leak validation images into training.
    if int(config['seed']) != int(seed):
        raise SystemExit(f'[meta] --from-run is seed {config["seed"]} but '
                         f'--seed is {seed}. Pass the parent directory so each '
                         f'seed reads its own run.')
    if config.get('method') != 'sesil' or config.get('pretrain_mode') != 'ssl':
        raise SystemExit('[meta] --from-run must be a --method sesil '
                         '--pretrain-mode ssl run.')
    return path, config


def read_source(path, config):
    """{'backbone_dir', 'backbone_cost', 'initial', 'generations'}.

    initial      class list per agent, generation 0 (phase B)
    generations  [(budget mark at its end, class list per agent)], in order
    """
    pop = int(config['pop_size'])

    initial = []
    # glob.escape: experiment names may hold brackets.
    pattern = os.path.join(glob.escape(path), 'checkpoints', 'gen_0',
                           'agent_*', 'agent.json')
    for meta in sorted(glob.glob(pattern)):
        with open(meta) as f:
            initial.append([int(c) for c in json.load(f)['pretrain_subset']])
    if len(initial) != pop:
        raise SystemExit(f'[meta] {path}: found {len(initial)} generation-0 '
                         f'agents, expected {pop}.')

    agents, marks = {}, {}
    with open(os.path.join(path, 'train.jsonl')) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('stage') == 'mutation':
                agents.setdefault(row['generation'], []).append(
                    [int(c) for c in row['trained_on']])
            elif row.get('stage') == 'society':
                marks[row['generation']] = float(row['budget'])

    generations = []
    for g in sorted(marks):
        # Logs are append-only, so a rerun in one folder shows up here too.
        if len(agents.get(g, [])) != pop:
            raise SystemExit(f'[meta] {path}: generation {g} logs '
                             f'{len(agents.get(g, []))} agents, expected {pop}.')
        generations.append((marks[g], agents[g]))
    if not generations:
        raise SystemExit(f'[meta] {path} never reached a generation.')

    # A crashed run also writes config.json. Comparing with one would hand the
    # baseline a shorter budget without saying so.
    left = float(config['budget']) - generations[-1][0]
    if left + 1e-6 >= pop * float(config['individual_budget']):
        raise SystemExit(f'[meta] {path} stopped at {generations[-1][0]:g} of '
                         f'{config["budget"]:g}: it did not finish.')

    backbone = os.path.join(path, 'backbone')
    cost = backbone_cost(backbone)
    if cost is None:
        raise SystemExit(f'[meta] no backbone.json in {backbone}.')
    return {'backbone_dir': backbone, 'backbone_cost': cost,
            'initial': initial, 'generations': generations}


def build_rounds(source, pretrain_end, tasks, round_cost, budget):
    """[(cost, class list per agent)], one entry per meta-round.

    Each stage of the SESiL run (phase B, then every generation) is cut into
    equal rounds as close to `round_cost` as possible, so a round never
    straddles two class assignments and both methods meet at the same marks.
    """
    stages = [(pretrain_end, source['initial'])]
    for mark, classes in source['generations']:
        stages.append((mark, classes if tasks == 'replay' else source['initial']))

    rounds, start = [], source['backbone_cost']
    for mark, classes in stages:
        if mark > budget + 1e-6:
            break
        length = mark - start
        if length > 1e-9:
            n = max(1, int(round(length / round_cost)))
            rounds += [(length / n, classes)] * n
        start = mark
    if not rounds:
        raise SystemExit(f'[meta] --budget {budget:g} is too small for one round.')
    return rounds
