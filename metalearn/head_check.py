"""
Check for the MFEA-ML baseline: how good can ONE classifier layer on the shared
backbone be, when it is trained with gradients instead of searched?

Same world as MFEA-ML (the SESiL run's class lists, matched across stages the
same way), same backbone features, same class rows and the same evaluation
(PopulationEvaluator, certificates, CNSV, max confidence). One layer per task,
so 20 individuals (MFEA-ML has 400). Not charged to any budget: this is a
ceiling for what MFEA-ML's search space can hold, not a competing method.

    python -m metalearn.head_check --from-run <SESiL run> --seed 0 \
        --dataset cifar100 --exp-name check_mfea_ml_head [--bounded]

--bounded keeps every weight inside MFEA-ML's [-bound, bound] (the exact space
it searches); without it the layer is free. Per stage and task the log has the
layer's loss on MFEA-ML's own fitness sample, next to uniform guessing, so it
can be read against MFEA-ML's best_loss_mean.
"""

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from mfea_ml_baseline import parse, stages_of
from sesil.budget import BudgetTracker
from sesil.data import DataBundle
from sesil.logging import RunLogger
from utils import set_seed

from metalearn.mfea_ml import (PopulationEvaluator, World, backbone_features,
                               evaluate)


def fit_layer(f, y, c, bound, steps, lr):
    """Full-batch Adam on cross-entropy; weight [c, d+1] (last column bias)."""
    w = torch.zeros(c, f.shape[1] + 1, device=f.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(f @ w[:, :-1].T + w[:, -1], y).backward()
        opt.step()
        if bound is not None:
            with torch.no_grad():
                w.clamp_(-bound, bound)
    return w.detach()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bounded = '--bounded' in argv
    steps, lr = 500, 0.05
    argv = [a for a in argv if a != '--bounded']
    args, source = parse(argv)
    variant = 'bounded' if bounded else 'free'
    if args.pca:
        variant += f'_pca{args.pca}'
    args.run_dir = os.path.join(args.output_root, args.exp_name, args.dataset,
                                f'head_{variant}', f'seed{args.seed}')
    if os.path.exists(os.path.join(args.run_dir, 'train.jsonl')):
        raise SystemExit(f'[head-check] {args.run_dir} already holds a run.')

    set_seed(args.seed)
    data = DataBundle(args)
    budget = BudgetTracker(total=args.budget, train_set_size=data.train_size,
                           test_set_size=data.test_size)
    stages = stages_of(source, args.pretrain_budget, args.tasks)
    logger = RunLogger(args.run_dir)
    view = RunLogger(os.path.join(args.run_dir, 'population'))
    evaluator = PopulationEvaluator(
        test_loader=data.test_loader(), num_classes=args.num_classes,
        eval_interval=args.eval_interval, logger=view, budget=budget,
        log_predictions=False, run_dir=os.path.join(args.run_dir, 'population'),
        meta={'method': f'head_check ({variant}, b={args.bound:g})',
              'seed': args.seed, 'dataset': args.dataset,
              'curriculum_from': args.from_run})

    feats = backbone_features(args, data, source['backbone_dir'], budget)
    train_f, train_y = feats['train']
    width = train_f.shape[1]
    c_max = max(len(c) for _, lists in stages for c in lists)
    world = World([lists for _, lists in stages], c_max, train_y,
                  args.eval_images, args.seed)
    k = len(stages[0][1])
    skill = torch.arange(k, device=train_f.device)
    labels = train_y.cpu().numpy()

    try:
        for s, (mark, _) in enumerate(stages):
            world.enter(s)
            layers, losses, chance = [], [], []
            for t, classes in enumerate(world.lists):
                where = torch.as_tensor(np.flatnonzero(np.isin(labels, classes)),
                                        device=train_f.device)
                local = torch.full((args.num_classes,), -1, dtype=torch.long,
                                   device=train_f.device)
                local[torch.as_tensor(classes, device=train_f.device)] = \
                    torch.arange(len(classes), device=train_f.device)
                w = fit_layer(train_f[where], local[train_y[where]], len(classes),
                              args.bound if bounded else None, steps, lr)
                pick, target = world.sample[t], world.target[t]
                with torch.no_grad():
                    z = train_f[pick] @ w[:, :-1].T + w[:, -1]
                    losses.append(float(F.cross_entropy(z, target)))
                chance.append(math.log(len(classes)))
                layers.append(w)
            # Into MFEA-ML's unified space, so its own decode and evaluation
            # read these layers: unused rows decode to 0.
            big = args.bound if bounded else max(float(w.abs().max()) for w in layers)
            x = torch.full((k, c_max, width + 1), 0.5, device=train_f.device)
            for t, w in enumerate(layers):
                rows = torch.as_tensor(world.row_list(t), device=train_f.device)
                x[t, rows] = (w + big) / (2 * big)
            x = x.view(k, -1).clamp(0, 1)
            saved, args.bound = args.bound, big
            budget.spent = float(mark)
            record = evaluate(x, skill, world, feats, args, evaluator, step=s,
                              final=s == len(stages) - 1, extra={'tasks': world.lists})
            args.bound = saved
            row = {'stage': s, 'budget': mark, 'loss_mean': float(np.mean(losses)),
                   'chance_mean': float(np.mean(chance)), 'scale': big}
            logger.log_train(row)
            print(f'[head-check] stage {s} loss {row["loss_mean"]:.3f} '
                  f'(uniform guess {row["chance_mean"]:.3f}) oracle '
                  f'{record["oracle_overall"]:.4f} cnsv '
                  f'{record["ensemble_soft_certified_norm"]:.4f}', flush=True)
    finally:
        with open(os.path.join(args.run_dir, 'config.json'), 'w') as f:
            json.dump({'config': vars(args), 'variant': variant,
                       'steps': steps, 'lr': lr}, f, indent=2, default=str)
        logger.close()
        view.close()


if __name__ == '__main__':
    main()
