"""
Morph (Cox et al., "Dynamic Topology Optimization for Non-IID Data in
Decentralized Learning", arXiv 2602.03383, IEEE BigData 2025) on SESiL's setup.

A population of persistent agents, no shared model. Each round:

    train    every agent trains on its own classes
    choose   every agent picks partners whose WEIGHTS differ most from its own,
             plus a few random ones (similarity / choose_partners)
    average  every agent becomes the plain mean of itself and its partners

So it has SESiL's two steps, mating and merging, with weight distance in place
of certificates and averaging in place of GLOBA.

From the paper and its code (github.com/bacox/Morph): cosine similarity per
parameter tensor, averaged over tensors; sampling without replacement with
p ~ exp(-beta * similarity), beta 500; uniform averaging that includes self;
a sender serves a limited number of agents and prefers the most dissimilar.
Different here:
  - Similarities are exact. The paper estimates those of unreachable peers.
  - Partners are drawn afresh each time. The paper's code swaps one per update.
  - Local training is SESiL's (Adam, batch 500), not SGD with batch 5.
"""

import copy
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.cuda.amp import GradScaler

from sesil.certificate import certify_population
from sesil.fitness import evaluate_all_classes
from sesil.pretrain import build_model, load_backbone
from sesil.ssl import reset_classifier
from utils import reset_bn_stats

from metalearn.core import TrainPool, float_buffers, local_train


# --------------------------------------------------------------------------- #
# Choosing partners
# --------------------------------------------------------------------------- #

@torch.no_grad()
def similarity(models):
    """[N, N] cosine similarity, computed per parameter tensor, then averaged.

    A tensor that is all zeros in either model has no direction and is left out
    of that pair's average, as in the paper's code.
    """
    total = counted = 0.0
    for tensors in zip(*[m.parameters() for m in models]):
        flat = torch.stack([t.detach().flatten().double() for t in tensors])
        norm = flat.norm(dim=1, keepdim=True)
        flat = flat / norm.clamp_min(1e-12)
        nonzero = (norm > 0).double()
        total = total + flat @ flat.T
        counted = counted + nonzero @ nonzero.T
    return (total / counted.clamp_min(1)).cpu().numpy()


def ranking(scores, beta, rng):
    """Order drawn without replacement with p ~ exp(-beta * score).

    Gumbel-top-k: the same distribution as drawing one at a time, and it does
    not underflow at beta = 500.
    """
    return np.argsort(-(-beta * scores + rng.gumbel(size=len(scores))))


def choose_partners(sim, n_biased, n_random, beta, rng):
    """Partner indices for every agent: dissimilar ones, then random ones.

    Each agent asks for partners in its sampled order. A partner serves at most
    `n_biased` agents and drops the most similar one when over that limit; the
    dropped agent asks the next on its list (the paper's college-admissions
    matching). Random partners are not limited.
    """
    n = len(sim)
    if n_biased + n_random > n - 1:
        raise ValueError(f'{n_biased} + {n_random} partners from {n - 1} others')
    wish = []
    for i in range(n):
        others = np.array([j for j in range(n) if j != i])
        wish.append([int(j) for j in others[ranking(sim[i, others], beta, rng)]])

    serves = [[] for _ in range(n)]
    partners = [[] for _ in range(n)]
    asking = list(range(n))
    while asking:
        i = asking.pop()
        while len(partners[i]) < n_biased and wish[i]:
            j = wish[i].pop(0)
            serves[j].append(i)
            partners[i].append(j)
            if len(serves[j]) > n_biased:
                dropped = max(serves[j], key=lambda a: sim[j, a])
                serves[j].remove(dropped)
                partners[dropped].remove(j)
                if dropped != i:
                    asking.append(dropped)

    for i in range(n):
        rest = [j for j in range(n) if j != i and j not in partners[i]]
        # Also covers an agent the limit left short of dissimilar partners.
        missing = n_biased + n_random - len(partners[i])
        partners[i] += [int(j) for j in rng.choice(rest, missing, replace=False)]
    return partners


@torch.no_grad()
def average(models, partners):
    """Every agent becomes the mean of itself and its partners, all at once."""
    new = []
    for i, chosen in enumerate(partners):
        group = [models[j] for j in (i, *chosen)]
        model = copy.deepcopy(models[i])
        for part in (lambda m: list(m.parameters()), float_buffers):
            for target, *sources in zip(part(model), *map(part, group)):
                target.copy_(torch.stack(sources).mean(0))
        new.append(model)
    return new


def follow(previous, lists):
    """Reorder `lists` so each agent keeps as many of its classes as possible.

    The source run logs a generation's class lists in offspring order, which
    says nothing about which of THESE agents should continue with which list.
    """
    overlap = np.array([[len(set(p) & set(c)) for c in lists] for p in previous])
    _, chosen = linear_sum_assignment(-overlap)
    return [lists[j] for j in chosen]


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run(args, data, budget, rounds, source, evaluators, logger):
    """Two views: "trained" (before averaging, the point in the cycle where
    SESiL is evaluated) and "merged" (after averaging, as Morph reports)."""
    state = load_backbone(source['backbone_dir'], args.arch, args.device)
    if state is None:
        raise SystemExit(f'[morph] no {args.arch} weights in '
                         f'{source["backbone_dir"]}.')
    first = build_model(args, data.num_classes)
    first.load_state_dict(state, strict=False)
    reset_classifier(first)
    # One common start, head included, as in decentralized SGD.
    agents = [copy.deepcopy(first) for _ in range(args.pop_size)]
    budget.spend_samples('phase_a', budget.train_set_size * source['backbone_cost'])

    pool = TrainPool(data, args.device)
    everything = torch.arange(len(pool.labels), device=args.device)
    scaler = GradScaler(enabled=str(args.device).startswith('cuda'))
    val_loader = data.val_loader()
    rng = np.random.default_rng(args.seed)
    for ev in evaluators.values():
        ev.phase_start = args.pretrain_budget

    def evaluate(view, step, final):
        models, val = [], []
        for agent in agents:
            # BatchNorm recalibrated on the train split, as SESiL's agents are.
            budget.count_forward_train(1)
            models.append(reset_bn_stats(copy.deepcopy(agent), pool.batches(
                everything, len(everything), args.pretrain_batch_size)))
            val.append(evaluate_all_classes(models[-1], val_loader,
                                            args.num_classes)[0])
        extra = {'val_per_class': val, 'certificates': certify_population(
            val, top_frac=args.certify_top_frac, floor=args.certify_floor,
            num_classes=args.num_classes)}
        if final:
            extra['final'] = True
        ev = evaluators[view]
        (ev.record if final else ev.maybe_record)(
            models, step=step, step_kind='round', **extra)

    previous, partners = None, None
    for i, (cost, lists) in enumerate(rounds):
        lists = follow(previous, lists) if previous else lists
        previous = lists
        presentations = int(round(cost / len(lists) * budget.train_set_size))
        for agent, classes in zip(agents, lists):
            local_train(agent, pool.batches(pool.of_classes(classes),
                                            presentations,
                                            args.pretrain_batch_size), scaler)
        budget.spend_samples('morph', presentations * len(lists))
        final = i == len(rounds) - 1
        due = final or evaluators['trained'].due()
        if due:
            print(f'[round {i + 1}/{len(rounds)}] budget {budget.spent:.2f}',
                  flush=True)
            evaluate('trained', i + 1, final)

        sim = similarity(agents)
        if i % args.reselect_every == 0:
            partners = choose_partners(sim, args.partners, args.random_partners,
                                       args.beta, rng)
        agents = average(agents, partners)
        off = sim[~np.eye(len(sim), dtype=bool)]
        logger.log_train({'stage': 'morph_round', 'round': i,
                          'budget': round(budget.spent, 4),
                          'presentations_per_agent': presentations,
                          'classes': lists, 'partners': partners,
                          'similarity_mean': round(float(off.mean()), 5),
                          'similarity_min': round(float(off.min()), 5)})
        if due:
            evaluate('merged', i + 1, final)

    path = os.path.join(args.run_dir, f'{args.arch}_agents.pth.tar')
    torch.save([{k: v.cpu() for k, v in a.state_dict().items()} for a in agents],
               path)
    print(f'[morph] final agents -> {path}')
    print(budget.report())
    return agents
