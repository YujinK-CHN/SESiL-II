"""
MFEA-ML (Shen et al., "Adaptive knowledge transfer based on machine learning
method for evolutionary multitasking optimization", Information Sciences 702,
2025, 121908) in SESiL's changing world.

The world: at every generation of the SESiL run of the same seed, its agents'
class lists. Each list is one TASK, so K = 20, and each task keeps its identity
when the world changes (lists matched by shared classes, morph.follow).

An individual is a classifier layer over the shared phase-A backbone's
features, encoded in the paper's unified space [0, 1]^D:

    D = 257 * C_max        C_max = the longest class list in the curriculum
    row r                  dims [257 r, 257 r + 257): 256 weights and a bias
    decoding               weight = L + y (U - L), with [L, U] = [-bound, bound]

A task reads the rows its classes sit in. When a task's list changes, a class
that stays keeps its row and a new class takes the lowest free one -- otherwise
every change of the world would shuffle what an individual has learned. The
paper's tasks never change, so it has no rule for this.

Fitness is the cross-entropy of the decoded layer on a fixed sample of the
task's training images (redrawn when the world changes), lower is better.

Everything else is the paper (Algorithms 2-5, Section 4.2.2):
    binary tournament on scalar fitness 1 / (rank within the own task)
    random pairing; same task -> crossover; different tasks -> crossover during
        the warm-up, afterwards with probability (y1 + y3) / (y1 + y2 + y3 + y4)
        from the FNN, else each parent crosses with a random same-task partner
    SBX (eta 2, p_c 1) and polynomial mutation (eta 5, p_m 1, each variable
        with probability 1 / D), as in MTO-Platform's GA operators
    selective imitation; elitist selection of the best N from parents + children
    training pairs from cross-task children's survival (Algorithm 4)
    FNN [3D, 2D, D], sigmoid, softmax output, 75/15/10 split; retrained every
        ceil(k * t_max) generations with k = 0.1, which also ends the warm-up
Different from the paper:
    - The FNN is trained with Adam and early stopping on the 15% (MATLAB's
      default is scaled conjugate gradient with the same stopping rule).
    - Budget. The paper counts fitness evaluations; SESiL counts training passes
      over the training set. A fitness evaluation is one forward pass over its
      images and is charged FORWARD_COST of a training pass over them. A stage
      runs generations while one more surely ends before the world changes,
      bounding each evaluation by the stage's largest fitness sample
      (min(--eval-images, the task's images)) and checking what has really
      been spent. Features
      are computed once and reused -- an implementation shortcut that does not
      change what is charged. FNN training touches no image and is not charged
      (the paper does not count it either); its time is logged.
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sesil.certificate import certify_population
from sesil.evaluator import Evaluator
from sesil.fitness import accuracy_from_probabilities
from sesil.pretrain import build_model, load_backbone
from sesil.ssl import classifier_name
from utils import reset_bn_stats

from metalearn.core import TrainPool
from metalearn.morph import follow

FORWARD_COST = 1.0 / 3.0     # a forward pass, as a share of a training pass


# --------------------------------------------------------------------------- #
# Features of the fixed backbone
# --------------------------------------------------------------------------- #

@torch.no_grad()
def backbone_features(args, data, backbone_dir, budget):
    """{'train', 'val', 'test'}: (features [n, d], labels [n]) on the device.

    BatchNorm is recalibrated once on the training split, as every SESiL agent
    and every Morph evaluation is (phase A ran on rotated images). Features are
    standardised with training statistics.
    """
    state = load_backbone(backbone_dir, args.arch, args.device)
    if state is None:
        raise SystemExit(f'[mfea-ml] no {args.arch} weights in {backbone_dir}.')
    model = build_model(args, data.num_classes)
    model.load_state_dict(state, strict=False)
    pool = TrainPool(data, args.device)
    everything = torch.arange(len(pool.labels), device=args.device)
    model = reset_bn_stats(model, pool.batches(everything, len(everything),
                                               args.pretrain_batch_size))
    budget.count_forward_train(1)
    setattr(model, classifier_name(model), nn.Identity())
    model.eval()

    def run(batches):
        feats, labels = [], []
        for images, y in batches:
            feats.append(model(images.to(args.device)).float())
            labels.append(y.to(args.device))
        return torch.cat(feats), torch.cat(labels)

    n = len(pool.labels)
    keep = torch.zeros(n, dtype=torch.bool, device=args.device)
    centre = torch.full((n,), pool.pad, device=args.device)

    def train_batches():
        for pick in everything.split(1000):
            # augment() with no flip and the centre crop is the plain image.
            yield (pool.augment(pick, keep[pick], centre[pick],
                                centre[pick]), pool.labels[pick])

    out = {'train': run(train_batches()),
           'val': run(data.val_loader()),
           'test': run(data.test_loader())}
    budget.count_forward_train(1)
    mean = out['train'][0].mean(0)
    std = out['train'][0].std(0).clamp_min(1e-6)
    out = {k: ((f - mean) / std, y) for k, (f, y) in out.items()}
    pca = int(getattr(args, 'pca', 0) or 0)
    if pca:
        out = project_pca(out, pca)
    return out


def project_pca(feats, k):
    """Keep the k main directions of the standardised training features,
    each rescaled to unit variance on training (PCA with whitening).

    Changes only how an individual is encoded (257 -> k + 1 numbers per class
    row); no image is read and nothing is trained, so nothing is charged.
    """
    train = feats['train'][0].double()
    if not 0 < k <= train.shape[1]:
        raise SystemExit(f'[mfea-ml] --pca must be in 1..{train.shape[1]}.')
    cov = train.T @ train / (len(train) - 1)
    values, vectors = torch.linalg.eigh(cov)
    top = torch.argsort(values, descending=True)[:k]
    basis = (vectors[:, top] / values[top].clamp_min(1e-12).sqrt()).float()
    return {name: (f @ basis, y) for name, (f, y) in feats.items()}


# --------------------------------------------------------------------------- #
# Tasks and the unified space
# --------------------------------------------------------------------------- #

def assign_rows(previous, classes, c_max):
    """{class: row} for a task's new class list.

    A class that stays keeps its row; a new one takes the lowest free row.
    """
    rows = {c: r for c, r in (previous or {}).items() if c in set(classes)}
    free = [r for r in range(c_max) if r not in set(rows.values())]
    for c in classes:
        if c not in rows:
            rows[c] = free.pop(0)
    return {c: rows[c] for c in classes}


def decode(x, rows, bound, width):
    """x [n, D] in [0, 1] -> (weight [n, c, width], bias [n, c])."""
    r = torch.as_tensor(rows, device=x.device)
    block = x.view(len(x), -1, width + 1)[:, r]
    w = -bound + block * (2 * bound)
    return w[..., :width], w[..., width]


def logits_of(x, rows, feats, bound):
    """[n, m, c] logits of n individuals of one task on m feature rows."""
    w, b = decode(x, rows, bound, feats.shape[1])
    return torch.einsum('md,ncd->nmc', feats, w) + b[:, None, :]


class World:
    """The tasks at the current stage: classes, rows, fitness sample."""

    def __init__(self, lists_by_stage, c_max, train_labels, eval_images, seed):
        self.stages = lists_by_stage
        self.c_max = c_max
        self.train_labels = train_labels
        self.eval_images = eval_images
        self.rng = np.random.default_rng(seed)
        self.lists, self.rows, self.sample = None, None, None

    def enter(self, stage):
        lists = self.stages[stage]
        if self.lists is not None:
            lists = follow(self.lists, lists)
        self.rows = [assign_rows(None if self.rows is None else self.rows[t],
                                 classes, self.c_max)
                     for t, classes in enumerate(lists)]
        self.lists = [list(classes) for classes in lists]
        labels = self.train_labels.cpu().numpy()
        device = self.train_labels.device
        self.sample, self.target = [], []
        for classes in self.lists:
            where = np.flatnonzero(np.isin(labels, classes))
            take = min(self.eval_images, len(where))
            pick = np.sort(self.rng.choice(where, take, replace=False))
            local = {c: i for i, c in enumerate(classes)}
            self.sample.append(torch.as_tensor(pick, device=device))
            self.target.append(torch.as_tensor([local[int(c)] for c in labels[pick]],
                                               device=device))

    def row_list(self, task):
        return [self.rows[task][c] for c in self.lists[task]]


@torch.no_grad()
def fitness(x, skill, world, train, bound):
    """(loss [n], images used [n]) of each individual on its own task."""
    feats, _ = train
    loss = torch.empty(len(x), device=x.device)
    used = np.zeros(len(x), dtype=np.int64)
    for t in torch.unique(skill).tolist():
        idx = (skill == t).nonzero(as_tuple=True)[0]
        pick, target = world.sample[t], world.target[t]
        z = logits_of(x[idx], world.row_list(t), feats[pick], bound)
        loss[idx] = F.cross_entropy(z.flatten(0, 1), target.repeat(len(idx)),
                                    reduction='none').view(len(idx), -1).mean(1)
        used[idx.cpu().numpy()] = len(pick)
    return loss, used


# --------------------------------------------------------------------------- #
# Operators (MTO-Platform's GA_Crossover / GA_Mutation)
# --------------------------------------------------------------------------- #

def sbx(p1, p2, eta, gen):
    """Simulated binary crossover of [n, D] parents; children clipped to [0, 1]."""
    u = torch.rand(p1.shape, device=p1.device, generator=gen)
    beta = torch.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                       (1 / (2 * (1 - u)).clamp_min(1e-12)) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return c1.clamp(0, 1), c2.clamp(0, 1)


def polynomial_mutation(x, eta, gen):
    """Each variable mutated with probability 1 / D, inside [0, 1]."""
    d = x.shape[1]
    hit = torch.rand(x.shape, device=x.device, generator=gen) < 1.0 / d
    u = torch.rand(x.shape, device=x.device, generator=gen)
    down = (2 * u) ** (1 / (1 + eta)) - 1
    up = 1 - (2 * (1 - u)) ** (1 / (1 + eta))
    moved = torch.where(u <= 0.5, x + down * x, x + up * (1 - x))
    return torch.where(hit, moved, x).clamp(0, 1)


def scalar_fitness(loss, skill):
    """1 / (rank of the loss within the individual's own task), rank 1 = best."""
    out = torch.empty_like(loss)
    for t in torch.unique(skill).tolist():
        idx = (skill == t).nonzero(as_tuple=True)[0]
        order = idx[torch.argsort(loss[idx], stable=True)]
        out[order] = 1.0 / torch.arange(1, len(idx) + 1, device=loss.device,
                                        dtype=loss.dtype)
    return out


def select_best(phi, n, gen):
    """Indices of the n largest scalar fitnesses, ties broken at random."""
    order = torch.randperm(len(phi), device=phi.device, generator=gen)
    return order[torch.argsort(phi[order], descending=True, stable=True)][:n]


def tournament(phi, n, gen):
    """n binary tournaments on scalar fitness."""
    a = torch.randint(len(phi), (n,), device=phi.device, generator=gen)
    b = torch.randint(len(phi), (n,), device=phi.device, generator=gen)
    tie = torch.rand(n, device=phi.device, generator=gen) < 0.5
    return torch.where((phi[a] > phi[b]) | ((phi[a] == phi[b]) & tie), a, b)


# --------------------------------------------------------------------------- #
# The FNN that guides transfer
# --------------------------------------------------------------------------- #

class TransferNet(nn.Module):
    """Input 2D (two parents side by side), hidden layers given as multiples
    of D (the paper's NN1 is (3, 2, 1)), output 2."""

    def __init__(self, d, hidden=(3, 2, 1)):
        super().__init__()
        sizes = [2 * d] + [int(round(h * d)) for h in hidden]
        layers = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.Sigmoid()]
        layers.append(nn.Linear(sizes[-1], 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_net(inputs, labels, d, args, gen):
    """Fit a fresh FNN on the training set; (net, stats).

    Labels 1 (child survived) and 0 are the paper's one-hot [1 0] and [0 1]:
    output 0 is "survives". 75% train, 15% early stopping, 10% held out.
    """
    t0 = time.time()
    device = gen.device
    x = torch.cat(inputs)                        # half precision, on the CPU
    y = (1 - torch.cat(labels)).long()           # class 0 = survived
    n = len(x)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(
        int(torch.randint(1 << 30, (1,), device=device, generator=gen))))
    a, b = int(0.75 * n), int(0.90 * n)
    tr, va, te = perm[:a], perm[a:b], perm[b:]
    net = TransferNet(d, args.fnn_hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.fnn_lr)
    best, best_state, fails, epochs = math.inf, None, 0, 0

    def chunks(idx):
        for pick in idx.split(args.fnn_batch):
            yield x[pick].to(device).float(), y[pick].to(device)

    def loss_on(idx):
        with torch.no_grad():
            total = sum(float(F.cross_entropy(net(xb), yb, reduction='sum'))
                        for xb, yb in chunks(idx))
            return total / max(len(idx), 1)

    for epochs in range(1, args.fnn_epochs + 1):
        net.train()
        for xb, yb in chunks(tr[torch.randperm(len(tr))]):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xb), yb).backward()
            opt.step()
        net.eval()
        v = loss_on(va) if len(va) else loss_on(tr)
        if v < best - 1e-7:
            best, fails = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            fails += 1
            if fails >= args.fnn_patience:
                break
    net.load_state_dict(best_state)
    net.eval()

    def acc(idx):
        if not len(idx):
            return None
        with torch.no_grad():
            hit = sum(int((net(xb).argmax(1) == yb).sum()) for xb, yb in chunks(idx))
        return hit / len(idx)

    return net, {'samples': n, 'positive': float((y == 0).float().mean()),
                 'epochs': epochs, 'val_loss': best, 'train_acc': acc(tr),
                 'val_acc': acc(va), 'test_acc': acc(te),
                 'seconds': round(time.time() - t0, 2)}


@torch.no_grad()
def transfer_probability(net, xi, xj):
    """(y1 + y3) / (y1 + y2 + y3 + y4) for pairs [n, D], [n, D]."""
    p = F.softmax(net(torch.cat([xi, xj], 1)), 1)
    q = F.softmax(net(torch.cat([xj, xi], 1)), 1)
    return (p[:, 0] + q[:, 0]) / (p.sum(1) + q.sum(1))


# --------------------------------------------------------------------------- #
# One generation (Algorithms 3 and 5, then selection and Algorithm 4)
# --------------------------------------------------------------------------- #

def offspring(x, skill, phi, net, args, gen):
    """Children of the population: (children, child skill, cross-task pairs).

    A cross-task pair is (parent i, parent j, child of i, child of j), indices
    into x and into the children, for Algorithm 4.
    """
    n = len(x)
    parents = tournament(phi, n, gen)
    parents = parents[torch.randperm(n, device=x.device, generator=gen)]
    i, j = parents[0::2], parents[1::2]
    same = skill[i] == skill[j]
    cross = torch.ones_like(same)
    if net is not None:
        p = transfer_probability(net, x[i], x[j])
        cross = torch.rand(len(i), device=x.device, generator=gen) <= p
    transfer = ~same & cross
    alone = ~same & ~cross

    # Crossover of the pair itself: same task, or a transfer that goes ahead.
    c1, c2 = sbx(x[i], x[j], args.eta_c, gen)

    # Turned down: each parent crosses with a random partner of its own task,
    # drawn from the mating pool (itself only if no one else has that task).
    def partner(k):
        out = k.clone()
        for row in alone.nonzero(as_tuple=True)[0].tolist():
            mates = parents[(skill[parents] == skill[k[row]])
                            & (parents != k[row])]
            if len(mates):
                pick = torch.randint(len(mates), (1,), device=x.device,
                                     generator=gen)
                out[row] = mates[pick]
        return out

    if alone.any():
        a1, _ = sbx(x[i], x[partner(i)], args.eta_c, gen)
        a2, _ = sbx(x[j], x[partner(j)], args.eta_c, gen)
        c1 = torch.where(alone[:, None], a1, c1)
        c2 = torch.where(alone[:, None], a2, c2)

    children = polynomial_mutation(torch.cat([c1, c2]), args.eta_m, gen)

    # Selective imitation: a transfer child copies either parent's task.
    s1, s2 = skill[i].clone(), skill[j].clone()
    flip1 = torch.rand(len(i), device=x.device, generator=gen) < 0.5
    flip2 = torch.rand(len(i), device=x.device, generator=gen) < 0.5
    s1 = torch.where(transfer & flip1, skill[j], s1)
    s2 = torch.where(transfer & flip2, skill[i], s2)
    child_skill = torch.cat([s1, s2])

    half = len(i)
    rows = transfer.nonzero(as_tuple=True)[0]
    pairs = [(int(i[r]), int(j[r]), int(r), int(r) + half) for r in rows.tolist()]
    stats = {'pairs': half, 'same_task': int(same.sum()),
             'cross_task': int((~same).sum()), 'transferred': int(transfer.sum()),
             'turned_down': int(alone.sum())}
    return children, child_skill, pairs, stats


def training_pairs(x, pairs, survived_child):
    """Algorithm 4: two labelled inputs per cross-task pair."""
    inputs, labels = [], []
    for pi, pj, oi, oj in pairs:
        inputs += [torch.cat([x[pi], x[pj]]), torch.cat([x[pj], x[pi]])]
        labels += [int(survived_child[oi]), int(survived_child[oj])]
    if not inputs:
        return None, None
    # Kept on the CPU: late in a run the set is tens of thousands of 2D-wide rows.
    return torch.stack(inputs).half().cpu(), torch.as_tensor(labels)


# --------------------------------------------------------------------------- #
# Budget plan
# --------------------------------------------------------------------------- #

def plan(marks, start, end, n, cost_bound):
    """Generations per stage, so no generation runs past a change of the world.

    Every stage begins by scoring all n individuals on its tasks (the first one
    by evaluating the initial population). Costs use the per-evaluation upper
    bound, so the plan never overspends. `cost_bound` is one bound for every
    stage, or a list with one per stage.
    """
    if not isinstance(cost_bound, (list, tuple)):
        cost_bound = [cost_bound] * len(marks)
    spent, out = start, []
    for mark, bound in zip(marks, cost_bound):
        if mark > end + 1e-6:
            break
        spent += n * bound
        g = max(0, int(math.floor((mark - spent) / (n * bound) + 1e-9)))
        spent += g * n * bound
        out.append(g)
    return out


def stage_costs(stages, train_labels, eval_images, train_size):
    """Per stage, (most, mean) cost of one fitness evaluation.

    A task's fitness sample is min(eval_images, the task's training images)
    (World.enter). The most is the stage's largest task, the mean is over its
    tasks. When every task has at least eval_images images (CIFAR-100,
    RESISC45) both are eval_images' cost, as a single bound was before.
    """
    counts = torch.bincount(train_labels.cpu()).numpy()
    most, mean = [], []
    for _, lists in stages:
        takes = [min(eval_images, int(counts[list(c)].sum())) for c in lists]
        most.append(max(takes) * FORWARD_COST / train_size)
        mean.append(sum(takes) / len(takes) * FORWARD_COST / train_size)
    return most, mean


def fits(mark, spent, n, bound):
    """Whether one more generation of n evaluations, each costing at most
    `bound`, ends by `mark` (the same test, and tolerance, as plan())."""
    return (mark - spent) / (n * bound) + 1e-9 >= 1.0


def expected_generations(marks, start, n, most, mean, stages_run):
    """Generations per stage if every evaluation costs the stage's mean: the
    count evolve() is expected to run, used only to set t_max (hence the FNN
    interval) before the run. Equal to plan() when mean == most."""
    spent, out = start, []
    for mark, hi, avg in list(zip(marks, most, mean))[:stages_run]:
        spent += n * avg
        g = 0
        while fits(mark, spent, n, hi):
            spent += n * avg
            g += 1
        out.append(g)
    return out


# --------------------------------------------------------------------------- #
# Evaluation through SESiL's evaluator
# --------------------------------------------------------------------------- #

class PopulationEvaluator(Evaluator):
    """sesil.evaluator.Evaluator fed with probabilities instead of models.

    Same reductions and the same record schema; only the forward pass differs,
    because these individuals are classifier layers over cached features.
    """

    def record_probs(self, probs, labels, step=None, step_kind=None,
                     final=False, val_per_class=None, certificates=None,
                     **extra):
        per_class, overall = [], []
        for p in probs:
            pc, ov = accuracy_from_probabilities(p, labels, self.num_classes)
            per_class.append(pc)
            overall.append(ov)
        self.budget.count_forward_test(len(probs))
        record = self._reduce(per_class, overall, val_per_class)
        record.update(self.ensemble(probs, labels, certificates))
        if self.log_predictions:
            self._dump_predictions(probs, labels, step)
        record.update(self.meta)
        record['budget'] = round(self.budget.spent, 4)
        record['phase_start'] = round(self.phase_start, 4)
        record['step'] = step
        record['step_kind'] = step_kind
        record['final'] = bool(final)
        record['forward_train_passes'] = round(self.budget.forward_train, 3)
        record['n_agents'] = len(probs)
        record.update(extra)
        self.logger.log_eval(record)
        self.n_points += 1
        return record


@torch.no_grad()
def population_probs(x, skill, world, feats, bound, num_classes):
    """[n, m, num_classes] float32: each individual's softmax over its task's
    classes, zero on every other class."""
    out = np.zeros((len(x), len(feats), num_classes), dtype=np.float32)
    for t in torch.unique(skill).tolist():
        idx = (skill == t).nonzero(as_tuple=True)[0]
        cols = np.asarray(world.lists[t])
        for part in idx.split(25):
            p = F.softmax(logits_of(x[part], world.row_list(t), feats, bound), -1)
            sub = np.zeros((len(part), len(feats), num_classes), dtype=np.float32)
            sub[:, :, cols] = p.cpu().numpy()
            out[part.cpu().numpy()] = sub
    return out


def evaluate(x, skill, world, feats, args, evaluator, step, final, extra):
    val_f, val_y = feats['val']
    test_f, test_y = feats['test']
    val = population_probs(x, skill, world, val_f, args.bound, args.num_classes)
    val_y = val_y.cpu().numpy()
    val_pc = [accuracy_from_probabilities(p, val_y, args.num_classes)[0]
              for p in val]
    del val
    certs = certify_population(val_pc, top_frac=args.certify_top_frac,
                               floor=args.certify_floor,
                               num_classes=args.num_classes)
    test = population_probs(x, skill, world, test_f, args.bound, args.num_classes)
    return evaluator.record_probs(test, test_y.cpu().numpy(), step=step,
                                  step_kind='generation', final=final,
                                  val_per_class=val_pc, certificates=certs,
                                  **extra)


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def evolve(args, feats, stages, start_cost, budget, evaluator, logger):
    """MFEA-ML over the world's stages. `stages` is [(mark, class lists)]."""
    device = feats['train'][0].device
    width = feats['train'][0].shape[1]
    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed))
    k_tasks = len(stages[0][1])
    n = k_tasks * args.per_task
    c_max = max(len(c) for _, lists in stages for c in lists)
    d = (width + 1) * c_max
    train_size = budget.train_set_size
    most, mean = stage_costs(stages, feats['train'][1], args.eval_images,
                             train_size)
    marks = [m for m, _ in stages]
    stages_run = len(plan(marks, start_cost, args.budget, n, most))
    # A stage runs generations while one more surely fits before its mark
    # (fits()); this is the count expected from the stage's mean cost.
    per_stage = expected_generations(marks, start_cost, n, most, mean, stages_run)
    t_max = sum(per_stage)
    interval = max(1, math.ceil(args.k * t_max))
    world = World([lists for _, lists in stages], c_max, feats['train'][1],
                  args.eval_images, args.seed)

    def charge(used):
        budget.spend_samples('mfea_eval', float(used.sum()) * FORWARD_COST)

    logger.log_train({'stage': 'plan', 'tasks': k_tasks, 'population': n,
                      'dimension': d, 'c_max': c_max,
                      'generations_per_stage': per_stage, 't_max': t_max,
                      'fnn_every': interval, 'eval_cost_bound': most,
                      'eval_cost_mean': mean})
    print(f'[mfea-ml] K={k_tasks}, N={n}, D={d}, t_max={t_max} (expected), FNN '
          f'every {interval} generations, expected per stage {per_stage}',
          flush=True)

    x = torch.rand(n, d, device=device, generator=gen)
    skill = torch.arange(n, device=device) % k_tasks
    ts_in, ts_y, net = [], [], None
    t = 1
    record = None
    for s in range(stages_run):
        world.enter(s)
        loss, used = fitness(x, skill, world, feats['train'], args.bound)
        charge(used)
        while fits(marks[s], budget.spent, n, most[s]):
            phi = scalar_fitness(loss, skill)
            kids, kid_skill, pairs, stats = offspring(x, skill, phi, net, args, gen)
            kid_loss, used = fitness(kids, kid_skill, world, feats['train'],
                                     args.bound)
            charge(used)
            pool_x = torch.cat([x, kids])
            pool_skill = torch.cat([skill, kid_skill])
            pool_loss = torch.cat([loss, kid_loss])
            keep = select_best(scalar_fitness(pool_loss, pool_skill), n, gen)
            survived = torch.zeros(len(pool_x), dtype=torch.bool, device=device)
            survived[keep] = True
            inp, lab = training_pairs(x, pairs, survived[n:])
            if inp is not None:
                ts_in.append(inp)
                ts_y.append(lab)
            x, skill, loss = pool_x[keep], pool_skill[keep], pool_loss[keep]
            t += 1
            row = {'stage': 'generation', 'world_stage': s, 't': t - 1,
                   'budget': round(budget.spent, 4), 'guided': net is not None,
                   **stats,
                   'children_kept': int(survived[n:].sum()),
                   'transfer_children_kept': int(sum(
                       int(survived[n + a]) + int(survived[n + b])
                       for _, _, a, b in pairs)),
                   'best_loss_mean': float(torch.stack([
                       loss[skill == q].min() for q in torch.unique(skill)]).mean()),
                   'task_sizes': torch.bincount(skill, minlength=k_tasks).tolist()}
            if t % interval == 0 and ts_in:
                labels = torch.cat(ts_y)
                if 0 < int(labels.sum()) < len(labels):
                    net, info = train_net(ts_in, ts_y, d, args, gen)
                    row['fnn'] = info
                else:
                    row['fnn'] = {'skipped': 'one label only',
                                  'samples': len(labels)}
            logger.log_train(row)
        final = s == stages_run - 1
        record = evaluate(x, skill, world, feats, args, evaluator, step=s,
                          final=final, extra={'mfea_generations': t - 1,
                                              'tasks': world.lists})
        print(f'[mfea-ml] stage {s} budget {budget.spent:.2f} generations '
              f'{t - 1} oracle '
              f'{record["oracle_overall"]:.4f} cnsv '
              f'{record["ensemble_soft_certified_norm"]:.4f}', flush=True)
    return record


def run(args, data, budget, stages, source, evaluator, logger):
    budget.spend_samples('phase_a', budget.train_set_size * source['backbone_cost'])
    evaluator.phase_start = source['backbone_cost']
    feats = backbone_features(args, data, source['backbone_dir'], budget)
    return evolve(args, feats, stages, source['backbone_cost'], budget,
                  evaluator, logger)
