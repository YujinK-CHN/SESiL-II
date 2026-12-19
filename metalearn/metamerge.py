"""
MetaMerging (Chen et al., "Learn to Merge: Meta-Learning for Adaptive Multi-Task
Model Merging", ICML 2026, PMLR 306) on SESiL's population and curriculum.

Agents that started from one common model are merged into one backbone:

    merged = start + sum_k lambda_k * (agent_k - start)

    learn lambda   repeat: give each agent's adapter one gradient step towards
                   that agent's own features, measure the error left on other
                   images, and move lambda to shrink it
    adapters       with lambda fixed, train each agent's adapter properly
    result         one backbone + an adapter and the original head per agent

--merge-when end     agents train alone through the whole curriculum, then merge
--merge-when every   merge after every generation; the next one starts from the
                     merged backbone, each agent with its own head. Adapters are
                     not carried over: an agent stays a plain network.

From the paper and its code (github.com/cjcj46262/MetaMerging): adapter
x - up(relu(down(x))), rank 64, after every block; lambda = softplus(raw), first
1/K (plain averaging), Adam 0.01; inner SGD step 0.1, second-order; batches of 8
and 4; adapters by Adam 1e-3, batch 128; mean squared error on features, so no
labels are used in merging.
Different here:
  - Blocks are convolutional, so an adapter acts on channels (1x1 conv).
  - BatchNorm, which their models do not have: statistics are measured for each
    lambda on images of all classes, inside the gradient, and on the full train
    split at the end.
  - Adapters train for a share of the generation's budget. The paper's one epoch
    is 11 steps on three CIFAR classes, after which merging is still unrepaired.
  - Merging uses training images only, and its backprop is charged.
  - The paper is told each test image's task. Router() is ours: it is not.
"""

import copy
import math
import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler
from torch.func import functional_call

from models.resnets import BasicBlock
from sesil.certificate import certify_population
from sesil.fitness import evaluate_all_classes
from sesil.pretrain import build_model, load_backbone
from sesil.ssl import classifier_name, reset_classifier
from utils import reset_bn_stats

from metalearn.core import TrainPool, local_train
from metalearn.morph import follow

RANK, INNER_LR, LAMBDA_LR, ADAPTER_LR = 64, 0.1, 0.01, 1e-3
INNER_BATCH, OUTER_BATCH, STATS_BATCH, ADAPTER_BATCH = 8, 4, 128, 128


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #

class Adapter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.down = nn.Conv2d(channels, RANK, 1)
        self.up = nn.Conv2d(RANK, channels, 1)
        for layer in (self.down, self.up):
            nn.init.normal_(layer.weight, std=1e-3)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return x - self.up(F.relu(self.down(x)))


class ExactStrideConv(nn.Conv2d):
    """A strided convolution without the padding it never reads.

    Same output. With (size + 2 * padding - kernel) not a multiple of the
    stride, as for 32 -> 16, PyTorch 2.5.1 returns a wrong SECOND derivative
    for the weight, and learning lambda needs second derivatives.
    """

    def forward(self, x):
        pads = []
        for d in (1, 0):                                    # width, then height
            extra = (x.shape[2 + d] + 2 * self.padding[d]
                     - self.kernel_size[d]) % self.stride[d]
            pads += [self.padding[d], self.padding[d] - extra]
        return F.conv2d(F.pad(x, pads), self.weight, self.bias, self.stride)


def _apply_adapter(block, inputs, output):
    return block.adapter(output)


def with_adapters(model):
    """A copy of `model` with an adapter after every residual block."""
    model = copy.deepcopy(model)
    blocks = [m for m in model.modules() if isinstance(m, BasicBlock)]
    if not blocks:
        raise SystemExit('[metamerge] only ResNets are supported.')
    for block in blocks:
        weight = block.conv2.weight
        block.adapter = Adapter(block.conv2.out_channels).to(weight)
        block.register_forward_hook(_apply_adapter)
    for m in model.modules():
        if type(m) is nn.Conv2d and max(m.stride) > 1:
            m.__class__ = ExactStrideConv           # weights and names unchanged
    return model


def features_only(model):
    """A copy whose output is the input of the classification head."""
    model = copy.deepcopy(model)
    setattr(model, classifier_name(model), nn.Identity())
    return model.eval()


def is_adapter(name):
    return '.adapter.' in name


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


class Router(nn.Module):
    """One prediction per image with no hint about which agent should answer:
    every agent predicts, the most confident one is believed."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        probs = torch.stack([m(x).float().softmax(-1) for m in self.models])
        pick = probs.amax(-1).argmax(0)
        chosen = probs[pick, torch.arange(len(x), device=probs.device)]
        return chosen.clamp_min(1e-30).log()


# --------------------------------------------------------------------------- #
# Learning lambda
# --------------------------------------------------------------------------- #

def unflatten(net, vector):
    """`vector` as {name: tensor} over the non-adapter parameters of `net`."""
    out, at = {}, 0
    for name, p in net.named_parameters():
        if not is_adapter(name):
            out[name] = vector[at:at + p.numel()].view_as(p)
            at += p.numel()
    assert at == len(vector)
    return out


class LiveNorm(nn.BatchNorm2d):
    """BatchNorm whose statistics are part of the graph: measured on this batch
    when `live` is 'measure', otherwise the (mean, variance) held in `live`."""

    def forward(self, x):
        if self.live == 'measure':
            self.live = x.mean((0, 2, 3)), x.var((0, 2, 3))
        mean, var = (v.view(1, -1, 1, 1) for v in self.live)
        return ((x - mean) / (var + self.eps).sqrt()
                * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1))


@contextmanager
def live_norms(net):
    """The BatchNorm layers of `net`, as LiveNorm for the duration."""
    norms = [m for m in net.modules() if type(m) is nn.BatchNorm2d]
    for m in norms:
        m.__class__ = LiveNorm
    try:
        yield norms
    finally:
        for m in norms:
            m.__class__ = nn.BatchNorm2d
            m.__dict__.pop('live', None)


def meta_gradient(net, start, change, raw, teachers, inner, outer, mixed):
    """(meta loss, its gradient in `raw`), summed over agents.

    `change` is [agents, parameters]; `mixed` is a batch of all classes that
    BatchNorm statistics are measured on. They move with lambda, so the gradient
    goes through them too: without that, learning lambda raises the loss.

    Differentiates through the inner step. Merged weights and statistics are
    treated as the variables and the chain to lambda is applied once at the end,
    so only one agent's graph is alive at a time.
    """
    merged = (start + F.softplus(raw) @ change).requires_grad_()
    first = {n: p.detach().clone().requires_grad_()
             for n, p in net.named_parameters() if is_adapter(n)}
    with live_norms(net) as norms:
        for m in norms:
            m.live = 'measure'
        functional_call(net, unflatten(net, merged), (mixed,))
        measured = [v for m in norms for v in m.live]
        stats = [v.detach().requires_grad_() for v in measured]
        for i, m in enumerate(norms):
            m.live = stats[2 * i], stats[2 * i + 1]

        loss, grads = 0.0, [torch.zeros_like(v) for v in (merged, *stats)]
        for teacher, x_in, x_out in zip(teachers, inner, outer):
            backbone = unflatten(net, merged)
            with torch.no_grad():
                goal_in, goal_out = teacher(x_in), teacher(x_out)
            error = F.mse_loss(
                functional_call(net, {**backbone, **first}, (x_in,)), goal_in)
            steps = torch.autograd.grad(error, list(first.values()),
                                        create_graph=True)
            moved = {n: p - INNER_LR * g
                     for (n, p), g in zip(first.items(), steps)}
            left = F.mse_loss(
                functional_call(net, {**backbone, **moved}, (x_out,)), goal_out)
            for total, g in zip(grads, torch.autograd.grad(left, [merged, *stats])):
                total += g
            loss += left.item()
        through_stats = torch.autograd.grad(measured, merged, grads[1:])[0]
    return loss, (change @ (grads[0] + through_stats)) * torch.sigmoid(raw)


def learn_lambda(net, start, change, teachers, tasks, pool, steps):
    """The K merging coefficients, and the meta loss at each step."""
    k = len(teachers)
    raw = torch.full((k,), math.log(math.expm1(1 / k)), device=start.device,
                     dtype=start.dtype)
    optimizer = torch.optim.Adam([raw], lr=LAMBDA_LR)
    everything = torch.arange(len(pool.labels), device=start.device)

    def draw(index, n):
        return next(pool.batches(index, n, n))[0].to(start.dtype)

    split = []
    for index in tasks:
        index = index[torch.randperm(len(index), device=index.device)]
        held = max(1, len(index) // 10)
        split.append((index[held:], index[:held]))

    losses = []
    for _ in range(steps):
        loss, raw.grad = meta_gradient(
            net, start, change, raw, teachers,
            [draw(a, INNER_BATCH) for a, _ in split],
            [draw(b, OUTER_BATCH) for _, b in split],
            draw(everything, STATS_BATCH))
        optimizer.step()
        losses.append(loss)
    return F.softplus(raw).detach(), losses


def train_adapter(net, teacher, index, pool, presentations):
    """A copy of `net` whose adapters reproduce `teacher`'s features."""
    net = copy.deepcopy(net).eval()
    chosen = []
    for name, p in net.named_parameters():
        p.requires_grad_(is_adapter(name))
        chosen += [p] if is_adapter(name) else []
    optimizer = torch.optim.Adam(chosen, lr=ADAPTER_LR)
    for images, _ in pool.batches(index, presentations, ADAPTER_BATCH):
        with torch.no_grad():
            goal = teacher(images)
        loss = F.mse_loss(net(images), goal)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net


# --------------------------------------------------------------------------- #
# The budget
# --------------------------------------------------------------------------- #

def lambda_cost(agents, steps):
    """Training images charged for learning lambda. The inner batch counts
    twice: its gradient step is itself differentiated. One batch per step is for
    the BatchNorm statistics."""
    return steps * (agents * (2 * INNER_BATCH + OUTER_BATCH) + STATS_BATCH)


def plan(rounds, when, steps, share, train_size):
    """[{'lists', 'presentations', 'adapter', 'steps', 'merge'}], merging paid
    from the same total. `presentations` and `adapter` are training images per
    agent; `steps` learn lambda.

    Adapters get `share` of the budget of the round that ends in the merge.
    `steps` is for a full generation; the shorter first stage gets its part.
    Local training since the previous merge shrinks evenly to make room.
    """
    out, previous = [], None
    full = max(cost for cost, _ in rounds)
    for i, (cost, lists) in enumerate(rounds):
        previous = follow(previous, lists) if previous else lists
        out.append({'lists': previous, 'cost': cost,
                    'merge': when == 'every' or i == len(rounds) - 1})
    group = []
    for r in out:
        group.append(r)
        if not r['merge']:
            continue
        total = sum(g['cost'] for g in group) * train_size
        agents = len(r['lists'])
        r['adapter'] = max(1, int(round(share * r['cost'] * train_size / agents)))
        r['steps'] = max(1, int(round(steps * r['cost'] / full)))
        merging = lambda_cost(agents, r['steps']) + agents * r['adapter']
        if merging >= total:
            raise SystemExit(
                f'[metamerge] one merge costs {merging / train_size:.1f} of the '
                f'{total / train_size:.1f} budget before it. Lower '
                f'--merge-steps or --adapter-share.')
        for g in group:
            g['presentations'] = max(1, int(round(
                g.pop('cost') * train_size * (1 - merging / total)
                / len(g['lists']))))
        group = []
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run(args, data, budget, rounds, source, evaluators, logger):
    """Three views: "agents" (before merging), "merged" (the backbone with each
    agent's adapter and head; val_routed_overall is the with-hint score) and
    "nohint" (the same networks behind Router, one prediction per image)."""
    state = load_backbone(source['backbone_dir'], args.arch, args.device)
    if state is None:
        raise SystemExit(f'[metamerge] no {args.arch} weights in '
                         f'{source["backbone_dir"]}.')
    first = build_model(args, data.num_classes)
    first.load_state_dict(state, strict=False)
    reset_classifier(first)
    head = classifier_name(first)

    pool = TrainPool(data, args.device)
    schedule = plan(rounds, args.merge_when, args.merge_steps, args.adapter_share,
                    budget.train_set_size)
    agents = [copy.deepcopy(first) for _ in range(args.pop_size)]
    budget.spend_samples('phase_a', budget.train_set_size * source['backbone_cost'])

    everything = torch.arange(len(pool.labels), device=args.device)
    scaler = GradScaler(enabled=str(args.device).startswith('cuda'))
    val_loader = data.val_loader()
    for ev in evaluators.values():
        ev.phase_start = args.pretrain_budget

    def recalibrated(model):
        budget.count_forward_train(1)
        return reset_bn_stats(copy.deepcopy(model), pool.batches(
            everything, len(everything), args.pretrain_batch_size)).eval()

    def evaluate(view, models, step, final):
        extra = {'final': True} if final else {}
        if view != 'nohint':
            val = [evaluate_all_classes(m, val_loader, args.num_classes)[0]
                   for m in models]
            extra.update(val_per_class=val, certificates=certify_population(
                val, top_frac=args.certify_top_frac, floor=args.certify_floor,
                num_classes=args.num_classes))
        return evaluators[view].record(models, step=step, step_kind='round',
                                       **extra)

    start, networks = first, None
    for i, r in enumerate(schedule):
        for agent, classes in zip(agents, r['lists']):
            local_train(agent, pool.batches(pool.of_classes(classes),
                                            r['presentations'],
                                            args.pretrain_batch_size), scaler)
        budget.spend_samples('agents', r['presentations'] * len(agents))
        final = i == len(schedule) - 1
        ev = evaluators['agents']
        due = final or ev.due()
        while ev.due():
            ev.next_watermark += ev.eval_interval
        row = {'stage': 'metamerge_round', 'round': i, 'classes': r['lists'],
               'presentations_per_agent': r['presentations'], 'merged': r['merge']}
        if due or r['merge']:
            print(f'[round {i + 1}/{len(schedule)}] budget {budget.spent:.2f}',
                  flush=True)
            ready = [recalibrated(a) for a in agents]
        if due:
            evaluate('agents', ready, i + 1, final)

        if r['merge']:
            tasks = [pool.of_classes(c) for c in r['lists']]
            teachers = [features_only(m) for m in ready]
            net = features_only(with_adapters(start))
            origin = flat(features_only(start))
            change = torch.stack([flat(t) for t in teachers]) - origin
            lambdas, losses = learn_lambda(net, origin, change, teachers, tasks,
                                           pool, r['steps'])
            budget.spend_samples('merge_lambda',
                                 lambda_cost(len(agents), r['steps']))
            with torch.no_grad():
                weights = unflatten(net, origin + lambdas @ change)
                for name, p in net.named_parameters():
                    if name in weights:
                        p.copy_(weights[name])
            net = recalibrated(net)

            networks = []
            for agent, teacher, index in zip(agents, teachers, tasks):
                full = train_adapter(net, teacher, index, pool, r['adapter'])
                budget.spend_samples('merge_adapters', r['adapter'])
                setattr(full, head, copy.deepcopy(getattr(agent, head)))
                networks.append(full.eval())
            row.update(adapter_presentations=r['adapter'],
                       lambdas=[round(v, 5) for v in lambdas.tolist()],
                       meta_loss_first=sum(losses[:20]) / len(losses[:20]),
                       meta_loss_last=sum(losses[-20:]) / len(losses[-20:]))
            if due:
                hint = evaluate('merged', networks, i + 1, final)
                none = evaluate('nohint', [Router(networks)], i + 1, final)
                print(f'[metamerge] no hint {none["best_agent_overall"]:.4f}   '
                      f'with hint {hint["val_routed_overall"]:.4f}', flush=True)
            if not final:
                # The next generation: merged backbone, own head, no adapters.
                merged = {n: v for n, v in net.state_dict().items()
                          if not is_adapter(n)}
                start = copy.deepcopy(first)
                start.load_state_dict(merged, strict=False)
                heads = [getattr(a, head) for a in agents]
                agents = [copy.deepcopy(start) for _ in agents]
                for agent, own in zip(agents, heads):
                    setattr(agent, head, own)

        row['budget'] = round(budget.spent, 4)
        logger.log_train(row)

    size = sum(p.numel() for p in first.parameters())
    shared = {n for n, _ in networks[0].named_parameters()
              if not is_adapter(n) and not n.startswith(head + '.')}
    total = (sum(p.numel() for n, p in networks[0].named_parameters() if n in shared)
             + sum(p.numel() for m in networks for n, p in m.named_parameters()
                   if n not in shared))
    print(f'[metamerge] size: {total / 1e6:.2f}M parameters, one agent is '
          f'{size / 1e6:.2f}M')
    path = os.path.join(args.run_dir, f'{args.arch}_metamerged.pth.tar')
    torch.save([{k: v.cpu() for k, v in m.state_dict().items()}
                for m in networks], path)
    print(f'[metamerge] merged networks -> {path}')
    print(budget.report())
    return networks
