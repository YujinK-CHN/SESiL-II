"""
Reptile over a population of class-subset tasks.

One shared model phi. Each meta-round:

    adapt    every agent starts at phi and trains on its own classes
    update   phi <- phi + lr * mean_i(phi_i - phi)

Nichol et al. 2018 (arXiv 1803.02999), batched version. With lr = 1 and equal
training per agent this is FedAvg.

Two things are evaluated, at no extra training cost: phi itself ("shared"),
and the agents as they stand after adapting ("adapted").

Local training matches sesil.mutation.mutate: Adam at 1e-3, cross-entropy over
all classes, the same batch size and augmentation, mixed precision. It is
written here because train_logits steps its LR schedule with the loss value:
harmless over the 135 steps of a SESiL round, but it would cut the learning
rate to a fraction in rounds of a few steps.
"""

import copy
import os

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

from sesil.certificate import certify_population
from sesil.data import CIFAR_MEAN, CIFAR_STD
from sesil.fitness import evaluate_all_classes
from sesil.pretrain import build_model, load_backbone
from sesil.ssl import reset_classifier
from utils import reset_bn_stats

INNER_LR = 1e-3


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def augment(images, flip, dy, dx, pad=4, mean=CIFAR_MEAN, std=CIFAR_STD):
    """uint8 [B, S, S, 3] -> normalised [B, 3, S, S].

    Flip, then crop from a `pad`-pixel zero border: sesil.data's training
    transform for the dataset. `dy`, `dx` in 0..2*pad are the crop's corner.
    The defaults are CIFAR's.
    """
    x = images.permute(0, 3, 1, 2).float() / 255
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    side = x.shape[-1]
    x = F.pad(x, (pad, pad, pad, pad))
    grid = torch.arange(side, device=x.device)
    rows = (dy[:, None] + grid)[:, None, :, None]
    cols = (dx[:, None] + grid)[:, None, None, :]
    b = torch.arange(len(x), device=x.device)[:, None, None, None]
    ch = torch.arange(3, device=x.device)[None, :, None, None]
    x = x[b, ch, rows, cols]
    mean = x.new_tensor(mean)[None, :, None, None] / 255
    std = x.new_tensor(std)[None, :, None, None] / 255
    return (x - mean) / std


class TrainPool:
    """The training split, held on the device. Never contains validation."""

    def __init__(self, data, device):
        index = torch.as_tensor(data.train_idx)
        self.images = torch.as_tensor(data.train_dset.data)[index].to(device)
        self.labels = torch.as_tensor(data.train_dset.targets)[index].to(device)
        self.device = device
        image = getattr(data, 'image', None) or {
            'pad': 4, 'mean': CIFAR_MEAN, 'std': CIFAR_STD}
        self.pad = image['pad']
        self.norm = {'pad': image['pad'], 'mean': image['mean'],
                     'std': image['std']}

    def augment(self, pick, flip, dy, dx):
        """augment() of the images at `pick`, with this dataset's settings."""
        return augment(self.images[pick], flip, dy, dx, **self.norm)

    def of_classes(self, classes):
        """Positions of every training image of these classes."""
        keep = torch.as_tensor(list(classes), device=self.device)
        return torch.isin(self.labels, keep).nonzero(as_tuple=True)[0]

    def batches(self, index, n, batch_size):
        """`n` presentations of `index`, reshuffled on every pass."""
        order = []
        while n > 0:
            perm = index[torch.randperm(len(index), device=self.device)][:n]
            order.append(perm)
            n -= len(perm)
        corners = 2 * self.pad + 1
        for pick in torch.cat(order).split(batch_size):
            b = len(pick)
            yield (self.augment(pick,
                                torch.rand(b, device=self.device) < 0.5,
                                torch.randint(0, corners, (b,), device=self.device),
                                torch.randint(0, corners, (b,), device=self.device)),
                   self.labels[pick])


# --------------------------------------------------------------------------- #
# The algorithm
# --------------------------------------------------------------------------- #

def local_train(model, batches, scaler):
    """Plain training on one agent's data. Also used by metalearn/morph.py."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=INNER_LR)
    for images, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=scaler.is_enabled()):
            loss = F.cross_entropy(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


class Mean:
    """Running mean of lists of tensors."""

    def __init__(self):
        self.total, self.n = None, 0

    def add(self, tensors):
        if self.total is None:
            self.total = [t.detach().clone() for t in tensors]
        else:
            for a, t in zip(self.total, tensors):
                a.add_(t.detach())
        self.n += 1

    def value(self):
        return [t / self.n for t in self.total]


def float_buffers(model):
    """BatchNorm running statistics (the step counters are integers)."""
    return [b for b in model.buffers() if b.is_floating_point()]


class MetaLearner:
    """phi, and how one round of adapted agents moves it."""

    def __init__(self, phi, meta_lr, batch_size, pool):
        self.phi, self.meta_lr = phi, float(meta_lr)
        self.batch_size, self.pool = batch_size, pool
        # One scaler for the run: a fresh one skips its first steps while it
        # finds a workable scale.
        self.scaler = GradScaler(enabled=str(pool.device).startswith('cuda'))

    def round(self, class_lists, presentations, keep=False):
        """One meta-round. Returns the adapted agents if `keep`."""
        weights, buffers, kept = Mean(), Mean(), []
        for classes in class_lists:
            agent = copy.deepcopy(self.phi)
            local_train(agent, self.pool.batches(self.pool.of_classes(classes),
                                                 presentations, self.batch_size),
                        self.scaler)
            weights.add(list(agent.parameters()))
            buffers.add(float_buffers(agent))
            if keep:
                kept.append(agent)

        with torch.no_grad():
            for p, target in zip(self.phi.parameters(), weights.value()):
                p.add_(self.meta_lr * (target - p))
            for b, mean in zip(float_buffers(self.phi), buffers.value()):
                b.copy_(mean)
        return kept


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run(args, data, budget, rounds, source, evaluators, logger):
    """Train phi over `rounds`, evaluating both views at each watermark."""
    phi = build_model(args, data.num_classes)
    state = load_backbone(source['backbone_dir'], args.arch, args.device)
    if state is None:
        raise SystemExit(f'[meta] no {args.arch} weights in '
                         f'{source["backbone_dir"]}.')
    phi.load_state_dict(state, strict=False)
    reset_classifier(phi)
    budget.spend_samples('phase_a', budget.train_set_size * source['backbone_cost'])

    pool = TrainPool(data, args.device)
    everything = torch.arange(len(pool.labels), device=args.device)
    learner = MetaLearner(phi, args.meta_lr, args.pretrain_batch_size, pool)
    val_loader = data.val_loader()

    def ready(model):
        """BatchNorm recalibrated on the train split, as SESiL's agents are."""
        model = copy.deepcopy(model)
        budget.count_forward_train(1)
        return reset_bn_stats(model, pool.batches(
            everything, len(everything), args.pretrain_batch_size))

    def evaluate(adapted, step, final):
        views = {'shared': [ready(learner.phi)],
                 'adapted': [ready(m) for m in adapted]}
        for name, models in views.items():
            val = [evaluate_all_classes(m, val_loader, args.num_classes)[0]
                   for m in models]
            extra = {'val_per_class': val}
            if name == 'adapted':
                extra['certificates'] = certify_population(
                    val, top_frac=args.certify_top_frac,
                    floor=args.certify_floor, num_classes=args.num_classes)
            record = (evaluators[name].record if final
                      else evaluators[name].maybe_record)
            if final:
                extra['final'] = True
            record(models, step=step, step_kind='round', **extra)

    for i, (cost, class_lists) in enumerate(rounds):
        presentations = int(round(cost / len(class_lists) * budget.train_set_size))
        total = presentations * len(class_lists)
        after = budget.spent + total / budget.train_set_size
        final = i == len(rounds) - 1
        if i == 0:
            # Where the source's pretraining ends: plot_results' dashed line.
            for ev in evaluators.values():
                ev.phase_start = args.pretrain_budget
        due = final or after >= evaluators['adapted'].next_watermark

        adapted = learner.round(class_lists, presentations, keep=due)
        budget.spend_samples('meta', total)
        logger.log_train({'stage': 'meta_round', 'round': i,
                          'budget': round(budget.spent, 4),
                          'presentations_per_agent': presentations,
                          'classes': class_lists})
        if due:
            print(f'[round {i + 1}/{len(rounds)}] budget {budget.spent:.2f}',
                  flush=True)
            evaluate(adapted, i + 1, final)

    path = os.path.join(args.run_dir, f'{args.arch}_shared.pth.tar')
    torch.save({k: v.cpu() for k, v in learner.phi.state_dict().items()}, path)
    print(f'[meta] shared model -> {path}')
    print(budget.report())
    return learner.phi
