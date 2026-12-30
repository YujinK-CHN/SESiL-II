"""
Checks for the meta-learning baselines. Run: python -m metalearn.verify

  1. augment() equals sesil.data.TRAIN_TRANSFORM for the same flip and crop.
  2. Reptile with lr 1 is the plain average of the agents; with lr 0.25 it
     moves a quarter of the way.
  3. batches(): exact count, whole passes before repeats, right classes only.
  4. build_rounds(): the stages' marks are hit exactly, with their own classes.
  5. resolve/read_source(): reads a run; refuses a wrong seed, an unfinished
     run and a doubled log.
  6. SESiL's own code does not import this package.
  7. Morph: similarity against a plain loop; partner counts, limits and bias
     towards dissimilar agents; averaging; class lists follow their agent.
  8. MetaMerging: first weights are the plain average; the learned-weight
     gradient matches finite differences; zero adapters change nothing; adapter training changes only the
     adapters and helps; the router; merging is paid from the same budget.
  9. MetaMerging end to end on a toy population, both --merge-when modes.
 10. measures: current / earlier / all against hand-worked values.
 11. MFEA-ML: SBX and mutation, ranks within tasks, selection, rows across a
     change of the world, decoding, Algorithm 4 labels, the budget plan, the
     FNN, and a small run end to end.
 12. 64x64 datasets: augment() at 64x64 with an 8-pixel border equals its
     training transform; TrainPool takes the dataset's settings. For each of
     RESISC45 and SUN397 that is built (python -m datasets.<name>): split
     sizes, every class in validation, image shapes on both data paths, and
     ResNet20x4 on 64x64.
"""

import copy
import glob
import json
import os
import sys
import tempfile
import types

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils import reset_bn_stats, set_seed  # noqa: E402  (needs ROOT on the path)


def refused(fn, *a):
    try:
        fn(*a)
    except SystemExit:
        return True
    return False


def fake_pool(n=120, classes=4):
    from metalearn.core import TrainPool
    rng = np.random.default_rng(0)
    # Odd positions are "validation" and carry a label no task may ever see.
    data = types.SimpleNamespace(
        train_idx=np.arange(0, n, 2),
        train_dset=types.SimpleNamespace(
            data=rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8),
            targets=[classes if i % 2 else (i // 2) % classes for i in range(n)]))
    return TrainPool(data, 'cpu')


def fake_model():
    return nn.Sequential(nn.Conv2d(3, 4, 4, stride=4), nn.BatchNorm2d(4),
                         nn.Flatten(), nn.Linear(4 * 64, 4))


def check_augment():
    import torchvision.transforms.functional as TF
    from PIL import Image
    from metalearn.core import augment
    from sesil.data import normalize
    raw = np.random.default_rng(1).integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
    flip = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.bool)
    dy, dx = torch.tensor([0, 8, 4, 3, 0, 7]), torch.tensor([8, 0, 4, 5, 1, 2])
    got = augment(torch.as_tensor(raw), flip, dy, dx)
    want = []
    for i in range(6):
        im = Image.fromarray(raw[i])
        im = TF.hflip(im) if flip[i] else im
        im = TF.crop(TF.pad(im, 4), int(dy[i]), int(dx[i]), 32, 32)
        want.append(normalize(TF.to_tensor(im)))
    err = float((got - torch.stack(want)).abs().max())
    return err < 1e-5, err


def check_reptile():
    from metalearn.core import MetaLearner
    pool, errs, moved = fake_pool(), [], []
    for lr in (1.0, 0.25):
        torch.manual_seed(0)
        phi = fake_model()
        before = copy.deepcopy(phi)
        agents = MetaLearner(phi, lr, 8, pool).round(
            [[0, 1], [2], [1, 3]], 24, keep=True)
        for p, b, *a in zip(phi.parameters(), before.parameters(),
                            *[m.parameters() for m in agents]):
            errs.append(float((p - (b + lr * (sum(a) / 3 - b))).abs().max()))
            moved.append(float((p - b).abs().max()))
    return max(errs) < 1e-6 and max(moved) > 1e-4, (max(errs), max(moved))


def check_batches():
    pool = fake_pool()
    index = pool.of_classes([1, 3])
    n = 2 * len(index) + 3
    labels = torch.cat([y for _, y in pool.batches(index, n, 7)])
    pool.labels = torch.arange(len(pool.labels))       # label = position
    picks = torch.cat([y for _, y in pool.batches(index, n, 7)]).tolist()
    whole = sorted(picks[:len(index)]) == sorted(index.tolist())
    ok = (len(labels) == n and set(labels.tolist()) == {1, 3} and whole
          and max(np.bincount(picks)) == 3)
    return ok, (len(labels), n, whole)


def check_rounds():
    from metalearn.source import build_rounds
    src = {'backbone_cost': 14.0, 'initial': [['init']],
           'generations': [(50.0, [['a']]), (80.0, [['b']])]}
    big = build_rounds(src, 20.0, 'replay', 30.0, 400)
    small = build_rounds(src, 20.0, 'replay', 4 / 3, 400)
    fixed = build_rounds(src, 20.0, 'fixed', 30.0, 400)
    cut = build_rounds(src, 20.0, 'replay', 30.0, 60)
    at, marks = 14.0, {}
    for cost, lists in small:
        at += cost
        marks[lists[0][0]] = round(at, 6)
    ok = ([(c, k[0][0]) for c, k in big] == [(6, 'init'), (30, 'a'), (30, 'b')]
          and marks == {'init': 20.0, 'a': 50.0, 'b': 80.0}
          and {k[0][0] for _, k in fixed} == {'init'} and len(cut) == 2
          and refused(build_rounds, src, 20.0, 'replay', 30.0, 10))
    return ok, (big, marks)


def check_source():
    from metalearn.source import read_source, resolve_source

    def dump(obj, *parts):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(obj, f)

    with tempfile.TemporaryDirectory() as root:
        run = os.path.join(root, 'exp[1]', 'seed3')
        cfg = {'method': 'sesil', 'pretrain_mode': 'ssl', 'seed': 3,
               'pop_size': 2, 'budget': 60.0, 'individual_budget': 10.0}
        for a in range(2):
            dump({'pretrain_subset': [a, 5]}, run, 'checkpoints', 'gen_0',
                 f'agent_{a:03d}', 'agent.json')
        dump({'cost': 14.0}, run, 'backbone', 'backbone.json')
        dump({'config': cfg}, run, 'config.json')
        rows = [{'stage': 'mutation', 'generation': 0, 'trained_on': [a, 7]}
                for a in range(2)]
        rows.append({'stage': 'society', 'generation': 0, 'budget': 50.0})

        def write(records):
            with open(os.path.join(run, 'train.jsonl'), 'w') as f:
                f.writelines(json.dumps(r) + '\n' for r in records)

        write(rows)
        parent = os.path.dirname(run)
        path, config = resolve_source(parent, 3)
        got = read_source(path, config)
        ok = (got['initial'] == [[0, 5], [1, 5]] and got['backbone_cost'] == 14.0
              and got['generations'] == [(50.0, [[0, 7], [1, 7]])])
        refusals = [refused(resolve_source, run, 0),
                    refused(resolve_source, parent, 0),
                    refused(read_source, path, {**cfg, 'budget': 400.0})]
        write(rows + rows)
        refusals.append(refused(read_source, path, config))
    return ok and all(refusals), (got, refusals)


def check_morph():
    import torch.nn.functional as F
    from metalearn.morph import average, choose_partners, follow, similarity
    models = []
    for s in range(6):
        torch.manual_seed(s)
        models.append(fake_model())
    sim = similarity(models)
    want = np.mean([float(F.cosine_similarity(p.flatten(), q.flatten(), dim=0))
                    for p, q in zip(models[0].parameters(), models[3].parameters())
                    if p.abs().sum() > 0 and q.abs().sum() > 0])
    same = abs(sim[0, 3] - want) < 1e-5 and np.allclose(np.diag(sim), 1)

    rng = np.random.default_rng(0)
    s = np.random.default_rng(1).uniform(0.8, 1.0, (20, 20))
    s = (s + s.T) / 2
    valid, biased, capped = True, [], True
    for _ in range(50):
        got = choose_partners(s, 2, 1, 500, rng)
        valid &= all(len(set(p)) == 3 and i not in p for i, p in enumerate(got))
        pure = choose_partners(s, 2, 0, 500, rng)
        load = np.bincount(np.concatenate(pure), minlength=20)
        # Only an agent left short, and filled at random, can exceed the limit.
        capped &= load.sum() == 40 and np.sort(load)[:-2].max() <= 2
        biased.append(np.mean([s[i, j] for i, p in enumerate(pure) for j in p]))
    off = s[~np.eye(20, dtype=bool)].mean()
    free = np.mean([s[i, j] for _ in range(50) for i, p in
                    enumerate(choose_partners(s, 0, 3, 500, rng)) for j in p])
    bias = np.mean(biased) < off - 0.03 and abs(free - off) < 0.01
    tight = choose_partners(s[:4, :4], 2, 1, 500, rng)
    valid &= all(len(set(p)) == 3 for p in tight)

    before = copy.deepcopy(models)
    with torch.no_grad():
        before[0][1].running_mean.fill_(3.0)
    new = average(before, [[1, 2], [0], [0], [4], [5], [3]])
    err = max(float((n - (a + b + c) / 3).abs().max()) for n, a, b, c in
              zip(new[0].parameters(), *[m.parameters() for m in before[:3]]))
    # Agent 1 must average agent 0's OLD weights, not its new ones.
    err = max(err, max(float((n - (a + b) / 2).abs().max()) for n, a, b in
                       zip(new[1].parameters(), *[m.parameters() for m in before[:2]])))
    buffers = torch.allclose(new[0][1].running_mean, torch.ones(4))

    kept = follow([[1, 2], [3, 4], [5]], [[5, 9], [1, 2, 7], [3, 8]])
    moved = kept == [[1, 2, 7], [3, 8], [5, 9]]
    detail = (same, valid, capped, bias, err, buffers, moved)
    return same and valid and capped and bias and err < 1e-6 and buffers and moved, detail


def toy_resnet():
    from models.resnets import resnet20
    return resnet20(w=0.5, num_classes=4)


def check_metamerge():
    """The loss contains an inner GRADIENT, which jumps at every ReLU kink, so
    finite differences are only meaningful with a smooth activation."""
    import torch.nn.functional as F
    relu = F.relu
    F.relu = lambda x: F.softplus(x, beta=10)
    try:
        return metamerge_parts()
    finally:
        F.relu = relu


def metamerge_parts():
    import torch.nn.functional as F
    import metalearn.metamerge as mm
    torch.manual_seed(0)
    pool = fake_pool(n=240)
    start = reset_bn_stats(toy_resnet(), pool.batches(torch.arange(120), 120, 40))
    agents = []
    for s in range(3):
        agents.append(copy.deepcopy(start))
        torch.manual_seed(s)
        with torch.no_grad():
            for p in agents[-1].parameters():
                p.add_(0.2 * p.std().nan_to_num(0) * torch.randn_like(p))
        # An uncalibrated random network has exploding features.
        reset_bn_stats(agents[-1], pool.batches(torch.arange(120), 120, 40))
    teachers = [mm.features_only(a).double() for a in agents]
    net = mm.features_only(mm.with_adapters(start)).double()
    origin = mm.flat(mm.features_only(start)).double()
    change = torch.stack([mm.flat(t) for t in teachers]) - origin

    # Weights before any learning: softplus(raw) = 1/K is the plain average.
    raw = torch.full((3,), float(np.log(np.expm1(1 / 3))), dtype=torch.float64)
    mean = torch.stack([mm.flat(t) for t in teachers]).mean(0)
    first = float((origin + F.softplus(raw) @ change - mean).abs().max())

    images = torch.cat([b for b, _ in
                        pool.batches(torch.arange(120), 120, 10)]).double()
    kinds = [type(m) for m in net.modules()]
    inner = [images[i * 8:i * 8 + 8] for i in range(3)]
    outer = [images[60 + i * 4:64 + i * 4] for i in range(3)]
    # Away from the symmetric start, with adapters that matter.
    with torch.no_grad():
        for n, p in net.named_parameters():
            if mm.is_adapter(n):
                p.add_(0.05 * torch.randn_like(p))
    raw = raw + torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64)

    def at(r):
        return mm.meta_gradient(net, origin, change, r, teachers, inner, outer,
                                images[:40])
    _, grad = at(raw)
    numeric = []
    for k in range(3):
        d = torch.zeros(3, dtype=torch.float64)
        d[k] = 1e-5
        numeric.append((at(raw + d)[0] - at(raw - d)[0]) / 2e-5)
    gap = float((grad - torch.tensor(numeric)).abs().max()
                / torch.tensor(numeric).abs().max())

    restored = kinds == [type(m) for m in net.modules()]

    plain = mm.features_only(mm.with_adapters(start))
    teacher = mm.features_only(agents[0])
    index = pool.of_classes([0, 1])
    fitted = mm.train_adapter(plain, teacher, index, pool, 20 * len(index))
    probe = images[:40].float()
    adapted, bare = mm.with_adapters(start).eval(), copy.deepcopy(start).eval()
    for n, p in adapted.named_parameters():
        if mm.is_adapter(n):
            nn.init.zeros_(p)
    with torch.no_grad():
        same = float((adapted(probe) - bare(probe)).abs().max())
    with torch.no_grad():
        before = F.mse_loss(plain(probe), teacher(probe)).item()
        after = F.mse_loss(fitted(probe), teacher(probe)).item()
    fixed = all(torch.equal(p, q) for (n, p), q in
                zip(plain.named_parameters(), fitted.parameters())
                if not mm.is_adapter(n))
    fixed &= all(torch.equal(p, q) for p, q in zip(plain.buffers(), fitted.buffers()))

    class Say(nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = nn.Parameter(torch.tensor(logits))

        def forward(self, x):
            return self.logits
    router = mm.Router([Say([[9., 0, 0], [0, 1, 0]]), Say([[0, 2., 0], [0, 0, 5.]])])
    routed = router(torch.zeros(2, 1)).argmax(-1).tolist() == [0, 2]

    rounds = [(6.0, [[0], [1]]), (30.0, [[1, 2], [0, 3]]), (30.0, [[0], [1, 2]])]
    spent = {}
    for when in ('end', 'every'):
        p = mm.plan(rounds, when, 100, 0.25, 10000)
        merging = sum(mm.lambda_cost(2, r['steps']) + 2 * r['adapter']
                      for r in p if r['merge'])
        spent[when] = (sum(r['merge'] for r in p),
                       (sum(2 * r['presentations'] for r in p) + merging) / 10000)
    paid = (spent['end'][0], spent['every'][0]) == (1, 3) and all(
        abs(v[1] - 66) < 0.01 for v in spent.values())
    paid &= [(r['adapter'], r['steps']) for r in p] == [
        (7500, 20), (37500, 100), (37500, 100)]
    paid &= refused(mm.plan, rounds, 'every', 5000, 0.25, 10000)
    detail = (first, gap, same, restored, before, after, fixed, routed, spent)
    return (first < 1e-12 and gap < 1e-6 and restored and same < 1e-5 and after < before and fixed and routed
            and paid), detail


def check_metamerge_run():
    import metalearn.metamerge as mm
    from sesil.budget import BudgetTracker
    from sesil.evaluator import Evaluator
    from sesil.logging import RunLogger
    from sesil.pretrain import build_model
    from torch.utils.data import DataLoader, TensorDataset
    rng = np.random.default_rng(0)
    labels = np.arange(400) % 4
    # Classes differ by colour, so a few steps are enough to learn them.
    tint = np.array([[200, 40, 40], [40, 200, 40], [40, 40, 200], [200, 200, 40]])
    images = np.clip(tint[labels][:, None, None] + rng.integers(-30, 30, (400, 32, 32, 3)),
                     0, 255).astype(np.uint8)
    from sesil.data import normalize
    as_x = torch.stack([normalize(torch.as_tensor(i).permute(2, 0, 1).float() / 255)
                        for i in images])
    held = DataLoader(TensorDataset(as_x[320:], torch.as_tensor(labels[320:])), 40)
    data = types.SimpleNamespace(
        train_idx=np.arange(320), num_classes=4,
        train_dset=types.SimpleNamespace(data=images, targets=labels.tolist()),
        val_loader=lambda: held, test_loader=lambda: held)
    results = {}
    for when in ('end', 'every'):
        with tempfile.TemporaryDirectory() as root:
            set_seed(0)
            args = types.SimpleNamespace(
                model_name='resnet20', model_width=1, device='cpu', pop_size=3,
                arch='resnet20x1', merge_when=when, merge_steps=3,
                adapter_share=0.25, pretrain_budget=20.0, pretrain_batch_size=40,
                num_classes=4, certify_top_frac=0.5, certify_floor=0.5,
                run_dir=root, dataset='cifar100')
            net = build_model(args, 4)
            budget = BudgetTracker(60, 320, 80)
            logger = RunLogger(root)
            evs = {v: Evaluator(held, 4, 1.0, RunLogger(os.path.join(root, v)), budget)
                   for v in ('agents', 'merged', 'nohint')}
            keep = mm.load_backbone
            mm.load_backbone = lambda *a: net.state_dict()
            try:
                mm.run(args, data, budget,
                       [(6.0, [[0, 1], [2], [3]]), (12.0, [[0, 1], [2, 3], [3, 1]])],
                       {'backbone_dir': '', 'backbone_cost': 14.0}, evs, logger)
            finally:
                mm.load_backbone = keep
                for each in (logger, *[e.logger for e in evs.values()]):
                    each.close()
            rows = {v: [json.loads(line) for line in
                        open(os.path.join(root, v, 'eval.jsonl'))] for v in evs}
            results[when] = (
                len(rows['agents']), len(rows['merged']), len(rows['nohint']),
                round(budget.spent, 2), rows['agents'][-1]['val_routed_overall'],
                rows['merged'][-1]['val_routed_overall'],
                rows['nohint'][-1]['best_agent_overall'])
    ok = (results['end'][:3] == (2, 1, 1) and results['every'][:3] == (2, 2, 2)
          and all(abs(r[3] - 32) < 0.05 and r[5] > 0.5 for r in results.values()))
    return ok, results


def check_measures():
    from metalearn.measures import measure, world
    stages = world({'initial': [[0], [1]],
                    'generations': [(50.0, [[0, 1], [2]]), (80.0, [[2], [3]])]}, 20.0)
    ok = stages == [(20.0, [0, 1], []), (50.0, [0, 1, 2], []), (80.0, [2, 3], [0, 1])]

    def at(budget, *acc):
        return {'budget': budget, 'per_class_oracle': list(acc),
                'ensemble_max_confidence': 0.1,
                'ensemble_soft_certified_norm': 0.2}
    got = measure([at(0.0, 9, 9, 9, 9), at(20.0, 1, .5, 0, 0),
                   at(50.3, .6, .6, .9, 0), at(70.0, 0, 0, 0, 0),
                   at(80.0, .2, .4, .8, .6)], stages)
    want = {0: {'current': .75, 'all': .375, 'no_hint': .1, 'cnsv': .2},
            1: {'current': .7, 'all': .525, 'no_hint': .1, 'cnsv': .2},
            2: {'current': .7, 'all': .5, 'no_hint': .1, 'cnsv': .2,
                'earlier': .3}}
    ok = ok and got.keys() == want.keys() and all(
        got[s].keys() == want[s].keys()
        and all(abs(got[s][m] - v) < 1e-9 for m, v in want[s].items()) for s in want)
    return ok, (stages, got)


def check_mfea_ml():
    """MFEA-ML: operators, ranks, selection, rows, decoding, Algorithm 4,
    the budget plan, the FNN, and a small run end to end on separable features."""
    import metalearn.mfea_ml as ml
    from sesil.budget import BudgetTracker
    from sesil.logging import RunLogger
    out = {}
    gen = torch.Generator().manual_seed(0)

    # SBX keeps children in [0, 1] and, before clipping, their mean is the parents'.
    p1, p2 = torch.rand(500, 30, generator=gen), torch.rand(500, 30, generator=gen)
    c1, c2 = ml.sbx(p1, p2, 2.0, gen)
    inside = bool(((c1 >= 0) & (c1 <= 1) & (c2 >= 0) & (c2 <= 1)).all())
    free = ((c1 > 0) & (c1 < 1) & (c2 > 0) & (c2 < 1))
    mean = float(((c1 + c2 - p1 - p2).abs() * free).max())
    m = ml.polynomial_mutation(p1, 5.0, gen)
    changed = float((m != p1).float().mean())
    out['operators'] = inside and mean < 1e-5 and bool(((m >= 0) & (m <= 1)).all()) \
        and abs(changed - 1 / 30) < 0.01

    # Ranks are within each task; selection keeps the best scalar fitnesses.
    loss = torch.tensor([0.5, 0.1, 0.9, 0.3, 0.2, 0.8])
    skill = torch.tensor([0, 0, 0, 1, 1, 1])
    phi = ml.scalar_fitness(loss, skill)
    out['ranks'] = torch.allclose(phi, torch.tensor([1 / 2, 1, 1 / 3, 1 / 2, 1, 1 / 3]))
    keep = set(ml.select_best(phi, 4, gen).tolist())
    out['select'] = keep == {0, 1, 3, 4}

    # A kept class keeps its row; a new class takes the lowest free row.
    r0 = ml.assign_rows(None, [7, 3, 9], 5)
    r1 = ml.assign_rows(r0, [9, 4, 7, 5], 5)
    out['rows'] = r0 == {7: 0, 3: 1, 9: 2} and r1 == {9: 2, 4: 1, 7: 0, 5: 3}

    # Decoding equals a plain linear layer built by hand.
    width = 4
    x = torch.rand(3, (width + 1) * 5, generator=gen)
    feats = torch.randn(6, width, generator=gen)
    z = ml.logits_of(x, [2, 0], feats, 1.5)
    block = x.view(3, 5, width + 1)
    w = -1.5 + 3 * block
    want = torch.stack([feats @ w[n, [2, 0], :width].T + w[n, [2, 0], width]
                        for n in range(3)])
    out['decode'] = float((z - want).abs().max()) < 1e-5

    # Algorithm 4: <pi, pj> labelled by oi, <pj, pi> by oj.
    xs = torch.arange(8.).view(4, 2)
    inp, lab = ml.training_pairs(xs, [(0, 3, 1, 2)],
                                 torch.tensor([False, True, False, False]))
    out['labels'] = inp.float().tolist() == [[0, 1, 6, 7], [6, 7, 0, 1]] \
        and lab.tolist() == [1, 0]

    # The plan never runs a generation past a change of the world.
    per = ml.plan([20.0, 50.0, 80.0], 14.0, 400.0, 400, 1000 / 3 / 45000)
    spent, ok = 14.0, True
    for mark, g in zip([20.0, 50.0, 80.0], per):
        spent += (g + 1) * 400 * 1000 / 3 / 45000
        ok &= spent <= mark + 1e-9 and spent + 400 * 1000 / 3 / 45000 > mark
    out['plan'] = ok and per == [1, 9, 9]

    # The FNN learns a rule it can see: label 1 when the first parent's first
    # variable is above one half.
    args = types.SimpleNamespace(fnn_hidden=(1.0,), fnn_lr=1e-2, fnn_batch=64,
                                 fnn_epochs=200, fnn_patience=10)
    xin = torch.rand(600, 8, generator=gen)
    net, info = ml.train_net([xin.half()], [(xin[:, 0] > 0.5).long()], 4, args, gen)
    prob = ml.transfer_probability(net, torch.tensor([[0.9, .5, .5, .5]]),
                                   torch.tensor([[0.1, .5, .5, .5]]))
    out['fnn'] = info['test_acc'] > 0.9 and 0.0 < float(prob) < 1.0

    # End to end: 3 tasks over 6 classes whose features are well separated.
    n_cls, width = 6, 8
    centres = torch.randn(n_cls, width, generator=gen) * 3

    def split(n):
        y = torch.arange(n) % n_cls
        return centres[y] + torch.randn(n, width, generator=gen), y
    feats = {'train': split(1200), 'val': split(300), 'test': split(300)}
    stages = [(20.0, [[0, 1], [2, 3], [4, 5]]),
              (50.0, [[1, 2], [3, 4], [5, 0]]),
              (80.0, [[1, 2, 3], [3, 4], [5, 0, 1]])]
    with tempfile.TemporaryDirectory() as root:
        args = types.SimpleNamespace(
            seed=0, per_task=6, eval_images=100, bound=2.0, k=0.1, eta_c=2.0,
            eta_m=5.0, fnn_hidden=(1.0,), fnn_lr=1e-3, fnn_batch=64,
            fnn_epochs=20, fnn_patience=3, budget=80.0, num_classes=n_cls,
            certify_top_frac=0.3, certify_floor=0.5)
        budget = BudgetTracker(total=80.0, train_set_size=1200)
        budget.spend_samples('phase_a', 1200 * 14.0)
        log = RunLogger(os.path.join(root, 'run'))
        view = RunLogger(os.path.join(root, 'run', 'population'))
        ev = ml.PopulationEvaluator(test_loader=None, num_classes=n_cls,
                                    eval_interval=10, logger=view, budget=budget)
        ml.evolve(args, feats, stages, 14.0, budget, ev, log)
        log.close()
        view.close()
        with open(os.path.join(root, 'run', 'population', 'eval.jsonl')) as f:
            recs = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(root, 'run', 'train.jsonl')) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    gens = [r for r in rows if r.get('stage') == 'generation']
    marks = [20.0, 50.0, 80.0]
    out['run'] = (len(recs) == 3 and recs[-1]['final']
                  and all(r['n_agents'] == 18 for r in recs)
                  and all(m - 0.5 < r['budget'] <= m + 1e-6 for r, m in zip(recs, marks))
                  and any(g['guided'] for g in gens)
                  and any('fnn' in g for g in gens)
                  and recs[-1]['oracle_overall'] > 0.5)
    return all(out.values()), out


def check_datasets64():
    import torchvision.transforms.functional as TF
    from PIL import Image
    from metalearn.core import TrainPool, augment
    from sesil.data import image_spec, make_normalize
    spec = image_spec('resisc45')
    out = {}
    raw = np.random.default_rng(2).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    flip = torch.tensor([0, 1, 0, 1, 1], dtype=torch.bool)
    dy, dx = torch.tensor([0, 16, 8, 3, 11]), torch.tensor([16, 0, 8, 13, 1])
    got = augment(torch.as_tensor(raw), flip, dy, dx, pad=8,
                  mean=spec['mean'], std=spec['std'])
    norm = make_normalize(spec['mean'], spec['std'])
    want = []
    for i in range(5):
        im = Image.fromarray(raw[i])
        im = TF.hflip(im) if flip[i] else im
        im = TF.crop(TF.pad(im, 8), int(dy[i]), int(dx[i]), 64, 64)
        want.append(norm(TF.to_tensor(im)))
    out['augment_err'] = float((got - torch.stack(want)).abs().max())

    data = types.SimpleNamespace(
        train_idx=np.arange(40), image=spec,
        train_dset=types.SimpleNamespace(
            data=np.random.default_rng(3).integers(0, 256, (40, 64, 64, 3), dtype=np.uint8),
            targets=[i % 4 for i in range(40)]))
    pool = TrainPool(data, 'cpu')
    x, _ = next(pool.batches(pool.of_classes([0, 1]), 20, 20))
    out['pool'] = pool.pad == 8 and tuple(x.shape) == (20, 3, 64, 64)
    ok = out['augment_err'] < 1e-5 and out['pool']

    # Each 64x64 dataset that has been built: (name, classes, (train, val,
    # test) after the split, fewest validation images any class may have).
    for name, n_cls, sizes, min_val in (('resisc45', 45, (22680, 2520, 6300), 40),
                                        ('sun397', 397, (17865, 1985, 19850), 4)):
        if not os.path.exists(os.path.join(ROOT, 'data', name, f'{name}_64.npz')):
            out[name] = 'not built, skipped'
            continue
        res = _check_built(name, n_cls)
        out[name] = res
        ok = (ok and res['sizes'] == sizes and res['val_per_class'][0] >= min_val
              and res['shapes'] == ((3, 64, 64), (3, 64, 64))
              and res['merge_side'] and res['logits'] == (4, n_cls))
    return ok, out


def _check_built(name, n_cls):
    """Split sizes, validation per class, shapes on both data paths, logits."""
    from sesil.data import DataBundle
    from sesil.pretrain import build_model
    import utils
    args = types.SimpleNamespace(dataset=name, data_dir=os.path.join(ROOT, 'data'),
                                 val_fraction=0.1, seed=0, pretrain_batch_size=50,
                                 pretrain_workers=0, model_name='resnet20',
                                 model_width=4, device='cpu')
    bundle = DataBundle(args, download=False)
    val_y = np.asarray(bundle.train_dset.targets)[bundle.val_idx]
    per_class = np.bincount(val_y, minlength=n_cls)
    img, _ = bundle.train_dset[0]
    timg, _ = bundle.test_dset[0]
    res = {'sizes': (bundle.train_size, bundle.val_size, bundle.test_size),
           'val_per_class': (int(per_class.min()), int(per_class.max())),
           'shapes': (tuple(img.shape), tuple(timg.shape))}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        merged = utils.prepare_data({'name': name}, device='cpu')
    finally:
        os.chdir(cwd)
    mx, _ = next(iter(merged['test']['full']))
    tx = torch.stack([bundle.test_dset[i][0] for i in range(len(mx))])
    res['merge_side'] = (len(merged['test']['class_names']) == n_cls
                         and float((mx - tx).abs().max()) < 1e-6)
    model = build_model(args, n_cls).eval()
    with torch.no_grad():
        res['logits'] = tuple(model(tx[:4]).shape)
    return res
    from sesil.data import DataBundle
    from sesil.pretrain import build_model
    import utils
    args = types.SimpleNamespace(dataset='resisc45', data_dir=os.path.join(ROOT, 'data'),
                                 val_fraction=0.1, seed=0, pretrain_batch_size=50,
                                 pretrain_workers=0, model_name='resnet20',
                                 model_width=4, device='cpu')
    bundle = DataBundle(args, download=False)
    val_y = np.asarray(bundle.train_dset.targets)[bundle.val_idx]
    per_class = np.bincount(val_y, minlength=45)
    img, _ = bundle.train_dset[0]
    timg, _ = bundle.test_dset[0]
    out['sizes'] = (bundle.train_size, bundle.val_size, bundle.test_size)
    out['val_per_class'] = (int(per_class.min()), int(per_class.max()))
    out['shapes'] = (tuple(img.shape), tuple(timg.shape))
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        merged = utils.prepare_data({'name': 'resisc45'}, device='cpu')
    finally:
        os.chdir(cwd)
    mx, _ = next(iter(merged['test']['full']))
    tx = torch.stack([bundle.test_dset[i][0] for i in range(len(mx))])
    out['merge_side'] = (len(merged['test']['class_names']) == 45
                         and float((mx - tx).abs().max()) < 1e-6)
    model = build_model(args, 45).eval()
    with torch.no_grad():
        out['logits'] = tuple(model(tx[:4]).shape)
    ok = (ok and out['sizes'] == (22680, 2520, 6300)
          and out['val_per_class'][0] >= 40 and (per_class > 0).all()
          and out['shapes'] == ((3, 64, 64), (3, 64, 64))
          and out['merge_side'] and out['logits'] == (4, 45))
    return ok, out


def check_isolation():
    files = [os.path.join(ROOT, f) for f in ('main.py', 'config.py', 'utils.py')]
    files += glob.glob(os.path.join(ROOT, 'sesil', '**', '*.py'), recursive=True)
    bad = []
    for path in files:
        with open(path, encoding='utf-8') as f:
            if 'metalearn' in f.read():
                bad.append(path)
    return not bad, bad


def main():
    failed = 0
    for fn in (check_augment, check_reptile, check_batches,
               check_rounds, check_source, check_morph, check_metamerge,
               check_metamerge_run, check_measures, check_mfea_ml,
               check_datasets64, check_isolation):
        ok, detail = fn()
        print(f'{"PASS" if ok else "FAIL"}  {fn.__name__}'
              + ('' if ok else f'  {detail}'))
        failed += not ok
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
