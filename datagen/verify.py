"""
Checks for the dataset generator (datagen/pairs.py). Run: python -m datagen.verify

  1. retention / retention_base / retention_donor on hand-computed cases.
  2. The child's certificate check agrees with certify_population: an agent
     judged by it against its own population gets exactly its certificate.
  3. Class sampling: k in 2..max, no repeats, inside the pool, the same for
     the same (seed, round) and different across rounds.
  4. A whole round with stub models: one full row per ordered pair, and
     coverage / commonality / gained as computed by hand.
  5. Resume: complete rounds kept, a cut-off round and a truncated line
     dropped; a run with other settings refused; a finished run extended.
"""

import csv
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check_retention():
    from datagen.pairs import retention_scores
    base = [0.8, 0.6, 0.1, 0.0]
    donor = [0.2, 0.9, 0.7, 0.0]
    child = [0.4, 0.6, 0.35, 0.5]
    # base certified on {0, 1}, donor on {1, 2}; class 1 is on both -> max 0.9.
    got = retention_scores(child, base, donor, {0, 1}, {1, 2})
    want = {'retention': round((0.4 + 0.6 + 0.35) / (0.8 + 0.9 + 0.7), 6),
            'retention_base': round((0.4 + 0.6) / (0.8 + 0.6), 6),
            'retention_donor': round((0.6 + 0.35) / (0.9 + 0.7), 6)}
    empty = retention_scores(child, base, donor, set(), set())
    one = retention_scores(child, base, donor, {0}, set())
    ok = (got == want
          and empty == {'retention': '', 'retention_base': '', 'retention_donor': ''}
          and one['retention'] == one['retention_base'] == 0.5
          and one['retention_donor'] == '')
    return ok, (got, want, empty, one)


def check_child_bar():
    from datagen.pairs import certification_bar, child_certificate
    from sesil.certificate import certify_population
    rng = np.random.default_rng(0)
    bad = []
    for n, top in ((20, 0.3), (7, 0.3), (5, 1.0), (1, 0.3)):
        acc = rng.random((n, 30)).tolist()       # continuous: no ties
        certs = certify_population(acc, top_frac=top, floor=0.5, num_classes=30)
        bar = certification_bar(acc, top)
        for i in range(n):
            if child_certificate(acc[i], bar, 0.5) != set(certs[i]):
                bad.append((n, top, i))
    return not bad, bad


def check_sampling():
    from datagen.pairs import sample_subsets
    args = types.SimpleNamespace(seed=3, pop_size=200, max_classes=20,
                                 society_classes=100, classes_per_model=3)
    a, b = sample_subsets(args, 0, 100), sample_subsets(args, 0, 100)
    c = sample_subsets(args, 1, 100)
    sizes = [len(s) for s in a]
    ok = (a == b and a != c
          and len(a) == 200 and set(sizes) == set(range(2, 21))
          and all(len(set(s)) == len(s) and all(0 <= x < 100 for x in s) for s in a))
    for bad_k in (101, 1):                        # beyond the pool / below 2
        args.max_classes = bad_k
        try:
            sample_subsets(args, 0, 100)
            ok = False
        except SystemExit:
            pass
    return ok, sizes[:10]


def _stub_round(run_dir):
    """measure_round on 3 agents of a 4-class world, with stub training/merging."""
    import torch
    from datagen import pairs

    pcs = {  # per agent, per class; agent i is strong on classes {i, 3}
        0: [0.9, 0.1, 0.1, 0.8],
        1: [0.1, 0.9, 0.1, 0.7],
        2: [0.1, 0.1, 0.9, 0.6],
    }
    calls = {'train': 0, 'eval': 0}

    class Stub(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.fc = torch.nn.Linear(2, 4)
            self.tag = tag

    def train_agent(args, data, budget, backbone, classes):
        m = Stub(('agent', calls['train']))
        calls['train'] += 1
        return m

    def evaluate(model, loader, n):
        calls['eval'] += 1
        if isinstance(getattr(model, 'tag', None), tuple):
            pc = pcs[model.tag[1]]
        else:                                     # every child: strong on class 1
            pc = [0.2, 0.95, 0.2, 0.75]
        return list(pc), float(np.mean(pc))

    saved = {k: getattr(pairs, k) for k in
             ('train_agent', 'evaluate_all_classes', 'reset_bn_stats', 'globa_merge',
              'build_model', 'pair_profiles', 'classifier_name')}
    pairs.train_agent = train_agent
    pairs.evaluate_all_classes = evaluate
    pairs.reset_bn_stats = lambda *a, **k: None
    pairs.globa_merge = lambda *a, **k: {}
    pairs.build_model = lambda *a, **k: Stub('child')
    pairs.classifier_name = lambda m: 'fc'
    pairs.pair_profiles = lambda ids, *a, **k: {
        (x, y): {t: 1 / 6 for t in pairs.TYPES} for x in ids for y in ids if x != y}
    try:
        args = types.SimpleNamespace(
            seed=0, pop_size=3, max_classes=2, society_classes=100,
            classes_per_model=3, num_classes=4, certify_top_frac=0.34,
            certify_floor=0.5, globa_preset='globa', merge_head='label',
            probe_eta=0.8, probe_svd_energy=0.9, probe_basis_energy=0.999,
            pretrain_mode='ssl', phase_a_ratio=0.7, pretrain_budget=20.0,
            run_dir=run_dir)
        data = types.SimpleNamespace(num_classes=4, train_loader=lambda **k: None,
                                     val_loader=lambda: None)
        budget = types.SimpleNamespace(train_set_size=100)
        logger = types.SimpleNamespace(log_train=lambda r: None)
        rows = pairs.measure_round(args, data, budget, logger, {}, 0)
    finally:
        for k, v in saved.items():
            setattr(pairs, k, v)
    return rows


def check_round():
    from datagen.pairs import SAMPLE_COLUMNS
    rows = _stub_round(tempfile.mkdtemp())
    # top 0.34 of 3 -> 2 agents per class, floor 0.5: certs {0:{0,3}, 1:{1,3}, 2:{2}}
    # (class 3: agents 0 and 1 hold it). Bar: class 1 -> 0.1, class 3 -> 0.7.
    # Child pc [0.2, 0.95, 0.2, 0.75]: certified on {1, 3}.
    first = rows[0]                                # base agent_000, donor agent_001
    want = {'coverage_base': 2, 'coverage_donor': 2, 'commonality': 1,
            'coverage_child': 2, 'gained': 0}
    last = rows[-1]                                # base agent_002, donor agent_001
    want_last = {'coverage_base': 1, 'coverage_donor': 2, 'commonality': 0,
                 'coverage_child': 2, 'gained': 0}
    to_02 = rows[1]                                # base agent_000, donor agent_002
    ok = (len(rows) == 6
          and all(set(r) == set(SAMPLE_COLUMNS) for r in rows)
          and all(r[c] != '' for r in rows for c in SAMPLE_COLUMNS)
          and all(first[k] == v for k, v in want.items())
          and all(last[k] == v for k, v in want_last.items())
          # agent_000 x agent_002: parents certified {0, 3, 2}; class 1 is new.
          and to_02['gained'] == 1)
    return ok, (first, last, to_02)


def check_resume():
    from datagen import pairs
    run = tempfile.mkdtemp()
    part, fin = pairs.samples_paths(run)
    row = {c: '1' for c in pairs.SAMPLE_COLUMNS}
    for r, n in ((0, 6), (1, 6), (2, 4)):          # round 2 cut off after 4 rows
        pairs.append_rows(part, [dict(row, round=r) for _ in range(n)])
    with open(part, 'a') as f:
        f.write('2,0.1')                           # a line cut off by the kill
    bad = []
    done = pairs.complete_rounds(part, 6)
    left = [r['round'] for r in pairs._read_rows(part)]
    if done != {0, 1} or left != ['0'] * 6 + ['1'] * 6:
        bad.append(f'complete_rounds: {done}, {len(left)} rows left')

    args = types.SimpleNamespace(run_dir=run, **{k: 1 for k in pairs.SETTINGS})
    args.pop_size = 3
    pairs.check_settings(args)
    pairs.check_settings(args)                     # same settings: fine
    args.max_classes = 5
    try:
        pairs.check_settings(args)
        bad.append('changed settings were not refused')
    except SystemExit:
        pass

    # A finished run asked for more rounds is reopened, not redone.
    args.max_classes, args.rounds = 1, 3
    os.replace(part, fin)
    ran = []
    saved = (pairs.measure_round, pairs.get_backbone, pairs.set_seed)
    pairs.measure_round = lambda a, d, b, l, bb, r: ran.append(r) or [
        dict(row, round=r) for _ in range(6)]
    pairs.get_backbone = lambda *a: {}
    pairs.set_seed = lambda s: None
    try:
        n = pairs.run(args, None, None, None, resume=True)
        again = pairs.run(args, None, None, None, resume=True)
    finally:
        pairs.measure_round, pairs.get_backbone, pairs.set_seed = saved
    if ran != [2] or n != 18 or again != 0 or os.path.exists(part):
        bad.append(f'extend: ran {ran}, rows {n}, second run {again}')
    try:
        pairs.run(args, None, None, None, resume=False)
        bad.append('existing samples overwritten without --resume')
    except SystemExit:
        pass
    return not bad, bad


def check_budget():
    """--agent-epochs passes over the agent's OWN data, whatever its k."""
    from datagen import pairs
    args = types.SimpleNamespace(agent_epochs=10.0)
    per_class = 450                                # CIFAR-100 train after the val split
    got = {k: pairs.agent_sample_budget(args, k * per_class) for k in (2, 3, 20)}
    ok = got == {2: 9000, 3: 13500, 20: 90000}    # k=3: SESiL's phase-B 13,500
    return ok, got


def check_isolation():
    """The generator is its own method: nothing else imports it, and it never
    patches the SESiL code it calls (config.py, utils.py, sesil/)."""
    import re
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    own = {os.path.join(here, p) for p in
           ('generate_dataset.py', 'generate_dataset.sh', 'run_datagen.sh')}
    bad = []
    for root, dirs, files in os.walk(here):
        dirs[:] = [d for d in dirs if d not in ('.venv', 'results', '.git',
                                                '__pycache__', 'datagen', 'data')]
        for name in files:
            path = os.path.join(root, name)
            if not name.endswith(('.py', '.sh')) or path in own:
                continue
            with open(path, encoding='utf-8', errors='ignore') as f:
                text = f.read()
            if re.search(r'^\s*(from|import)\s+(datagen|generate_dataset)\b', text, re.M):
                bad.append(f'{os.path.relpath(path, here)} imports the generator')
            if name == 'run.sh' or 'datagen' not in text:
                continue
            # Only the launchers may mention it (run.sh dispatches --method datagen).
            if name.endswith('.sh') and name not in ('submit.sh', 'submit_trillium.sh'):
                bad.append(f'{os.path.relpath(path, here)} mentions datagen')
    for name in ('generate_dataset.py', os.path.join('datagen', 'pairs.py')):
        with open(os.path.join(here, name), encoding='utf-8') as f:
            text = f.read()
        # e.g. "sesil.pretrain.x = ...", "config.y = ...": monkeypatching shared code.
        if re.search(r'^\s*(sesil|config|utils|models|datasets)(\.\w+)+\s*=[^=]',
                     text, re.M):
            bad.append(f'{name} assigns into a shared module')
    return not bad, bad


def main():
    results = [
        ('agents train --agent-epochs passes over their own data', check_budget()),
        ('generator is isolated: not imported, patches nothing', check_isolation()),
        ('retention scores match hand-computed values', check_retention()),
        ("child's certificate check == certify_population", check_child_bar()),
        ('class sampling: k in 2..max, seeded per round', check_sampling()),
        ('a round gives one full row per ordered pair', check_round()),
        ('resume keeps complete rounds, refuses mixed settings', check_resume()),
    ]
    for name, (ok, info) in results:
        print(('PASS' if ok else 'FAIL') + '  ' + name + ('' if ok else f': {info}'))
    return 0 if all(ok for _, (ok, _) in results) else 1


if __name__ == '__main__':
    sys.exit(main())
