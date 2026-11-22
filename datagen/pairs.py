"""
Dataset generator: every ordered pair of a freshly sampled population, merged.

No evolution, no mating, no generations. One SSL backbone per seed (phase A,
trained once and reused), then for each round:

    1. sample a population: agent i gets k_i ~ U{2 .. --max-classes} classes,
       drawn at random from the class pool (--society-classes; all classes
       when it is >= the dataset's);
    2. train each agent from the backbone on its classes as SESiL's phase B
       does (sesil/pretrain.py: fresh head, optional frozen warmup, mutate),
       but for --agent-epochs passes over ITS OWN data rather than a fixed
       number of images: with k varying, a fixed count would leave large
       agents underfitted (13,500 images is 10 passes for SESiL's default
       3-class agent, 1.5 for a 20-class one). Then BatchNorm recalibrated on
       the train split and evaluated on validation;
    3. certify the population with SESiL's rule (certify_population: top
       --certify-top-frac of agents on a class AND above --certify-floor);
    4. for every ordered pair (base, donor): the GLOBA profile, the child
       globa_merge(base, donor) (preset --globa-preset, head --merge-head,
       classes = the parents' certificates, as SESiL breeds), BatchNorm
       recalibrated, evaluated on validation, and certified on its own against
       the bar the population set -- the child is never added to the
       population, so it cannot take a certificate from anyone;
    5. one row per ordered pair -> samples.partial.csv.

When all rounds are done the file becomes samples.csv. Columns: SAMPLE_COLUMNS.

Resume is per round. A round's rows are written together when the round ends,
so on restart (--resume) every complete round is kept, anything else is
dropped, and the next round starts from its own seed. The run's settings are
stored in datagen.json and a resume with different settings is refused, so two
configurations can never share one samples file.
"""

import csv
import json
import math
import os
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from utils import reset_bn_stats, set_seed

from sesil.certificate import certify_population
from sesil.fitness import evaluate_all_classes
from sesil.globa_merge import merge as globa_merge
from sesil.mutation import mutate
from sesil.pretrain import (backbone_dir, build_model,
                            society_pool, train_backbone)
from sesil.selection import pair_profiles
from sesil.ssl import classifier_name, reset_classifier, set_backbone_trainable


TYPES = ('A', 'B', 'C', 'E', 'D_plus', 'D_minus')

MIN_CLASSES = 2      # fewest classes an agent is trained on (see sample_subsets)

SAMPLE_COLUMNS = (['round']
                  + [f'share_{t}' for t in TYPES]
                  + ['coverage_base', 'coverage_donor', 'commonality',
                     'coverage_child', 'gained',
                     'base_val_overall', 'donor_val_overall', 'child_val_overall',
                     'retention', 'retention_base', 'retention_donor',
                     'head'])

# What defines a run's data. A resume with any of these changed is refused.
# --rounds is not here: a finished run can be extended with more rounds.
SETTINGS = ('dataset', 'arch', 'seed', 'val_fraction', 'pop_size', 'max_classes',
            'agent_epochs',
            'society_classes', 'pretrain_mode', 'phase_a_method',
            'pretrain_budget', 'phase_a_ratio', 'phase_b_freeze',
            'certify_top_frac', 'certify_floor', 'globa_preset', 'merge_head',
            'probe_eta', 'probe_svd_energy', 'probe_basis_energy',
            'probe_layer_weighting')


# --------------------------------------------------------------------------- #
# Files
# --------------------------------------------------------------------------- #

def samples_paths(run_dir):
    """(rows while the run is going, the finished file)."""
    return (os.path.join(run_dir, 'samples.partial.csv'),
            os.path.join(run_dir, 'samples.csv'))


def _read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _write_rows(path, rows):
    with open(path + '.tmp', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + '.tmp', path)


def append_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
        if new:
            w.writeheader()
        w.writerows(rows)


def complete_rounds(path, n_pairs):
    """Rounds fully on disk; the file is rewritten without anything else.

    A row cut off by a kill has an empty last column ('head'). A round is
    complete only with all n_pairs rows (they are written together at its end).
    """
    rows = _read_rows(path)
    rows = [r for r in rows if r.get('head') not in (None, '')]
    counts = {}
    for r in rows:
        counts[r['round']] = counts.get(r['round'], 0) + 1
    done = {k for k, n in counts.items() if n == n_pairs}
    keep = [r for r in rows if r['round'] in done]
    if os.path.exists(path) and len(keep) != sum(1 for _ in _read_rows(path)):
        _write_rows(path, keep)
    return {int(k) for k in done}


def settings_of(args):
    return {k: getattr(args, k, None) for k in SETTINGS}


def check_settings(args):
    """Store this run's settings, or refuse to mix with different ones."""
    path = os.path.join(args.run_dir, 'datagen.json')
    mine = json.loads(json.dumps(settings_of(args), default=str))
    if os.path.exists(path):
        with open(path) as f:
            theirs = json.load(f)
        diff = {k: (theirs.get(k), mine[k]) for k in mine if theirs.get(k) != mine[k]}
        if diff:
            raise SystemExit(
                f'[datagen] {args.run_dir} holds data made with other settings '
                f'(stored, now): {diff}. Use another --exp-name or remove it.')
        return
    os.makedirs(args.run_dir, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(mine, f, indent=2)


# --------------------------------------------------------------------------- #
# Population
# --------------------------------------------------------------------------- #

def sample_subsets(args, round_index, num_classes):
    """Round r's class sets: k_i ~ U{MIN_CLASSES..max_classes}, no repeats.

    At least two classes: an agent trained on one class learns to always output
    it -- 100% on that class, 0 elsewhere -- so its certificate is free and
    any child keeps it trivially.

    Seeded by (seed, round), so a round redone after a resume draws the same
    population.
    """
    pool = society_pool(args, num_classes)
    if not MIN_CLASSES <= args.max_classes <= len(pool):
        raise SystemExit(f'--max-classes {args.max_classes} must be between '
                         f'{MIN_CLASSES} and the {len(pool)}-class pool '
                         f'(--society-classes).')
    rng = np.random.default_rng([args.seed, round_index])
    out = []
    for _ in range(args.pop_size):
        k = int(rng.integers(MIN_CLASSES, args.max_classes + 1))
        out.append(sorted(int(c) for c in rng.choice(pool, size=k, replace=False)))
    return out


def get_backbone(args, data, budget, logger):
    """Phase A once per seed: load this run's backbone, or train it."""
    path = os.path.join(backbone_dir(args), f'{args.arch}.pth.tar')
    if os.path.exists(path):
        try:
            state = torch.load(path, map_location='cpu')
            print(f'[datagen] reusing the phase-A backbone {path}')
            return state
        except Exception as e:                     # a save cut short by a kill
            print(f'[datagen] backbone at {path} unreadable ({e}); retraining')
    state, _ = train_backbone(args, data, budget, logger)
    if state is None:
        raise SystemExit('[datagen] needs a phase-A backbone (--pretrain-mode ssl, '
                         '--phase-a-ratio > 0): GLOBA works on agent - core.')
    return state


def agent_sample_budget(args, n_samples):
    """--agent-epochs passes over the agent's own training samples."""
    return int(round(args.agent_epochs * n_samples))


def train_agent(args, data, budget, backbone, classes):
    """One agent, trained as SESiL's phase B trains one (sesil/pretrain.py),
    for --agent-epochs passes over its own data."""
    model = build_model(args, data.num_classes)
    model.load_state_dict(backbone, strict=False)
    reset_classifier(model)
    model = model.train()
    train_loader = data.train_loader(classes=classes)
    val_loader = data.val_loader()
    sample_budget = agent_sample_budget(args, len(train_loader.dataset))
    budget.spend_samples('phase_b', sample_budget, epochs=1)

    warmup = int(round(sample_budget * getattr(args, 'phase_b_freeze', 0.0)))
    if warmup > 0:
        set_backbone_trainable(model, False)
        model, _ = mutate(model, train_loader, val_loader, sample_budget=warmup)
        set_backbone_trainable(model, True)
    model, _ = mutate(model, train_loader, val_loader,
                      sample_budget=sample_budget - warmup)
    return model


def certification_bar(per_class_accuracy, top_frac):
    """Per class, the accuracy of the last agent inside the top fraction.

    certify_population certifies the n_top best agents on a class (if above the
    floor); a newcomer at least this good would be among them.
    """
    acc = np.asarray(per_class_accuracy, dtype=np.float64)
    n_top = max(1, int(math.ceil(top_frac * acc.shape[0])))
    return np.sort(acc, axis=0)[::-1][n_top - 1]


def child_certificate(child_pc, bar, floor):
    """The child's own check: above the floor and at the population's bar."""
    return {c for c, a in enumerate(child_pc) if a > floor and a >= bar[c]}


# --------------------------------------------------------------------------- #
# Scores
# --------------------------------------------------------------------------- #

def _retention(child_pc, ref):
    """sum_c child[c] / sum_c ref[c] over the classes in `ref`.

    A ratio of sums, so a class a parent barely knew cannot blow it up.
    1 = kept, < 1 = lost, > 1 = the child does better (not clipped).
    '' (blank) when there are no classes.
    """
    denom = sum(ref.values())
    if not ref or denom <= 0:
        return ''
    return round(sum(child_pc[c] for c in ref) / denom, 6)


def retention_scores(child_pc, base_pc, donor_pc, cert_base, cert_donor):
    """How much of the parents' certified classes the child keeps.

    retention uses the union, each class against the parent certified on it
    (the better one if both); retention_base / _donor use one certificate each.
    """
    union = {c: max([base_pc[c]] * (c in cert_base) + [donor_pc[c]] * (c in cert_donor))
             for c in set(cert_base) | set(cert_donor)}
    return {
        'retention': _retention(child_pc, union),
        'retention_base': _retention(child_pc, {c: base_pc[c] for c in cert_base}),
        'retention_donor': _retention(child_pc, {c: donor_pc[c] for c in cert_donor}),
    }


def pair_row(round_index, profile, head, base, donor, child_pc, child_overall, bar,
             floor):
    """One sample. `base` / `donor`: dicts with 'pc', 'overall', 'cert'."""
    cert_child = child_certificate(child_pc, bar, floor)
    parents = base['cert'] | donor['cert']
    row = {
        'round': round_index,
        'coverage_base': len(base['cert']),
        'coverage_donor': len(donor['cert']),
        'commonality': len(base['cert'] & donor['cert']),
        'coverage_child': len(cert_child),
        'gained': len(cert_child - parents),
        'base_val_overall': round(float(base['overall']), 6),
        'donor_val_overall': round(float(donor['overall']), 6),
        'child_val_overall': round(float(child_overall), 6),
        'head': head,
    }
    row.update({f'share_{t}': float(profile[t]) for t in TYPES})
    row.update(retention_scores(child_pc, base['pc'], donor['pc'],
                                base['cert'], donor['cert']))
    return row


# --------------------------------------------------------------------------- #
# One round
# --------------------------------------------------------------------------- #

def measure_round(args, data, budget, logger, backbone, round_index):
    """Sample, train, certify, merge every ordered pair. Returns the rows."""
    subsets = sample_subsets(args, round_index, data.num_classes)
    train_full, val_loader = data.train_loader(), data.val_loader()

    t0 = time.time()
    models, agents = [], []
    for i, classes in enumerate(tqdm(subsets, desc=f'round {round_index}: training')):
        model = train_agent(args, data, budget, backbone, classes)
        # As SESiL evaluates a saved agent: BatchNorm recalibrated on the train split.
        reset_bn_stats(model, train_full)
        pc, overall = evaluate_all_classes(model, val_loader, args.num_classes)
        models.append(model)
        agents.append({'id': f'agent_{i:03d}', 'classes': classes,
                       'pc': list(pc), 'overall': float(overall)})
    certs = certify_population([a['pc'] for a in agents], top_frac=args.certify_top_frac,
                               floor=args.certify_floor, num_classes=args.num_classes)
    bar = certification_bar([a['pc'] for a in agents], args.certify_top_frac)
    for a, cert in zip(agents, certs):
        a['cert'] = set(cert)
        logger.log_train({'stage': 'datagen_agent', 'round': round_index,
                          'agent': a['id'], 'classes': a['classes'],
                          'certificate': sorted(a['cert']),
                          'val_overall': round(a['overall'], 6)})
    t_train = time.time() - t0

    head_prefix = classifier_name(models[0]) + '.'
    args.head_prefix = head_prefix
    states = {a['id']: {k: v.detach().cpu() for k, v in m.state_dict().items()}
              for a, m in zip(agents, models)}
    del models
    t0 = time.time()
    ids = [a['id'] for a in agents]
    profiles = pair_profiles(ids, states, backbone, args)
    t_prof = time.time() - t0

    by_id = {a['id']: a for a in agents}
    rows = []
    t0 = time.time()
    for base in tqdm(ids, desc=f'round {round_index}: every ordered pair'):
        for donor in ids:
            if base == donor:
                continue
            child_sd = globa_merge(
                states[base], states[donor], backbone,
                classes_base=by_id[base]['cert'], classes_donor=by_id[donor]['cert'],
                preset=args.globa_preset, head=args.merge_head,
                eta=args.probe_eta, svd_energy=args.probe_svd_energy,
                basis_energy=args.probe_basis_energy, head_prefix=head_prefix)
            child = build_model(args, args.num_classes)
            child.load_state_dict(child_sd, strict=False)
            reset_bn_stats(child, train_full)
            child_pc, child_overall = evaluate_all_classes(child, val_loader,
                                                           args.num_classes)
            del child, child_sd
            rows.append(pair_row(round_index, profiles[(base, donor)], args.merge_head,
                                 by_id[base], by_id[donor], list(child_pc),
                                 child_overall, bar, args.certify_floor))
    t_pairs = time.time() - t0

    del states
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'[round {round_index}] {len(rows)} samples: training {t_train:.0f}s, '
          f'profiles {t_prof:.0f}s, children {t_pairs:.0f}s')
    logger.log_train({'stage': 'datagen_round', 'round': round_index,
                      'samples': len(rows), 'train_seconds': round(t_train, 1),
                      'profile_seconds': round(t_prof, 1),
                      'children_seconds': round(t_pairs, 1)})
    return rows


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def run(args, data, budget, logger, resume=False):
    """Run --rounds rounds into <run_dir>/samples.csv. Returns rows written."""
    partial, final = samples_paths(args.run_dir)
    n_pairs = args.pop_size * (args.pop_size - 1)

    exists = os.path.exists(partial) or os.path.exists(final)
    if exists and not resume:
        raise SystemExit(f'[datagen] {args.run_dir} already has samples; pass '
                         f'--resume to continue it, or use another --exp-name.')
    check_settings(args)

    if os.path.exists(final):
        have = {int(r['round']) for r in _read_rows(final)}
        if len(have) >= args.rounds:
            print(f'[datagen] {final} already has {len(have)} round(s) '
                  f'(>= --rounds {args.rounds}); nothing to do.')
            return 0
        os.replace(final, partial)                # extend a finished run
    done = complete_rounds(partial, n_pairs)
    if done:
        print(f'[resume] {len(done)} complete round(s) on disk: {sorted(done)}')

    set_seed(args.seed)
    backbone = get_backbone(args, data, budget, logger)

    for r in range(args.rounds):
        if r in done:
            continue
        set_seed(args.seed * 10007 + r + 1)
        print(f'\n============== round {r + 1} of {args.rounds} ==============')
        append_rows(partial, measure_round(args, data, budget, logger, backbone, r))

    rows = _read_rows(partial)
    os.replace(partial, final)
    print(f'[datagen] {len(rows)} samples from {args.rounds} round(s) -> {final}')
    return len(rows)
