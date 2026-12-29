"""
Adapting and remembering in a changing world, from finished logs.

    python -m metalearn.measures results/<exp A> results/<exp B> --out world.csv

At every generation of the SESiL run that set the curriculum, three accuracies:

    current   classes being trained on in this generation        does it adapt?
    earlier   classes trained on before, but not in this one     does it remember?
    all       every class                                        how much overall?

They average `per_class_val_routed`. For a population that is the WITH-HINT
score: per class, the agent that validation says is best, read on test. For a
single model (a baseline, Reptile's shared model, MetaMerging's no-hint router)
it is simply that model's accuracy, so single models and populations should not
be ranked against each other with it. Two scores can be, both over all classes
and without the hint:

    no_hint   one answer per image, from the most confident agent
    cnsv      certified normalized soft voting: per class, the probabilities of
              the agents certified for it, summed and divided by how many they
              are (ensemble_soft_certified_norm). SESiL-GS's own rule. For one
              model, such as the no-hint router, it is that model's accuracy.

Works on any run of this repository; reads only, and needs no GPU. Runs that
replay a curriculum name their source in the log; a run that is not itself a
SESiL run and names none is skipped with a note.
"""

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from metalearn.source import read_source, resolve_source

MEASURES = ('current', 'earlier', 'all', 'no_hint', 'cnsv')
# Budgets miss a generation's mark by rounding; generations are 6+ apart.
TOLERANCE = 0.5


def world(source, pretrain_end):
    """[(budget mark, current classes, earlier classes)], one per generation."""
    stages = [(float(pretrain_end), source['initial'])] + source['generations']
    out, seen = [], set()
    for mark, lists in stages:
        now = {c for classes in lists for c in classes}
        out.append((mark, sorted(now), sorted(seen - now)))
        seen |= now
    return out


def measure(records, stages):
    """{stage index: {measure: value}} from one run's evaluation records.

    A stage is represented by its last evaluation; one at budget 0, before any
    training, belongs to none. `earlier` is missing while
    no class has been dropped yet.
    """
    out = {}
    for r in sorted(records, key=lambda r: r['budget']):
        stage = next((i for i, (mark, _, _) in enumerate(stages)
                      if r['budget'] <= mark + TOLERANCE), None)
        if (stage is None or r['budget'] <= 0
                or 'per_class_val_routed' not in r):
            continue
        acc = np.asarray(r['per_class_val_routed'], dtype=float)
        _, now, before = stages[stage]
        out[stage] = {'current': float(acc[now].mean()),
                      'all': float(acc.mean()),
                      'no_hint': r.get('ensemble_max_confidence'),
                      'cnsv': r.get('ensemble_soft_certified_norm')}
        if before:
            out[stage]['earlier'] = float(acc[before].mean())
    return out


def seed_of(path):
    found = re.findall(r'seed(\d+)', path.replace(os.sep, '/'))
    return int(found[-1]) if found else None


def source_of(run, records, override):
    """The world a run lived in, or None if it cannot be told."""
    path = override or records[-1].get('curriculum_from')
    if not path:
        # A SESiL run is its own source; views sit one level below a run.
        path = run if os.path.exists(os.path.join(run, 'train.jsonl')) else None
        if path is None or records[-1].get('step_kind') == 'epoch':
            return None
    path, config = resolve_source(path.replace('\\', '/'), seed_of(run))
    return world(read_source(path, config), config['pretrain_budget'])


def collect(roots, override=None):
    """({label: {seed: {stage: values}}}, {seed: stages}, [skipped notes])."""
    runs, worlds, notes = defaultdict(dict), {}, []
    files = sorted({f for root in roots for f in glob.glob(
        os.path.join(glob.escape(root), '**', 'eval.jsonl'), recursive=True)})
    for path in files:
        run = os.path.dirname(path)
        with open(path) as f:
            records = [json.loads(line) for line in f if line.strip()]
        if not records:
            continue
        try:
            stages = source_of(run, records, override)
        except SystemExit as e:
            notes.append(f'{run}: {e}')
            continue
        if stages is None:
            notes.append(f'{run}: no curriculum to measure against '
                         f'(give one with --from-run)')
            continue
        seed = seed_of(run)
        if worlds.setdefault(seed, stages) != stages:
            notes.append(f'{run}: lived in a different curriculum than the other '
                         f'runs of seed {seed}; not comparable, skipped')
            continue
        label = re.sub(r'/seed\d+', '', run.replace(os.sep, '/'))
        runs[label][seed] = measure(records, stages)
    return runs, worlds, notes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('roots', nargs='+', help='directories to search for runs')
    p.add_argument('--from-run', default=None,
                   help='SESiL run (or parent of seeds) whose curriculum to use')
    p.add_argument('--out', default=None, help='also write every value as CSV')
    args = p.parse_args(argv)

    runs, worlds, notes = collect(args.roots, args.from_run)
    for seed, stages in sorted(worlds.items(), key=lambda kv: str(kv[0])):
        print(f'seed {seed}: classes per generation  current '
              f'{[len(s[1]) for s in stages]}  earlier {[len(s[2]) for s in stages]}')

    rows = []
    for label, seeds in runs.items():
        print(f'\n{label}   seeds {sorted(seeds, key=str)}')
        print(f'  {"gen":>4} {"budget":>7} '
              + ' '.join(f'{m:>15}' for m in MEASURES))
        for stage in sorted({s for v in seeds.values() for s in v}):
            cells, mark = [], None
            for m in MEASURES:
                got = {k: v[stage][m] for k, v in seeds.items()
                       if stage in v and v[stage].get(m) is not None}
                cells.append(f'{np.mean(list(got.values())):.3f}'
                             + (f' +-{np.std(list(got.values())):.3f}'
                                if len(got) > 1 else '') if got else '-')
                for seed, value in got.items():
                    mark = worlds[seed][stage][0]
                    rows.append({'run': label, 'seed': seed, 'generation': stage,
                                 'budget': mark, 'measure': m,
                                 'value': round(value, 5)})
            print(f'  {stage:>4} {mark if mark is not None else "-":>7} '
                  + ' '.join(f'{c:>15}' for c in cells))
    for note in notes:
        print(f'\n[skipped] {note}')
    if args.out and rows:
        with open(args.out, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'\nwrote {args.out}')
    return runs


if __name__ == '__main__':
    main()
