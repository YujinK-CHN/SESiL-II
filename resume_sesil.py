"""
SESiL-GS that can continue across jobs, for clusters with a time limit.

    python resume_sesil.py <the same flags as main.py --method sesil>

Normally reached as  run.sh --method sesil_resume ...  (run_sesil_resume.sh),
so a Trillium chain can run the same command in every link: each link picks up
where the one before it stopped.

SESiL's own code is not changed. main.main() runs as usual, with its
_run_sesil step replaced by run_sesil_resumable below, which holds on to what a
run carries from one generation to the next -- the budget ledger, the
evaluator's schedule, the random-number states -- and saves it to
<run dir>/resume.json (and resume_rng_<N>.pt) at two points:

    after pretrain           (next generation 0)
    after each generation    (once gen_N+1 is on disk; next generation N+1)

That is all the state there is: everything else a generation needs is read
back from gen_N on disk. Continuing from a saved point therefore reproduces
the uninterrupted run, up to the non-determinism the GPU has anyway.

On start:
    resume.json says finished   -> exit at once
    resume.json at generation N -> cut train.jsonl / eval.jsonl back to their
                                   length at that point, remove gen_K for K > N
                                   and predictions/step_K for K >= N (all
                                   written after it, by the generation that
                                   was cut off), restore the state, and run
                                   the evolution loop from generation N
    no resume.json, but a run   -> the earlier link died during pretrain; its
    directory with files           files are moved to <run dir>.partial-<time>
                                   and the run starts over
    nothing                     -> a fresh run

Only --mating-mode globa / certificate / random / hybrid runs: phase C (the
learned modes) writes state of its own and is refused here.
"""

import json
import os
import random
import shutil
import sys
import time

import numpy as np
import torch

import main as sesil_main
import sesil.evolution as evolution

STATE = 'resume.json'
LOGS = ('train.jsonl', 'eval.jsonl')


# --------------------------------------------------------------------------- #
# Saved state
# --------------------------------------------------------------------------- #

def _size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def _write_atomic_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def save_state(run_dir, next_gen, budget, evaluator, finished=False):
    """Everything the run carries past `next_gen`'s start, written atomically."""
    rng = {'torch': torch.get_rng_state(),
           'cuda': (torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None),
           'numpy': np.random.get_state(),
           'python': random.getstate()}
    # The random states go in their own file, named after the saved point and
    # written BEFORE resume.json, so a job killed between the two writes still
    # leaves resume.json pointing at a matching pair.
    rng_name = f'resume_rng_{"final" if finished else next_gen}.pt'
    torch.save(rng, os.path.join(run_dir, rng_name + '.tmp'))
    os.replace(os.path.join(run_dir, rng_name + '.tmp'),
               os.path.join(run_dir, rng_name))
    _write_atomic_json(os.path.join(run_dir, STATE), {
        'next_generation': next_gen,
        'rng_file': rng_name,
        'finished': finished,
        'budget': {'spent': budget.spent,
                   'forward_train': budget.forward_train,
                   'forward_test': budget.forward_test,
                   'by_stage': dict(budget.by_stage)},
        'evaluator': {'phase_start': evaluator.phase_start,
                      'next_watermark': evaluator.next_watermark,
                      'n_points': evaluator.n_points},
        'log_bytes': {name: _size(os.path.join(run_dir, name)) for name in LOGS},
        'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    })
    for name in os.listdir(run_dir):
        if name.startswith('resume_rng_') and name != rng_name:
            os.remove(os.path.join(run_dir, name))


def load_state(run_dir):
    path = os.path.join(run_dir, STATE)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def restore_rng(run_dir, state):
    rng = torch.load(os.path.join(run_dir, state['rng_file']), weights_only=False)
    torch.set_rng_state(rng['torch'])
    if rng['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng['cuda'])
    np.random.set_state(rng['numpy'])
    random.setstate(rng['python'])


def restore_budget(budget, state):
    b = state['budget']
    budget.spent = b['spent']
    budget.forward_train = b['forward_train']
    budget.forward_test = b['forward_test']
    budget.by_stage.clear()
    budget.by_stage.update(b['by_stage'])


def roll_back(args, state):
    """Undo whatever the cut-off generation wrote after the saved point."""
    run_dir, gen = args.run_dir, state['next_generation']
    for name in LOGS:
        path = os.path.join(run_dir, name)
        keep = state['log_bytes'][name]
        if _size(path) > keep:
            with open(path, 'r+b') as f:
                f.truncate(keep)
    removed = []
    k = gen + 1
    while os.path.isdir(evolution.generation_dir(args, k)):
        shutil.rmtree(evolution.generation_dir(args, k))
        removed.append(f'gen_{k}')
        k += 1
    pred = os.path.join(run_dir, 'predictions')
    if os.path.isdir(pred):
        for name in os.listdir(pred):
            if name.startswith('step_') and name.endswith('.npz'):
                step = name[len('step_'):-len('.npz')]
                if step.isdigit() and int(step) >= gen:
                    os.remove(os.path.join(pred, name))
                    removed.append(f'predictions/{name}')
    return removed


# --------------------------------------------------------------------------- #
# Hooks: where the loop reaches a saved point
# --------------------------------------------------------------------------- #

def install_hooks(run_dir, budget, evaluator):
    """Save after every generation, at the moment gen_N+1 is complete.

    run_evolution calls prune_generations(args, N+1, keep) right after
    mutate_and_save has written all of gen_N+1, and nothing happens between
    that and the start of generation N+1 -- so it is the saved point.
    """
    original = evolution.prune_generations

    def prune_and_save(args, newest, keep, *a, **k):
        dropped = original(args, newest, keep, *a, **k)
        save_state(run_dir, newest, budget, evaluator)
        return dropped

    evolution.prune_generations = prune_and_save


# --------------------------------------------------------------------------- #

def refuse(args):
    if args.globa_with == 'learned' or args.mating_mode == 'learn':
        raise SystemExit('resume_sesil.py does not cover phase C '
                         '(--globa-with learned / --mating-mode learn).')
    if args.start_gen != 0:
        raise SystemExit('resume_sesil.py chooses the generation itself; '
                         'do not pass --start-gen.')
    if args.pretrain_only:
        raise SystemExit('Use main.py for --pretrain-only.')


def run_sesil_resumable(args, budget, data, logger, evaluator):
    """Stands in for main._run_sesil; main.main() does all the setup as usual.

    Nothing has been written to the run folder when this is called: main.main()
    only creates the folder, and RunLogger opens its files on the first write.
    """
    refuse(args)
    run_dir = args.run_dir
    state = load_state(run_dir)

    if state and state.get('finished'):
        print(f'[resume] {run_dir} already finished; nothing to do.')
        # main.main() rewrites config.json on the way out; give it the
        # finished run's ledger, not this process's empty one.
        restore_budget(budget, state)
        return None

    if state is None and os.listdir(run_dir):
        aside = f'{run_dir}.partial-{time.strftime("%Y%m%d-%H%M%S")}'
        os.makedirs(aside)
        for name in os.listdir(run_dir):
            shutil.move(os.path.join(run_dir, name), os.path.join(aside, name))
        print(f'[resume] no saved point (stopped during pretrain); the earlier '
              f'files were moved to {aside}; starting over.')

    install_hooks(run_dir, budget, evaluator)

    if state is None:
        from sesil.pretrain import build_population
        population = build_population(args, data, budget, logger)
        if not population:
            raise RuntimeError(f'Pretrain produced no individuals in '
                               f'{args.population_dir}')
        evaluator.phase_start = budget.spent
        print(f'[main] pretrain phase cost {budget.spent:.2f} epoch-equiv; '
              f'evolution curve starts there.')
        save_state(run_dir, 0, budget, evaluator)
    else:
        removed = roll_back(args, state)
        restore_budget(budget, state)
        e = state['evaluator']
        evaluator.phase_start = e['phase_start']
        evaluator.next_watermark = e['next_watermark']
        evaluator.n_points = e['n_points']
        args.start_gen = state['next_generation']
        restore_rng(run_dir, state)
        print(f'[resume] continuing from generation {args.start_gen} '
              f'(saved {state["saved_at"]}); budget spent {budget.spent:.2f}. '
              f'Removed after the saved point: {", ".join(removed) or "nothing"}.')

    result = evolution.run_evolution(args, budget, data, logger, evaluator)
    save_state(run_dir, None, budget, evaluator, finished=True)
    return result


if __name__ == '__main__':
    sesil_main._run_sesil = run_sesil_resumable
    sesil_main.main(sys.argv[1:])
