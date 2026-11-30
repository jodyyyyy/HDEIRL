"""Evaluate a frozen phase controller on new physics and archived evaluation resets."""

import argparse
import contextlib
import csv
from functools import partial
from pathlib import Path
from statistics import mean

import torch

from . import feedback_loop, runtime as rt
from .feedback_stages import cpu_config, fixed, trial
from .phase_reference import crossed, reference_feature
from .score import paired


PROTOCOL = rt.ROOT / 'experiments/phase_transfer.json'
record = partial(trial, module='hdeirl.phase_transfer')


def freeze(spec):
    root = rt.ROOT / spec['source']
    state = feedback_loop.read(root / 'state.json')
    if state['status'] != 'succeeded':
        raise ValueError('Complete the phase-reference experiment before transfer')
    spec_fit = feedback_loop.read(root / 'protocol.json')
    if not (root / 'holdout/evidence.json').exists():
        return dict(eligible=False)
    evidence = feedback_loop.read(root / 'holdout/evidence.json')
    if not evidence['result']['promoted']:
        return dict(eligible=False)
    selected = evidence['inputs']['candidate']
    row = next(r for r in evidence['result']['training'] if r['seed'] == spec['policy_training_seed'])
    policies = {m: dict(reference=m, gain=v['final']['gain'], action_noise=spec_fit['gain_search']['action_noise'],
                        training_seed=row['seed'], training_transitions=v['final']['step'],
                        fit_commit=evidence['code']) for m,v in row['methods'].items()}
    return dict(eligible=True, selected=selected, control=spec_fit['control'], policies=policies,
                source_evidence_sha256=rt.digest(evidence))


def evaluate_policy(env, cfg, policy, resets):
    """Execute an exported policy with an environment's ordered driver mask."""
    feature = reference_feature(cfg, policy['reference'])
    return fixed(env, feature, policy['gain'], resets, policy['action_noise'])


def cpu_system(directory, physics, original):
    from netcc_rl.environments.mpcsc.config import load_config

    cfg = cpu_config()
    snapshot = cfg.mpcsc_resolved
    if snapshot['params']['seed'] != original:
        raise ValueError('Original physical system does not match the protocol')
    if physics != original:
        path = directory / f'physics-{physics}.json'
        if not path.exists():
            params = {**snapshot['params'], 'seed': physics}
            generated = load_config(cfg.task, params=params, random_init=snapshot['random_init']).snapshot()
            rt.write_json(path, generated)
        cfg.mpcsc_resolved = feedback_loop.read(path)
    if cfg.mpcsc_resolved['params']['seed'] != physics:
        raise ValueError('Stored physics seed differs')
    return cfg


def compare_system(directory, name, configs, cfg, resets):
    from netcc_rl.environments import make_env

    data = {}
    with contextlib.closing(make_env(cfg)) as env:
        fixed_system = cfg.mpcsc_resolved['fixed_actuators']
        ids = {k: fixed_system[k] for k in ('physical_seed', 'physical_sha256', 'driver_sha256')}
        for method, policy in configs.items():
            data[method] = record(directory, f'{name}-{method}', dict(policy=policy, resets=resets, **ids),
                                  lambda: evaluate_policy(env, cfg, policy, resets))
    return data, ids


def execute(stage, inputs, spec, directory):
    if stage == 'freeze':
        selection = freeze(spec)
        if selection['eligible']:
            rt.write_json(directory.parent / 'policy.json', selection['policies'][selection['selected']])
        return selection
    frozen = feedback_loop.read(directory.parent / 'freeze/evidence.json')['result']
    candidate, control, policies = frozen['selected'], frozen['control'], frozen['policies']
    original = spec['original_physics_seed']
    if stage == 'transfer':
        resets = list(range(spec['transfer_eval_seed'], spec['transfer_eval_seed'] + spec['episodes_per_system']))
        worlds, matrix = [], []
        for physical_seed in spec['physics_seeds']:
            cfg = cpu_system(directory, physical_seed, original)
            values, ids = compare_system(directory, f'system-{physical_seed}', policies, cfg, resets)
            delta = [a['episode_return'] - b['episode_return'] for a,b in zip(values[candidate], values[control])]
            worlds.append(dict(**ids, mean_difference=mean(delta), returns={m: mean(x['episode_return'] for x in rows) for m,rows in values.items()}))
            matrix.append(delta)
        for k in ('physical_sha256', 'driver_sha256'):
            if len({r[k] for r in worlds}) != len(worlds):
                raise ValueError(f'Duplicate system identity in {k}')
        effect = crossed(matrix, spec)
        effect['paired_systems'] = effect.pop('paired_training')
        wins = sum(r['mean_difference'] > 0 for r in worlds)
        return dict(systems=worlds, effect=effect, wins=wins,
                    passed=wins >= spec['min_physics_wins'] and effect['crossed_ci95'][0] > spec['min_difference'])
    if stage != 'benchmark':
        raise ValueError(f'Unknown stage {stage}')
    cfg = cpu_system(directory, original, original)
    resets = list(range(spec['original_eval_seed'], spec['original_eval_seed'] + spec['original_episodes']))
    rows, _ = compare_system(directory, 'fresh', policies, cfg, resets)
    deltas = [a['episode_return'] - b['episode_return'] for a,b in zip(rows[candidate], rows[control])]
    fresh = {m: mean(r['episode_return'] for r in group) for m,group in rows.items()}
    archive = rt.UPSTREAM / 'results/seed0-20261127/final-episodes.csv'
    seeds = list(range(spec['archive_eval_seed'], spec['archive_eval_seed'] + spec['archive_episodes']))
    rows, _ = compare_system(directory, 'archive', {candidate: policies[candidate]}, cfg, seeds)
    observed = {r['seed']: r['episode_return'] for r in rows[candidate]}
    context = {}
    with archive.open() as f:
        saved = list(csv.DictReader(f))
    for arm in ('E0', 'E8'):
        past = {int(r['eval_seed']): float(r['return']) for r in saved if r['run'] == f'kuramoto-{arm}-seed0'}
        if set(observed) != set(past):
            raise ValueError('Archived evaluation resets do not match')
        context[arm] = dict(historical_mean=mean(past.values()), paired_resets=paired([observed[s]-past[s] for s in seeds]))
    return dict(fresh_means=fresh, fresh_difference=paired(deltas), archive_candidate=mean(observed.values()),
                historic_context=context, historical_training_seeds=[0], archive_source=str(archive.relative_to(rt.UPSTREAM)))


def decide(stage, result, inputs, spec):
    if stage == 'freeze':
        if result['eligible']:
            return 'transfer', {}, 'Freeze the prespecified single training seed and evaluate without adaptation.'
        return 'done', {}, 'The previous selection gate was not met.'
    if stage == 'transfer':
        return 'benchmark', {}, 'Record the original-system benchmark and archived checkpoint context.'
    if stage == 'benchmark':
        return 'done', {}, 'Frozen-policy transfer and original-system comparisons are complete.'
    raise ValueError(stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--out', type=Path, default=rt.RUNS / 'phase-transfer-v1')
    args = p.parse_args()
    rt.use_reference()
    with rt.device_slot(None):
        torch.set_num_threads(1)
        feedback_loop.run(args.out.resolve(), feedback_loop.read(args.protocol), execute,
                          first_stage='freeze', transition=decide)


if __name__ == '__main__':
    main()
