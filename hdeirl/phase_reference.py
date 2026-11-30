"""Test which observed oscillators should set the phase target of the learned mean."""

import argparse
import contextlib
from functools import partial
from pathlib import Path
import resource
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from . import feedback_loop, runtime as rt
from .feedback import GainSearch, PhaseFeature
from .feedback_stages import cpu_config, episode, fixed, trial
from .score import paired


PROTOCOL = rt.ROOT / 'experiments/phase_reference.json'
record = partial(trial, module='hdeirl.phase_reference')


def reference_feature(cfg, group):
    feature = PhaseFeature.from_config(cfg, 'global')
    if group == 'global':
        return feature
    if group not in ('unactuated', 'actuated'):
        raise ValueError(f'Unknown reference group {group}')
    weights = torch.zeros(cfg.obs_shape['state'][0])
    weights[feature.drivers] = 1
    if group == 'unactuated':
        weights = 1 - weights
    if weights.sum() == 0:
        raise ValueError(f'Empty reference group {group}')
    return PhaseFeature(feature.drivers, (weights / weights.sum()).unsqueeze(0))


def trace_reference(env, feature, gain, resets, noise):
    traces = []
    for seed in resets:
        gen = torch.Generator().manual_seed(seed)
        eps = torch.randn(150, len(feature.drivers), generator=gen) * noise
        order = []
        initial_reference = None
        def action(obs, step):
            nonlocal initial_reference
            nodes = torch.stack((obs.sin(), obs.cos()), dim=-1)
            order.append(float(nodes.mean(0).norm()))
            if step == 0:
                centre = nodes.mean(0) if feature.weights is None else feature.weights @ nodes
                initial_reference = float(centre.norm())
            return torch.tanh(gain * feature(nodes) + eps[step])
        row = episode(env, seed, action)
        row.update(initial_order=order[0], initial_reference_order=initial_reference,
                   mean_first_25_preaction_order=mean(order[:25]),
                   first_half_order=next((i for i, value in enumerate(order) if value >= .5), 150))
        traces.append(row)
    return traces


def diagnose(spec, directory, env, cfg):
    source = feedback_loop.read(rt.ROOT / spec['pilot_source'])
    if source['stage'] != 'pilot' or source['result']['feature'] != 'global':
        raise ValueError('This proposal assumes an observed global-mean pilot')
    gain = median(source['result']['arms']['shared']['gains'])
    resets = spec['development_resets']
    methods = [spec['control'], *spec['candidates']]
    traces = {}
    for method in methods:
        feat = reference_feature(cfg, method)
        settings = dict(group=method, gain=gain, resets=resets, source=rt.digest(source),
                        noise=spec['gain_search']['action_noise'])
        traces[method] = record(directory, method, settings,
                               lambda: trace_reference(env, feat, gain, resets, settings['noise']))
    base = traces[spec['control']]
    effects = {m: paired([x['episode_return'] - y['episode_return'] for x,y in zip(traces[m], base)])
               for m in spec['candidates']}
    return dict(gain=gain, source=rt.digest(source), traces=traces, effects=effects)


def train(env, feat, spec, seed):
    search = GainSearch(spec, 'shared', seed, feat)
    snapshots = [dict(step=0, gain=0., elapsed=0.)]
    start = perf_counter()
    for i in range(2 * spec['pairs']):
        reset = search.begin(i)
        row = episode(env, reset, search.act)
        search.finish(i, row['episode_return'])
        if i % 2:
            snapshots.append(dict(step=(i + 1) * 150, gain=search.gain, elapsed=perf_counter() - start))
    return dict(snapshots=snapshots, history=search.history,
                process_peak_host_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def crossed(values, spec):
    """Resample training seeds and shared evaluation resets as two crossed factors."""
    a = np.asarray(values, dtype=float)
    n, k = a.shape
    gen = np.random.default_rng(spec['bootstrap_seed'])
    b = spec['bootstrap_replicates']
    rows, cols = gen.integers(n, size=(b, n)), gen.integers(k, size=(b, k))
    bootstrap = a[rows[:, :, None], cols[:, None, :]].mean((1, 2))
    return dict(mean=float(a.mean()), crossed_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                paired_training=paired(a.mean(1).tolist()))


def compare_groups(spec, inputs, directory, env, cfg):
    methods = [spec['control'], inputs['candidate']]
    resets = list(range(spec['evaluation_seed'], spec['evaluation_seed'] + spec['evaluation_episodes']))
    settings = spec['gain_search']
    fields = {m: reference_feature(cfg, m) for m in methods}
    comparisons = {b: [] for b in ('equal_steps', 'equal_time')}
    totals = {m: [] for m in methods}
    seeds = []
    for i, seed in enumerate(spec['training_seeds']):
        fits, scores = {}, {}
        order = methods if i % 2 == 0 else methods[::-1]
        for m in order:
            fits[m] = record(directory, f'train-{m}-s{seed}', dict(seed=seed, method=m, **settings),
                             lambda: train(env, fields[m], settings, seed))['snapshots']
        deadline = min(fits[m][-1]['elapsed'] for m in methods)
        per_seed = dict(seed=seed, common_seconds=deadline, methods={})
        for m in order:
            final = fits[m][-1]
            timed = max((v for v in fits[m] if v['elapsed'] <= deadline), key=lambda v: v['step'])
            per_seed['methods'][m] = dict(final=final, timed=timed)
            for budget, snapshot in (('equal_steps', final), ('equal_time', timed)):
                gain, step = snapshot['gain'], snapshot['step']
                data = record(directory, f'eval-{m}-s{seed}-step{step}',
                              dict(method=m, gain=gain, step=step, noise=settings['action_noise'], resets=resets),
                              lambda: fixed(env, fields[m], gain, resets, settings['action_noise']))
                scores[m, budget] = np.array([row['episode_return'] for row in data])
            totals[m].append(float(scores[m, 'equal_steps'].mean()))
        for budget in comparisons:
            comparisons[budget].append(scores[methods[1], budget] - scores[methods[0], budget])
        seeds.append(per_seed)
    effects = {budget: crossed(v, spec) for budget, v in comparisons.items()}
    ratios = [row['methods'][methods[1]]['final']['elapsed'] / row['methods'][methods[0]]['final']['elapsed'] for row in seeds]
    eligible = (all(v['crossed_ci95'][0] > spec['min_difference'] for v in effects.values()) and
                median(ratios) <= 1 + spec['max_slowdown'])
    return dict(training=seeds, resets=resets, returns=totals, effects=effects,
                median_time_ratio=median(ratios), promoted=eligible)


def decide(stage, result, inputs, spec):
    if stage == 'diagnose':
        eligible = [m for m, v in result['effects'].items() if v['ci95'][0] > 0 and v['mean'] > spec['min_difference']]
        if eligible:
            candidate = max(eligible, key=lambda m: result['effects'][m]['mean'])
            return 'holdout', dict(candidate=candidate), 'Advance the qualifying phase reference with the largest development gain.'
        return 'done', {}, 'Retain the all-node phase reference after the development comparison.'
    if stage == 'holdout':
        reason = ('The new phase reference cleared the two independent-budget gates.' if result['promoted'] else
                  'The phase reference missed the independent validation gate. Retain the all-node reference.')
        return 'done', {}, reason
    raise ValueError(f'Unknown phase reference stage {stage}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--out', type=Path, default=rt.RUNS / 'phase-reference-v1')
    args = p.parse_args()
    rt.use_reference()
    from netcc_rl.environments import make_env
    with rt.device_slot(None):
        torch.set_num_threads(1)
        cfg = cpu_config()
        with contextlib.closing(make_env(cfg)) as env:
            def backend(stage, inputs, spec, directory):
                if stage == 'diagnose':
                    return diagnose(spec, directory, env, cfg)
                return compare_groups(spec, inputs, directory, env, cfg)
            feedback_loop.run(args.out.resolve(), feedback_loop.read(args.protocol), backend,
                              first_stage='diagnose', transition=decide)


if __name__ == '__main__':
    main()
