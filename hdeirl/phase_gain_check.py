"""Attribute a frozen controller's return to the phase reference and the trained gain."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from . import feedback_loop, runtime as rt
from .feedback_stages import trial
from .phase_transfer import cpu_system, evaluate_policy
from .score import paired


def evaluate(stage, inputs, spec, directory):
    from netcc_rl.environments import make_env
    import contextlib

    frozen = feedback_loop.read(rt.ROOT / spec['frozen_source'])
    selection = frozen['result']
    if not selection['eligible']:
        raise ValueError('The comparison requires the two frozen policies')
    cfg = cpu_system(directory, spec['original_physics_seed'], spec['original_physics_seed'])
    resets = list(range(spec['eval_seed'], spec['eval_seed'] + spec['eval_episodes']))
    scores = {}
    with contextlib.closing(make_env(cfg)) as env:
        for role, group in [('control', selection['control']), ('selected', selection['selected'])]:
            source = selection['policies'][group]
            for kind, gain in [('fixed', spec['fixed_gain']), ('fitted', source['gain'])]:
                policy = {**source, 'gain': gain}
                name = f'{role}-{kind}'
                settings = dict(policy=policy, source_hash=rt.digest(frozen), resets=resets,
                                environment=cfg.mpcsc_resolved['environment_id'])
                rows = trial(directory, name, settings, lambda: evaluate_policy(env, cfg, policy, resets),
                             module='hdeirl.phase_gain_check')
                scores[name] = [r['episode_return'] for r in rows]
    def effect(left, right):
        return paired([a-b for a,b in zip(scores[left], scores[right])])
    return dict(means={k: mean(v) for k,v in scores.items()}, resets=resets,
                reference_at_fixed_gain=effect('selected-fixed', 'control-fixed'),
                reference_with_fitted_gains=effect('selected-fitted', 'control-fitted'),
                gain_on_selected=effect('selected-fitted', 'selected-fixed'),
                gain_on_control=effect('control-fitted', 'control-fixed'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=rt.ROOT / 'experiments/gain_check.json')
    p.add_argument('--out', type=Path, default=rt.RUNS / 'phase-gain-check-v1')
    args = p.parse_args()
    rt.use_reference()
    with rt.device_slot(None):
        torch.set_num_threads(1)
        feedback_loop.run(args.out.resolve(), feedback_loop.read(args.protocol), evaluate,
                          first_stage='gain_check', transition=lambda *_: ('done', {}, 'Frozen two-by-two attribution complete.'))


if __name__ == '__main__':
    main()
