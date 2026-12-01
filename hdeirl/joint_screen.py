"""Run the same exploration-only architecture comparison across all three environments."""

import argparse
import fcntl
from pathlib import Path
from statistics import mean, median

from . import queue, runtime as rt
from .score import paired, summarize


PROTOCOL = rt.ROOT / 'experiments/joint_noise.json'


def per_environment(directory, spec, gpus):
    state_path = directory / 'queue.json'
    old = queue.read(state_path) if state_path.exists() else None
    if old is None or old['status'] != 'succeeded':
        queue.run(directory, spec, gpus, old is not None)
    elif old['protocol_sha256'] != rt.digest(spec):
        raise ValueError('Completed environment queue has a different protocol')
    score = summarize(directory)
    rt.write_json(directory / 'scoreboard.json', score)
    jobs = queue.read(state_path)['jobs']
    summaries = {(j['seed'], j['method']): queue.read(directory / j['result'] / 'summary.json') for j in jobs}
    matched, own_delta, strength = [], [], []
    for seed in spec['seeds']:
        base, factor = (summaries[seed, m] for m in spec['methods'])
        if base['evaluations'][0]['episodes'] != factor['evaluations'][0]['episodes']:
            raise ValueError('Arms do not start with identical native policies')
        pre = lambda arm: [r['episode_return'] for r in arm['collection'] if r['step'] <= spec['warmup']]
        if pre(base) != pre(factor):
            raise ValueError('Random warmup trajectories differ between the paired arms')
        matched.append(len(pre(base)))
        deployed = factor['joint_deployment']
        control = base['evaluations'][-1]['episodes']
        if [d['seed'] for d in deployed] != [d['seed'] for d in control]:
            raise ValueError('Deployment comparison used different evaluation resets')
        own_delta.append(mean(a['episode_return']-b['return'] for a,b in zip(deployed, control)))
        strength.append(factor['noise_diagnostics']['rms_offdiagonal'])
    arm = score['arms']['latent_factor']
    passed = (arm['equal_steps']['ci95'][0] > 0 and arm['equal_time']['ci95'][0] > 0 and
              median(arm['paired_wall_ratios']) <= 1 + spec['max_slowdown'])
    return dict(score=score, joint_deployment_difference=paired(own_delta), final_offdiagonal_rms=strength,
                matched_warmup_episodes=matched, passed=passed)


def run(root, spec, gpus):
    if tuple(spec['environments']) != rt.ENVIRONMENTS or not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Use the three benchmarks and distinct authorized GPUs')
    if spec['methods'] != ['independent', 'latent_factor'] or spec['assessment'] != 'common_diagonal':
        raise ValueError('The joint screen requires a shared diagonal evaluation policy')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.cross.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proto = root / 'protocol.json'
        if proto.exists() and queue.read(proto) != spec:
            raise ValueError('Resume with the original cross-environment protocol')
        rt.write_json(proto, spec)
        summary = root / 'state.json'
        state = queue.read(summary) if summary.exists() else dict(created=rt.now(), protocol_sha256=rt.digest(spec))
        if state.get('status') == 'succeeded':
            return queue.read(root / 'evidence.json')
        state.update(status='running', updated=rt.now(), gpus=gpus)
        rt.write_json(summary, state)
        try:
            settings = {k:v for k,v in spec.items() if k != 'environments'}
            results = {}
            for env in spec['environments']:
                state.update(environment=env, updated=rt.now())
                rt.write_json(summary, state)
                results[env] = per_environment(root / env, {**settings, 'environment':env}, gpus)
                rt.write_json(root / env / 'evidence.json', results[env])
                print(f'Completed {env}', flush=True)
            evidence = dict(environments=results, all_passed=all(v['passed'] for v in results.values()),
                            code=rt.command('git', 'rev-parse', 'HEAD'), protocol_sha256=rt.digest(spec))
            rt.write_json(root / 'evidence.json', evidence)
            state.update(status='succeeded', updated=rt.now())
            rt.write_json(summary, state)
            return evidence
        except BaseException as exc:
            state.update(status='failed', error=repr(exc), updated=rt.now())
            rt.write_json(summary, state)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=rt.RUNS / 'three-environment-joint-noise-v1')
    p.add_argument('--protocol', type=Path, default=PROTOCOL)
    p.add_argument('--gpus', type=int, choices=range(4), nargs='+', required=True)
    args = p.parse_args()
    result = run(args.out.resolve(), queue.read(args.protocol), args.gpus)
    print('Completed all three environments, common promotion gate:', result['all_passed'], flush=True)


if __name__ == '__main__':
    main()
