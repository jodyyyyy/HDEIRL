"""Test reward-weighted action interactions on independent uniform warmup trajectories."""

import argparse
import hashlib
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtri

from . import queue, runtime as rt
from .joint_report import digest_file
from .score import crossed


PROTOCOL = rt.ROOT / "experiments/reward_copula.json"


def warmup(root, environment, seed, spec, test):
    import torch

    directory = root / environment
    if test:
        directory = directory / f"s{seed}"
    ledger = queue.read(directory / "queue.json")
    job = next(j for j in ledger["jobs"] if j["seed"] == seed and j["method"] == "independent")
    archive = directory / job["result"]
    manifest = queue.read(archive / "manifest.json")
    c = manifest["config"]
    count, length = spec["warmup_complete_episodes"], spec["episode_steps"]
    revision = spec["test_revision" if test else "fit_revision"]
    if (job["status"] != "succeeded" or manifest["hdeirl_commit"] != revision or
            manifest["netcc_commit"] != rt.REVISION or c["environment"] != environment or
            c["method"] != "independent" or c["seed"] != seed or count * length > c["warmup"]):
        raise ValueError(f"Incompatible or incomplete warmup source {archive}")
    checkpoint = archive / "last.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["identity"] != manifest["identity"] or saved["step"] != c["steps"]:
        raise ValueError(f"Invalid checkpoint {archive}")
    episodes = saved["episodes"][:count]
    actions = np.stack([e["action"][1:].numpy() for e in episodes])
    rewards = np.stack([e["reward"][1:].numpy().reshape(-1) for e in episodes])
    if actions.shape[:2] != (count, length) or rewards.shape != (count, length):
        raise ValueError("Warmup trajectory length differs from protocol")
    if not np.isfinite(actions).all() or not np.isfinite(rewards).all() or np.abs(actions).max() > 1:
        raise ValueError("Invalid data or action bounds")
    horizon = spec["return_horizon"]
    returns = np.lib.stride_tricks.sliding_window_view(rewards, horizon, axis=1) @ (spec["discount"] ** np.arange(horizon))
    probs = (actions[:, :returns.shape[1]].astype(np.float64) + 1) / 2
    # Represent a sampled FP32 endpoint by the midpoint of its rounding bin.
    edge = np.finfo(np.float32).eps / 16
    z = ndtri(np.clip(probs, edge, 1-edge))
    fingerprints = [hashlib.sha256(a.tobytes()).hexdigest() for a in actions]
    identity = dict(seed=seed, checkpoint=str(checkpoint.resolve().relative_to(rt.RUNS.resolve())),
                    sha256=digest_file(checkpoint), endpoints=int(((probs==0) | (probs==1)).sum()),
                    episode_action_sha256=fingerprints)
    return z, returns, identity


def fit(z, returns, spec):
    baseline = returns.mean(axis=0)
    advantage = (returns - baseline).reshape(-1)
    samples = z.reshape(-1, z.shape[-1])
    score = samples.T @ (samples * advantage[:, None]) / len(samples)
    np.fill_diagonal(score, 0.)
    eigenvalues, vectors = np.linalg.eigh((score + score.T) / 2)
    v = vectors[:, -1]
    direction = np.outer(v, v)
    np.fill_diagonal(direction, 0.)
    spectrum = np.linalg.eigvalsh(direction)
    eye = np.eye(len(v))
    if eigenvalues[-1] <= 0. or spectrum[-1] < 1e-12:
        return eye, baseline, float(eigenvalues[-1])
    low = 0.
    high = min((1-spec["min_eigenvalue"]) / -spectrum[0], (spec["max_eigenvalue"]-1) / spectrum[-1])
    for _ in range(48):
        mid = (low + high) / 2
        kl = -np.log1p(mid*spectrum).sum() / 2
        if kl <= spec["joint_kl_limit"]:
            low = mid
        else:
            high = mid
    return eye + low * direction, baseline, float(eigenvalues[-1])


def density(covariance, z):
    values, vectors = np.linalg.eigh(covariance)
    if values[0] <= 0 or values[-1] >= 2:
        raise ValueError("Invalid likelihood ratio second moment")
    rotated = z @ vectors
    log_ratio = -0.5 * (np.log(values).sum() + (rotated**2) @ (1/values - 1))
    weights = np.exp(log_ratio)
    stats = dict(mean_weight=float(weights.mean()), empirical_ess=float(weights.mean()**2 / np.square(weights).mean()),
                 analytic_ess=float(np.exp(0.5*np.log(values * (2-values)).sum())))
    return weights, stats


def evaluate(estimated, fresh, spec):
    pairs, directions = [], []
    for z, rewards, source in estimated:
        covariance, baseline, eigenvalue = fit(z, rewards, spec)
        rng = np.random.default_rng(spec["sign_flip_seed"] + source["seed"])
        signs = rng.choice([-1,1], size=covariance.shape[0])
        null = signs[:,None] * covariance * signs[None,:]
        directions.append(dict(seed=source["seed"], covariance=covariance.tolist(), signs=signs.tolist(),
                               baseline=baseline.tolist(), score_eigenvalue=eigenvalue))
        row = []
        for obs, outcomes, target in fresh:
            residual = outcomes - baseline
            weights, precision = density(covariance, obs)
            shuffled, control = density(null, obs)
            row.append(dict(fit_seed=source["seed"], test_seed=target["seed"],
                            versus_independent=float(((weights-1)*residual).mean()),
                            versus_shuffled=float(((weights-shuffled)*residual).mean()),
                            shuffled_versus_independent=float(((shuffled-1)*residual).mean()),
                            weights=precision, control_weights=control))
        pairs.append(row)
    effects = {k:crossed([[entry[k] for entry in row] for row in pairs],spec)
               for k in ("versus_independent","versus_shuffled","shuffled_versus_independent")}
    min_ess = min(r[k]["empirical_ess"] for row in pairs for r in row for k in ("weights","control_weights"))
    passed = (min_ess >= spec["min_empirical_ess_fraction"] and
              all(effects[k]["crossed_ci95"][0] > 0 for k in ("versus_independent","versus_shuffled")))
    return dict(pairs=pairs, directions=directions, effects=effects, minimum_ess=min_ess, passed=bool(passed),
                fit_artifacts=[x[2] for x in estimated],test_artifacts=[x[2] for x in fresh])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--out",type=Path,default=rt.RUNS/"warmup-reward-copula-v1")
    args = p.parse_args()
    import torch

    torch.set_num_threads(1)
    rt.use_reference()
    spec = queue.read(args.protocol)
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if (out/"state.json").exists():
        previous = queue.read(out/"state.json")
        if previous["code"] != rt.command("git","rev-parse","HEAD") or previous["protocol_sha256"] != rt.digest(spec):
            raise ValueError("Use the registered source and protocol")
        if previous["status"] == "succeeded":
            return
    state = dict(started=rt.now(), status="running", code=rt.command("git","rev-parse","HEAD"),
                 protocol_sha256=rt.digest(spec),netcc=rt.REVISION, command=[sys.executable,"-m","hdeirl.reward_copula",*sys.argv[1:]],
                 hardware=dict(device="cpu",affinity=sorted(os.sched_getaffinity(0))),torch=torch.__version__,numpy=np.__version__)
    start = perf_counter()
    rt.write_json(out/"protocol.json",spec)
    rt.write_json(out/"state.json",state)
    try:
        results = {}
        for env in spec["environments"]:
            samples = []
            seen = set()
            for test in (False,True):
                prefix = "test" if test else "fit"
                sample = [warmup(rt.ROOT/spec[prefix+"_source"],env,s,spec,test) for s in spec[prefix+"_seeds"]]
                episodes = [h for _,_,source in sample for h in source["episode_action_sha256"]]
                if len(set(episodes)) != len(episodes) or seen.intersection(episodes):
                    raise ValueError("Warmup trajectories overlap within or between panels")
                seen.update(episodes)
                samples.append(sample)
            results[env] = evaluate(*samples,spec)
        rt.write_json(out/"evidence.json",dict(environments=results,all_passed=all(r["passed"] for r in results.values())))
        state.update(status="succeeded")
    except BaseException as error:
        state.update(status="failed",error=repr(error))
        raise
    finally:
        state.update(ended=rt.now(),wall_seconds=perf_counter()-start)
        rt.write_json(out/"state.json",state)


if __name__ == "__main__":
    main()
