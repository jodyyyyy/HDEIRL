"""Experiment backends for the HDEIRL evidence loop."""

import contextlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from . import runtime as rt
from .feedback import GainSearch, PhaseFeature
from .score import paired


def trial(directory, key, settings, callback, *, module="hdeirl.feedback_loop"):
    directory = directory / key
    directory.mkdir(exist_ok=True)
    path = directory / "result.json"
    manifest_path = directory / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["config_sha256"] != rt.digest(settings):
            raise ValueError(f"Trial settings differ for {directory}")
        if "completion" in saved:
            manifest = json.loads(manifest_path.read_text())
            if manifest["status"] != "succeeded":
                rt.write_json(manifest_path, {**manifest, **saved["completion"]})
        return saved["result"]
    info = rt.provenance(settings, {"device": "cpu", "threads": 1},
                         ["python", "-m", module, "--out", str(directory.parent.parent)])
    info.update(status="running", directory=str(directory))
    rt.write_json(manifest_path, info)
    started = perf_counter()
    try:
        result = callback()
        completion = dict(status="succeeded", ended=rt.now(), wall_seconds=perf_counter() - started)
        rt.write_json(path, dict(config_sha256=info["config_sha256"], result=result, completion=completion))
    except BaseException as exc:
        info.update(status="failed", error=repr(exc), ended=rt.now(), wall_seconds=perf_counter() - started)
        rt.write_json(manifest_path, info)
        raise
    rt.write_json(manifest_path, {**info, **completion})
    return result


def cpu_config(seed=0):
    from netcc_rl.algorithms.proposed.config import load_config

    return load_config(rt.CONFIG, ["device=cpu", "compile=false", "learner_cuda_graphs=false",
                                   f"seed={seed}", "torch_threads=1"])


@torch.no_grad()
def episode(env, seed, policy):
    obs = env.reset(seed=seed)
    total = sync = cost = 0.0
    for t in range(150):
        obs, reward, done, info = env.step(policy(obs, t))
        total += float(reward)
        sync += info["synchronization_reward"]
        cost += info["control_cost"]
        if done != (t == 149):
            raise ValueError("Unexpected Kuramoto episode length")
    return dict(seed=seed, episode_return=total, synchronization=sync, cost=cost)


def fixed(env, feature, gain, seeds, noise, fraction=1.0):
    rows = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        eps = torch.randn(150, len(feature.drivers), generator=gen) * noise
        rows.append(episode(env, seed, lambda obs, t: fraction * torch.tanh(gain * feature.observed(obs) + eps[t])))
    return rows


def avg_return(rows):
    return mean(r["episode_return"] for r in rows)


def probe(inputs, spec, directory):
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.runner import set_seed, evaluate
    from netcc_rl.environments import make_env

    root = rt.ROOT / spec["source_queue"]
    queue = json.loads((root / "queue.json").read_text())
    seeds = spec["probe_seeds"]
    cfg = cpu_config()
    controls = {}
    with contextlib.closing(make_env(cfg)) as env:
        for name in ("global", "neighbor"):
            feature = PhaseFeature.from_config(cfg, name)
            for gain in (-1, 0, 1):
                key = f"{name}-g{gain}"
                controls[key] = trial(directory, key, dict(feature=name, gain=gain, seeds=seeds),
                                      lambda: fixed(env, feature, gain, seeds, 0))
    checkpoints = []
    for j in queue["jobs"]:
        if j["method"] != "independent":
            continue
        def replay():
            cfg = cpu_config(j["seed"])
            cfg.eval_episodes, cfg.eval_seed = len(seeds), seeds[0]
            set_seed(j["seed"], 1)
            with contextlib.closing(make_env(cfg)):
                a = NetCCAgent(cfg)
                payload = torch.load(root / j["result"] / "last.pt", map_location="cpu", weights_only=False)
                a.model.load_state_dict(payload["training"]["model"])
                result = {}
                for mode in ("stochastic", "gaussian_mean"):
                    cfg.eval_policy = mode
                    result[mode] = evaluate(a, cfg)["episode_return"]
                return result
        checkpoints.append(trial(directory, j["id"], dict(seed=j["seed"], resets=seeds,
                                 source=str(root / j["result"])), replay))
    features = {}
    for name in ("global", "neighbor"):
        best = max((-1, 1), key=lambda g: avg_return(controls[f"{name}-g{g}"]))
        differences = [a["episode_return"] - b["episode_return"] for a, b in
                       zip(controls[f"{name}-g{best}"], controls[f"{name}-g0"])]
        effects = paired(differences)
        features[name] = dict(sign=best, effect=effects, lower=effects["ci95"][0])
    return dict(features=features, controls={k: avg_return(v) for k, v in controls.items()},
                checkpoints=checkpoints, focus=inputs["focus"])


def gain_trial(env, feature, spec, method, seed, eval_seeds):
    search = GainSearch(spec, method, seed, feature)
    started = perf_counter()
    evaluations = []
    def assess(step):
        obs = fixed(env, feature, search.gain, eval_seeds, spec["action_noise"])
        evaluations.append(dict(step=step, gain=search.gain, elapsed=perf_counter() - started,
                                episode_return=avg_return(obs), episodes=obs))
    assess(0)
    for i in range(2 * spec["pairs"]):
        env_seed = search.begin(i)
        row = episode(env, env_seed, search.act)
        search.finish(i, row["episode_return"])
        if i % 2:
            assess((i + 1) * 150)
    return dict(method=method, seed=seed, gain=search.gain, steps=300 * spec["pairs"],
                history=search.history, evaluations=evaluations, wall_seconds=perf_counter() - started)


def scalar_stage(inputs, spec, directory, *, validation=False):
    from netcc_rl.environments import make_env

    name = inputs["feature"]
    train_seeds = spec["validation_seeds"] if validation else spec["pilot_seeds"]
    eval_seeds = (list(range(spec["validation_eval_seed"], spec["validation_eval_seed"] + spec["validation_eval_episodes"]))
                  if validation else spec["pilot_eval_seeds"])
    cfg = cpu_config()
    runs = {}
    with contextlib.closing(make_env(cfg)) as env:
        feature = PhaseFeature.from_config(cfg, name)
        controls = {}
        for label, gain, noise in (("zero", 0, 0), ("gain_one", 1, spec["action_noise"]),
                                   ("zero_gain", 0, spec["action_noise"])):
            controls[label] = trial(directory, label, dict(gain=gain, noise=noise, feature=name, resets=eval_seeds),
                                    lambda: fixed(env, feature, gain, eval_seeds, noise))
        for i, seed in enumerate(train_seeds):
            methods = ("shared", "iid") if i % 2 == 0 else ("iid", "shared")
            for method in methods:
                runs[method, seed] = trial(directory, f"{method}-s{seed}",
                    dict(protocol=rt.digest(spec), train_seed=seed, resets=eval_seeds, feature=name, method=method),
                    lambda: gain_trial(env, feature, spec, method, seed, eval_seeds))
    arms = {}
    timed = {m: [] for m in ("shared", "iid")}
    for seed in train_seeds:
        deadline = min(runs[m, seed]["evaluations"][-1]["elapsed"] for m in timed)
        for m in timed:
            candidates = [r for r in runs[m, seed]["evaluations"] if r["elapsed"] <= deadline]
            timed[m].append(candidates[-1])
    for m in timed:
        group = [runs[m, s] for s in train_seeds]
        finals = [v["evaluations"][-1]["episode_return"] for v in group]
        arms[m] = dict(gains=[v["gain"] for v in group], finals=finals,
                       vs_zero=paired([v - avg_return(controls["zero"]) for v in finals]),
                       vs_fixed=paired([v - avg_return(controls["gain_one"]) for v in finals]),
                       at_common_time=[r["episode_return"] for r in timed[m]],
                       common_steps=[r["step"] for r in timed[m]],
                       seconds=[v["wall_seconds"] for v in group])
    paired_effect = paired([a - b for a,b in zip(arms["shared"]["finals"], arms["iid"]["finals"])])
    wall_effect = paired([a - b for a,b in zip(arms["shared"]["at_common_time"], arms["iid"]["at_common_time"])])
    result = dict(feature=name, train_seeds=train_seeds, eval_seeds=eval_seeds, arms=arms,
                  shared_minus_iid=paired_effect, shared_minus_iid_time=wall_effect,
                  controls={k: avg_return(v) for k,v in controls.items()},
                  real_training_steps=2 * len(train_seeds) * 300 * spec["pairs"])
    if validation:
        arm = arms[inputs["candidate"]]
        result["conclusion"] = ("The compact learned feedback beat zero control on held-out resets."
                                if arm["vs_zero"]["ci95"][0] > spec["min_return_gain"] else
                                "The independent compact-policy validation was inconclusive.")
    return result


def execute_stage(stage, inputs, spec, directory, gpus):
    rt.use_reference()
    torch.set_num_threads(1)
    if stage in ("confirm", "transfer"):
        from .feedback_confirm import neural_stage
        return neural_stage(stage, inputs, spec, directory, gpus)
    with rt.device_slot(None):
        if stage == "probe":
            return probe(inputs, spec, directory)
        return scalar_stage(inputs, spec, directory, validation=stage == "validate")
