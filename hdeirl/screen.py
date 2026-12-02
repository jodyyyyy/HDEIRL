"""Bounded, resumable eager actor experiments on the three pinned benchmarks."""

import argparse
import contextlib
from copy import copy
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
from time import perf_counter

from . import runtime as rt


PROTOCOL = rt.ROOT / "experiments/screen.json"
METHODS = ("independent", "pairs", "phase", "qflow", "feedback_shared", "feedback_iid", "latent_factor", "replay_collection", "wm_curiosity")
EPISODE = 150


def read_protocol(path):
    spec = json.loads(Path(path).read_text())
    environment = spec.get("environment", "kuramoto")
    rt.reference_config(environment, spec["arm"])
    if environment != "kuramoto" and set(spec["methods"]) - {"independent", "latent_factor", "replay_collection", "wm_curiosity"}:
        raise ValueError("The cross-environment screen supports native and latent-factor sampling")
    if spec.get("assessment", "deployed") not in ("deployed", "common_diagonal"):
        raise ValueError("Unknown evaluation distribution")
    if spec["arm"] not in ("E8", "E0") or any(spec[k] <= 0 or spec[k] % EPISODE
                                              for k in ("steps", "checkpoint_every")):
        raise ValueError("Use E8 or E0 and positive whole-episode training/checkpoint budgets")
    if not (EPISODE <= spec["warmup"] < spec["steps"] and 0 < spec["eval_every"] <= spec["steps"]
            and spec["batch_size"] > 0 and spec["eval_episodes"] > 0 and spec["time_limit_seconds"] > 0):
        raise ValueError("Invalid training or evaluation budget")
    if (not spec["methods"] or not set(spec["methods"]) <= set(METHODS) or not spec["seeds"]
            or any(len(set(spec[k])) != len(spec[k]) for k in ("methods", "seeds"))):
        raise ValueError("Use a finite list of distinct methods and seeds")
    if "replay_collection" in spec["methods"]:
        c = spec["replay_collection"]
        if (not 0 <= c["strength"] < 1 or c["recent_episodes"] < 1 or c["lag"] < 1 or
                not c["observation_offsets"] or min(c["observation_offsets"]) < 0 or
                max(c["observation_offsets"]) + c["lag"] > EPISODE):
            raise ValueError("Invalid replay window or correlation strength")
    if "wm_curiosity" in spec["methods"]:
        c = spec["curiosity"]
        source_step = spec["continuation"]["step"]
        if (source_step % EPISODE or not spec["warmup"] < source_step < spec["steps"]
                or c["block"] <= 0 or EPISODE % c["block"] or not 1 <= c["horizon"] <= c["block"]
                or not 0 < c["coordinate_cap"] < 1 or not 0 < c["norm_cap"] < 1):
            raise ValueError("Invalid curiosity continuation, update block or Gaussian bounds")
    if "qflow" in spec["methods"]:
        tr = spec["transport"]
        if min(tr[k] for k in ("gradient_steps", "euler_steps", "every_updates", "batch", "step_size")) <= 0:
            raise ValueError("Invalid transport configuration")
    if any(m.startswith("feedback_") for m in spec["methods"]):
        fb = spec["feedback"]
        if not (0 < 2 * fb["pairs"] * EPISODE <= spec["warmup"] and fb["perturbation"] > 0
                and 0 < fb["residual_fraction"] <= 1):
            raise ValueError("Feedback calibration must fit inside the warmup budget")
    return spec


def capture_rng(env, agent, torch, np):
    raw = env.unwrapped
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state() if agent.device.type == "cuda" else None,
                 evaluation=agent.eval_generator.get_state(), gym=raw.np_random.bit_generator.state,
                 actions=raw.action_space.np_random.bit_generator.state)
    if hasattr(raw, "sim"):
        state["graph"] = {k: getattr(raw.sim, k).clone() for k in ("state", "elapsed", "reset_keys", "reset_counter")}
    else:
        state.update(simulator=raw.backend.torch_generator.get_state(), physics_python=raw.backend.py_random.getstate())
    return state


def restore_rng(state, env, agent, torch, np):
    raw = env.unwrapped
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    agent.eval_generator.set_state(state["evaluation"])
    if "graph" in state:
        for key, value in state["graph"].items():
            getattr(raw.sim, key).copy_(value)
    else:
        raw.backend.torch_generator.set_state(state["simulator"])
        raw.backend.py_random.setstate(state["physics_python"])
    raw.np_random.bit_generator.state = state["gym"]
    raw.action_space.np_random.bit_generator.state = state["actions"]


def optimizer_snapshot(optimizer, module):
    names = {id(p): name for name, p in module.named_parameters()}
    groups = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    return {"state": optimizer.state_dict(), "names": groups}


def restore_optimizer(optimizer, module, snapshot):
    params = dict(module.named_parameters())
    groups = snapshot["names"]
    if len(groups) != len(optimizer.param_groups):
        raise ValueError("Checkpoint optimizer group count differs")
    for group, names in zip(optimizer.param_groups, groups):
        ordered = [params[name] for name in names]
        if set(map(id, ordered)) != set(map(id, group["params"])):
            raise ValueError("Checkpoint optimizer membership differs")
        group["params"] = ordered
    optimizer.load_state_dict(snapshot["state"])


def training_state(agent):
    state = dict(model=agent.model.state_dict(), optimizer=optimizer_snapshot(agent.optim, agent.model),
                 actor_optimizer=optimizer_snapshot(agent.pi_optim, agent.model), scale=agent.scale.state_dict())
    if hasattr(agent, "field"):
        state.update(field=agent.field.state_dict(), field_optimizer=agent.field_optim.state_dict(),
                     gradient_updates=agent.gradient_updates)
    return state


def restore_training(agent, state):
    agent.model.load_state_dict(state["model"])
    restore_optimizer(agent.optim, agent.model, state["optimizer"])
    restore_optimizer(agent.pi_optim, agent.model, state["actor_optimizer"])
    agent.scale.load_state_dict(state["scale"])
    if hasattr(agent, "field"):
        agent.field.load_state_dict(state["field"])
        agent.field_optim.load_state_dict(state["field_optimizer"])
        agent.gradient_updates = state["gradient_updates"]


@contextlib.contextmanager
def diagonal_evaluator(model, enabled):
    if not enabled:
        yield
        return
    joint_policy = model.pi
    model.pi = type(model).pi.__get__(model)
    try:
        yield
    finally:
        model.pi = joint_policy


def execute(out, spec, method, seed, hardware, resume, stop_after):
    import numpy as np
    import torch
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.replay.buffer import Buffer
    from netcc_rl.algorithms.proposed.runner import set_seed, record, evaluate
    from netcc_rl.environments import make_env
    from .exploration import attach_noise, factor_diagnostics
    from .transport import TransportAgent

    device = hardware["device"]
    config = {**spec, "method": method, "seed": seed}
    settings = [f"device={device}", f"seed={seed}", f"steps={spec['steps']}",
                f"warmup_steps={spec['warmup']}", f"batch_size={spec['batch_size']}",
                f"eval_episodes={spec['eval_episodes']}", f"eval_seed={spec['eval_seed']}",
                "compile=false", "learner_cuda_graphs=false", "torch_threads=1"]
    cfg = load_config(rt.reference_config(spec.get("environment", "kuramoto"), spec["arm"]), settings)
    set_seed(seed, 1)
    torch.use_deterministic_algorithms(True)
    manifest = rt.provenance(config, hardware, [sys.executable, "-m", "hdeirl.screen", *sys.argv[1:]])
    manifest["python_hash_seed"] = os.environ.get("PYTHONHASHSEED")
    # Same software and device class are required for exact continuation.
    identity = rt.digest(dict(config=config, netcc=rt.REVISION, code=manifest["hdeirl_commit"],
                              torch=torch.__version__, cuda=torch.version.cuda, device=device,
                              gpu=hardware.get("gpu"), driver=hardware.get("driver"),
                              python=platform.python_version()))
    with contextlib.closing(make_env(cfg)) as env:
        if cfg.episode_length != EPISODE or cfg.utd_ratio != 1 or cfg.initial_updates != 0:
            raise ValueError("The runner requires the pinned episode and update cadence")
        agent = TransportAgent(cfg, spec["transport"]) if method == "qflow" else NetCCAgent(cfg)
        calibration = None
        if method in ("pairs", "phase", "latent_factor"):
            attach_noise(agent, method)
        if method.startswith("feedback_"):
            from .feedback import GainSearch, PhaseFeature, attach_feedback
            fb = spec["feedback"]
            attach_feedback(agent, fb)
            calibration = GainSearch(fb, method.removeprefix("feedback_"), seed,
                                     PhaseFeature.from_config(cfg, fb["feature"]))
        curiosity = None
        collector, collector_fits = None, []
        if method == "replay_collection":
            from .replay_collection import ReplayCollection
            collector = ReplayCollection(cfg.action_dim, spec["replay_collection"], agent.device)
        if method == "wm_curiosity":
            from .wm_curiosity import CuriosityNoise, save_optimizer
            curiosity = CuriosityNoise(cfg.latent_dim,cfg.action_dim,spec["curiosity"],seed,agent.device)
        buffer = Buffer(cfg)
        episodes, evaluations, collection = [], [], []
        step = updates = 0
        elapsed = 0.0
        manifest_path = out / "manifest.json"
        checkpoint = out / "last.pt"
        branch_step = spec.get("continuation",{}).get("step",0)
        parent_updates = branch_step-spec["warmup"]+1 if branch_step else 0
        if resume:
            original = json.loads(manifest_path.read_text())
            if original["identity"] != identity or original["status"] == "succeeded":
                raise ValueError("Resume requires the original identity and an unfinished run")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("Checkpoint identity mismatch")
            manifest = original
            manifest.setdefault("resumes", []).append(rt.now())
            restore_training(agent, saved["training"])
            if calibration is not None:
                calibration.load_state_dict(saved["calibration"])
            if collector is not None:
                collector.load_state_dict(saved["collector"])
                collector_fits = saved["collector_fits"]
            if curiosity is not None:
                from .wm_curiosity import restore_noise
                restore_noise(curiosity,saved)
                collector_fits = saved["collector_fits"]
            episodes, evaluations, collection = saved["episodes"], saved["evaluations"], saved["collection"]
            for rows in episodes:
                buffer.add(rows)
            step, updates, elapsed = saved["step"], saved["updates"], saved["elapsed"]
            env.reset(seed=seed)  # consume the constructor's pending seed, then restore the streams
            restore_rng(saved["rng"], env, agent, torch, np)
        elif manifest_path.exists() or checkpoint.exists():
            raise FileExistsError(f"Run already started: {out}")
        elif branch_step:
            from .wm_curiosity import parent_checkpoint
            parent, manifest["parent"] = parent_checkpoint(spec,seed,device)
            restore_training(agent,parent["training"])
            episodes = parent["episodes"]
            for episode in episodes:
                buffer.add(episode)
            env.reset(seed=seed)
            restore_rng(parent["rng"],env,agent,torch,np)
            step, updates = parent["step"], parent["updates"]
            del parent
        manifest.update(identity=identity, status="running", run_id=out.name,
                        resolved_config_sha256=rt.digest(vars(cfg)))
        rt.write_json(manifest_path, manifest)
        if device != "cpu":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        eval_steps = set(spec.get("evaluation_steps", range(spec["eval_every"], spec["steps"] + 1, spec["eval_every"])))
        eval_steps.add(spec["steps"])

        def wall():
            if device != "cpu":
                torch.cuda.synchronize()
            return elapsed + perf_counter() - start

        def assess():
            common = spec.get("assessment") == "common_diagonal" and method == "latent_factor"
            with diagonal_evaluator(agent.model, common):
                result = evaluate(agent, cfg)
            evaluations.append(dict(step=step, updates=updates, elapsed=wall(),
                                    episode_return=result["episode_return"],
                                    episodes=[{k: v for k, v in row.items() if k != "act_latency_ms"}
                                              for row in result["episodes"]]))

        try:
            if curiosity is not None and not resume:
                curiosity.calibrate(agent,episodes)
            if not evaluations:
                assess()
            while step < spec["steps"]:
                episode_index = step // EPISODE
                calibrating = calibration is not None and episode_index < 2 * calibration.spec["pairs"]
                reset_seed = calibration.begin(episode_index) if calibrating else (seed if step == 0 else None)
                obs = env.reset(seed=reset_seed)
                rows = [record(obs, action_dim=cfg.action_dim)]
                order, saturated, reached, total = [], 0, False, 0.0
                for i in range(EPISODE):
                    if collector is not None and step >= spec["warmup"]:
                        if step == spec["warmup"] or i == 0:
                            collector_fits.append(collector.refresh(agent, episodes, step))
                        act = collector.act(agent, obs)
                    elif curiosity is not None:
                        act, curiosity_draw = curiosity.draw(agent,obs)
                    elif calibrating:
                        act = calibration.act(obs, i)
                    else:
                        act = env.rand_act() if step < spec["warmup"] else agent.act(obs)
                    obs, reward, done, info = env.step(act)
                    step += 1
                    if curiosity is not None:
                        fitted = curiosity.observe(agent,curiosity_draw,obs,step)
                        if fitted is not None:
                            collector_fits.append(fitted)
                    rows.append(record(obs, act, reward, info["terminated"], action_dim=cfg.action_dim))
                    if done != (i + 1 == EPISODE) or bool(info["terminated"]):
                        raise RuntimeError("Unexpected simulator episode boundary")
                    if "order_parameter" in info:
                        order.append(info["order_parameter"])
                        reached |= info.get("first_sync_threshold_step") is not None
                    saturated += int((act.abs() >= 0.99).sum())
                    total += float(reward)
                    if done:
                        episode = torch.cat(rows)
                        episodes.append(episode)
                        buffer.add(episode)
                    if step >= spec["warmup"] and buffer.num_eps:
                        metrics = agent.update(buffer)
                        if not torch.stack([v.reshape(()) for v in metrics.values()]).isfinite().all():
                            raise FloatingPointError("Nonfinite learner metric")
                        updates += 1
                    if not done and step in eval_steps:
                        assess()
                if calibrating:
                    calibration.finish(episode_index, total)
                    agent.model._pi.feedback_gain.fill_(calibration.gain)
                collected = dict(step=step, episode_return=total, saturation=saturated / (EPISODE * cfg.action_dim))
                if order:
                    collected.update(mean_order=float(np.mean(order)), order_min=min(order), order_max=max(order), reached_sync=reached)
                collection.append(collected)
                if step in eval_steps:
                    assess()
                if step % spec["checkpoint_every"] == 0 or step in (stop_after, spec["steps"]):
                    state = dict(identity=identity, step=step, updates=updates, elapsed=wall(),
                                 training=training_state(agent), episodes=episodes, collection=collection,
                                 evaluations=evaluations, rng=capture_rng(env, agent, torch, np))
                    if calibration is not None:
                        state["calibration"] = calibration.state_dict()
                    if collector is not None:
                        state.update(collector=collector.state_dict(), collector_fits=collector_fits)
                    if curiosity is not None:
                        state.update(collector=curiosity.state_dict(),curiosity_optimizer=save_optimizer(curiosity),
                                     collector_fits=collector_fits)
                    tmp = checkpoint.with_suffix(".tmp")
                    torch.save(state, tmp)
                    os.replace(tmp, checkpoint)
                    rt.write_json(out / "progress.json", dict(step=step, updates=updates, elapsed=wall(),
                                                              evaluations=evaluations, collection=collection))
                if step == stop_after and step < spec["steps"]:
                    manifest.update(status="paused", step=step, ended=rt.now())
                    rt.write_json(manifest_path, manifest)
                    return
            duration = wall()
            if updates != spec["steps"] - spec["warmup"] + 1:
                raise RuntimeError("Learner update count differs from the E8 protocol")
            summary = dict(method=method, seed=seed, steps=step, updates=updates, wall_seconds=duration,
                           steps_per_second=(step-branch_step) / duration, updates_per_second=(updates-parent_updates) / duration,
                           peak_cuda_bytes=torch.cuda.max_memory_allocated() if device != "cpu" else 0,
                           peak_host_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           evaluations=evaluations, collection=collection)
            if calibration is not None:
                summary["calibration"] = calibration.state_dict()
            if method == "latent_factor":
                obs = torch.cat([ep["obs"][::15] for ep in episodes[-3:]]).to(agent.device)
                summary["noise_diagnostics"] = factor_diagnostics(agent.model, obs, spec["eval_seed"])
                if spec.get("assessment") == "common_diagonal":
                    deployment = evaluate(agent, cfg)
                    summary["joint_deployment"] = [dict(seed=r["seed"], episode_return=r["return"]) for r in deployment["episodes"]]
            if branch_step:
                summary.update(timed_transitions=step-branch_step,timed_updates=updates-parent_updates,
                               parent=manifest["parent"])
            if collector is not None or curiosity is not None:
                summary["collector_fits"] = collector_fits
            if spec.get("validation"):
                heldout = copy(cfg)
                heldout.eval_seed = spec["validation"]["seed"]
                heldout.eval_episodes = spec["validation"]["episodes"]
                with diagonal_evaluator(agent.model, method == "latent_factor"):
                    summary["validation"] = [dict(seed=r["seed"], episode_return=r["return"])
                                             for r in evaluate(agent, heldout)["episodes"]]
            rt.write_json(out / "summary.json", summary)
            manifest.update(status="succeeded", ended=rt.now(), step=step)
        except BaseException as exc:
            manifest.update(status="failed", ended=rt.now(), error=repr(exc))
            raise
        finally:
            rt.write_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Checkpoint and pause on an episode boundary")
    args = parser.parse_args()
    spec = read_protocol(args.protocol)
    if args.stop_after is not None and not (0 < args.stop_after <= spec["steps"] and args.stop_after % EPISODE == 0):
        parser.error("stop-after must be a positive episode boundary within the run")
    if args.resume and args.out is None:
        parser.error("resume requires the existing run directory")
    rt.use_reference()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with rt.device_slot(args.gpu) as hardware:
        out = args.out or rt.new_run(f"E8-{args.method}-s{args.seed}")
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(out, flush=True)
            execute(out, spec, args.method, args.seed, hardware, args.resume, args.stop_after)


if __name__ == "__main__":
    # TensorDict's ensemble parameter traversal also affects floating-point reductions.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, "-m", "hdeirl.screen", *sys.argv[1:]],
                  dict(os.environ, PYTHONHASHSEED="0"))
    main()
