"""Estimate an action interaction direction from native E8 critics, then validate it on fresh resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import fcntl
from multiprocessing import get_context
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from . import feedback_loop, runtime as rt
from .exploration import attach_noise
from .factor_gate import fit_strength
from .feedback_stages import trial
from .score import crossed


PROTOCOL = rt.ROOT / "experiments/interaction_direction.json"


def curvature_direction(value, innovations, bound):
    """Estimate the mean mixed Hessian and its leading signed factor, up to sign."""
    eps = innovations.detach().requires_grad_(True)
    # The zero quadratic keeps a Hessian path for constant and affine critics.
    objective = value(eps).sum() + 0.0 * eps.square().sum()
    gradient, = torch.autograd.grad(objective, eps, create_graph=True)
    rows = []
    for i in range(eps.shape[-1]):
        row, = torch.autograd.grad(gradient[:, i].sum(), eps, retain_graph=i+1 < eps.shape[-1])
        rows.append(row.detach().double().mean(0))
    hessian = torch.stack(rows)
    mixed = (hessian + hessian.T) / 2
    mixed.fill_diagonal_(0)
    values, vectors = torch.linalg.eigh(mixed)
    eigenvalue = values[-1].item()
    vector = vectors[:, -1]
    u = bound * vector / vector.abs().max() if eigenvalue > 0 else torch.zeros_like(vector)
    return u.to(innovations), eigenvalue, float(0.5 * (u @ mixed @ u))


def estimate(agent, episodes, spec, seed):
    from netcc_rl.algorithms.proposed.utils.math import two_hot_inv

    model, cfg = agent.model, agent.cfg
    offsets = spec["observation_offsets"]
    n_calibrate = spec["recent_episodes"]
    fit = episodes[-(spec["fit_episodes"] + n_calibrate):-n_calibrate]
    if len(fit) != spec["fit_episodes"]:
        raise ValueError("Insufficient nonoverlapping training episodes")
    with torch.no_grad():
        obs = torch.cat([e["obs"][offsets] for e in fit])
        nodes, z = model.encode_actor_features(obs)
        mu, raw = model._pi(z, node_states=nodes).chunk(2, -1)
        log_std = model.policy_log_std(raw)
        base = torch.randn(mu.shape, generator=torch.Generator().manual_seed(spec["curvature_seed"] + seed))
        eps = torch.cat((base, -base))
        z, mu, log_std = (torch.cat((var, var)) for var in (z, mu, log_std))

    def scaled_value(noise):
        actions, _ = model._squashed_gaussian(mu, log_std, noise)
        logits = model.Q(z, actions, None, return_type="all", detach=True)
        return agent.scale(two_hot_inv(logits, cfg).mean(0))

    return curvature_direction(scaled_value, eps, spec["max_loading"])


def measure(env, seed, source, spec):
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.runner import set_seed, evaluate
    from netcc_rl.environments import make_env

    cfg = load_config(rt.reference_config(env, "E8"), ["device=cpu", "compile=false", "learner_cuda_graphs=false",
                      "torch_threads=1", f"seed={seed}", f"eval_seed={spec['eval_seed']}",
                      f"eval_episodes={spec['eval_episodes']}"])
    set_seed(seed, 1)
    with contextlib.closing(make_env(cfg)):
        agent = NetCCAgent(cfg)
        manifest = feedback_loop.read(source / "manifest.json")
        ckpt = torch.load(source / "last.pt", map_location="cpu", weights_only=False)
        if (manifest["identity"] != ckpt["identity"] or manifest["hdeirl_commit"] != spec["source_revision"] or
                manifest["config"]["method"] != "independent" or ckpt["step"] != manifest["config"]["steps"]):
            raise ValueError("Expected a verified final native checkpoint")
        agent.model.load_state_dict(ckpt["training"]["model"])
        agent.scale.load_state_dict(ckpt["training"]["scale"])
        agent.model.eval()
        u, eigenvalue, derivative = estimate(agent, ckpt["episodes"], spec, seed)
        attach_noise(agent, "latent_factor")
        head = agent.model._pi.exploration
        with torch.no_grad():
            head.weight.zero_()
            head.bias.copy_(torch.atanh(u / head.limit))
        strength, advantages = fit_strength(agent, ckpt["episodes"], spec, seed)
        outcomes = {}
        for value in sorted({0.0, strength, 1.0}):
            head.strength = value
            rows = evaluate(agent, cfg)["episodes"]
            outcomes[str(value)] = [dict(seed=r["seed"], episode_return=r["return"]) for r in rows]
    return dict(seed=seed, chosen=strength, loadings=u.tolist(), eigenvalue=eigenvalue,
                critic_derivative=derivative, training_surrogate_by_episode=advantages, outcomes=outcomes)


def worker(args):
    env, seed, source, directory, spec = args
    rt.use_reference()
    torch.set_num_threads(1)
    settings = dict(environment=env, seed=seed, spec_hash=rt.digest(spec),
                    native=feedback_loop.read(source / "manifest.json")["identity"])
    return trial(directory, f"s{seed}", settings, lambda: measure(env, seed, source, spec),
                 module="hdeirl.interaction_direction")


def summarize(directory, seeds, spec):
    pairs = [feedback_loop.read(directory / f"s{s}" / "result.json")["result"] for s in seeds]
    gains = {"full": [], "selected": []}
    expected = list(range(spec["eval_seed"], spec["eval_seed"] + spec["eval_episodes"]))
    for pair in pairs:
        scores = {}
        for strength, episodes in pair["outcomes"].items():
            if [r["seed"] for r in episodes] != expected:
                raise ValueError("Validation reset pairing changed")
            scores[strength] = np.array([r["episode_return"] for r in episodes])
        gains["full"].append(scores["1.0"] - scores["0.0"])
        gains["selected"].append(scores[str(pair["chosen"])] - scores["0.0"])
    return dict(selected=[r["chosen"] for r in pairs], derivatives=[r["critic_derivative"] for r in pairs],
                effects={k: crossed(v, spec) for k, v in gains.items()})


def run(directory, spec):
    parent = rt.ROOT / spec["source"]
    training = feedback_loop.read(parent / "protocol.json")
    if rt.digest(training) != spec["source_protocol"]:
        raise ValueError("Expected the registered training protocol")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / "state.json"
        state = feedback_loop.read(path) if path.exists() else dict(created=rt.now(), attempts=[], protocol=rt.digest(spec))
        if state["protocol"] != rt.digest(spec):
            raise ValueError("Continue with the original diagnostic protocol")
        if state.get("status") == "succeeded":
            return
        if len(state["attempts"]) >= spec["max_attempts"]:
            raise RuntimeError("Recovery budget exhausted")
        rt.write_json(directory / "protocol.json", spec)
        state["attempts"].append(dict(started=rt.now(), code=rt.command("git", "rev-parse", "HEAD")))
        state.update(status="running", updated=rt.now())
        rt.write_json(path, state)
        try:
            deadline = monotonic() + spec["source_wait_seconds"]
            pending = {(env, seed) for env in spec["environments"] for seed in training["seeds"]}
            active = {}
            with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
                while pending or active:
                    if monotonic() >= deadline:
                        raise TimeoutError("Bounded wait for native checkpoints expired")
                    for key, job in list(active.items()):
                        if job.done():
                            job.result()
                            del active[key]
                    for env, seed in sorted(pending):
                        if len(active) >= 2:
                            break
                        queue_file = parent / env / "queue.json"
                        if not queue_file.exists():
                            continue
                        native = next((j for j in feedback_loop.read(queue_file)["jobs"] if
                                      j["seed"] == seed and j["method"] == "independent" and j["status"] == "succeeded"), None)
                        if native:
                            stage = directory / env
                            stage.mkdir(exist_ok=True)
                            active[env, seed] = pool.submit(worker, (env, seed, parent / env / native["result"], stage, spec))
                            pending.remove((env, seed))
                    if pending or active:
                        sleep(5)
            results = {env: summarize(directory / env, training["seeds"], spec) for env in spec["environments"]}
            for env, result in results.items():
                rt.write_json(directory / env / "evidence.json", result)
            rt.write_json(directory / "evidence.json", dict(environments=results, all_positive=all(
                r["effects"]["selected"]["crossed_ci95"][0] > 0 for r in results.values())))
            state["status"] = "succeeded"
        except BaseException as exc:
            state.update(status="failed", error=repr(exc))
            raise
        finally:
            state.update(updated=rt.now())
            state["attempts"][-1]["ended"] = state["updated"]
            rt.write_json(path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=rt.RUNS / "three-environment-interaction-direction-v1")
    args = parser.parse_args()
    with rt.device_slot(None):
        run(args.out.resolve(), feedback_loop.read(args.protocol))


if __name__ == "__main__":
    main()
