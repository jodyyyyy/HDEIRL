"""Select a joint noise strength from training replay and test it on fresh resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from time import monotonic, sleep

import numpy as np
import torch

from . import feedback_loop, runtime as rt
from .exploration import attach_noise
from .feedback_stages import trial
from .score import crossed


PROTOCOL = rt.ROOT / "experiments/factor_gate.json"


def select_strength(advantages):
    """Require a gain in both chronological halves, breaking ties toward independence."""
    viable = []
    for strength, gains in advantages.items():
        half = len(gains) // 2
        if mean(gains[:half]) > 0 and mean(gains[half:]) > 0:
            viable.append(strength)
    return max(viable, key=lambda x: (mean(advantages[x]), -x)) if viable else 0.0


@torch.no_grad()
def fit_strength(agent, episodes, spec, seed):
    from netcc_rl.algorithms.proposed.utils.math import two_hot_inv

    model, cfg = agent.model, agent.cfg
    blocks = episodes[-spec["recent_episodes"]:]
    offsets = spec["observation_offsets"]
    observations = torch.cat([episode["obs"][offsets] for episode in blocks])
    nodes, z = model.encode_actor_features(observations)
    mu, raw = model._pi(z, node_states=nodes).chunk(2, -1)
    log_std = model.policy_log_std(raw)
    factor = model._pi.exploration
    loadings = factor.loadings(z)
    generator = torch.Generator().manual_seed(spec["mc_seed"] + seed)
    base = torch.randn(spec["antithetic_pairs"], *mu.shape, generator=generator)
    eps = torch.cat((base, -base))
    latents = z.expand(len(eps), -1, -1).reshape(-1, z.shape[-1])
    objectives = {}
    for strength in spec["strengths"]:
        eta, log_det = factor.transform(eps, strength ** 0.5 * loadings)
        actions, _ = model._squashed_gaussian(mu, log_std, eta)
        logits = model.Q(latents, actions.reshape(-1, cfg.action_dim), None, return_type="all", detach=True)
        q = two_hot_inv(logits, cfg).mean(0).reshape(len(eps), len(z))
        # All univariate squash-Jacobian expectations agree at matched margins.
        entropy_change = cfg.entropy_coef * log_det.squeeze(-1) / cfg.action_dim
        objectives[strength] = agent.scale(q).mean(0) + entropy_change
    advantages = {
        strength: (value - objectives[0.0]).reshape(len(blocks), len(offsets)).mean(1).tolist()
        for strength, value in objectives.items()
    }
    return select_strength(advantages), advantages


def experiment(env_name, seed, queue_dir, dirs, spec):
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.runner import set_seed, evaluate
    from netcc_rl.environments import make_env

    outcomes = {}
    source = feedback_loop.read(queue_dir / "protocol.json")
    for method in ("independent", "latent_factor"):
        settings = ["device=cpu", "compile=false", "learner_cuda_graphs=false", "torch_threads=1",
                    f"seed={seed}", f"eval_seed={spec['eval_seed']}", f"eval_episodes={spec['eval_episodes']}"]
        cfg = load_config(rt.reference_config(env_name, source["arm"]), settings)
        set_seed(seed, 1)
        # make_env resolves the exact upstream observation, actuator and action layout.
        with contextlib.closing(make_env(cfg)):
            agent = NetCCAgent(cfg)
            directory = queue_dir / dirs[method]
            manifest = feedback_loop.read(directory / "manifest.json")
            check = torch.load(directory / "last.pt", weights_only=False, map_location="cpu")
            if check["identity"] != manifest["identity"] or check["step"] != source["steps"]:
                raise ValueError(f"Inconsistent final training checkpoint in {directory}")
            if method == "latent_factor":
                attach_noise(agent, method)
            agent.model.load_state_dict(check["training"]["model"])
            agent.scale.load_state_dict(check["training"]["scale"])
            agent.model.eval()
            if method == "latent_factor":
                chosen, advantages = fit_strength(agent, check["episodes"], spec, seed)
                strengths = sorted({0.0, 1.0, chosen})
            else:
                strengths = [None]
            for strength in strengths:
                if strength is not None:
                    agent.model._pi.exploration.strength = strength
                rows = evaluate(agent, cfg)["episodes"]
                label = method if strength is None else str(strength)
                outcomes[label] = [dict(seed=r["seed"], episode_return=r["return"]) for r in rows]
    return dict(seed=seed, chosen=chosen, training_surrogate_by_episode=advantages, outcomes=outcomes)


def worker(args):
    env_name, seed, queue_dir, dirs, spec, directory = args
    rt.use_reference()
    torch.set_num_threads(1)
    settings = dict(spec_hash=rt.digest(spec), environment=env_name, seed=seed, source={
        method: feedback_loop.read(queue_dir / name / "manifest.json")["identity"] for method, name in dirs.items()
    })
    return trial(directory, f"s{seed}", settings, lambda: experiment(env_name, seed, queue_dir, dirs, spec),
                 module="hdeirl.factor_gate")


def run_environment(stage, inputs, spec, directory):
    source = rt.ROOT / spec["source"]
    deadline = monotonic() + spec["source_wait_seconds"]
    while not (source / stage / "evidence.json").is_file():
        if (source / "state.json").exists() and feedback_loop.read(source / "state.json")["status"] == "failed":
            raise RuntimeError("The paired training queue requires recovery")
        if monotonic() >= deadline:
            raise TimeoutError("The bounded wait for training evidence expired")
        sleep(15)

    settings = feedback_loop.read(source / "protocol.json")
    if rt.digest(settings) != spec["source_protocol"]:
        raise ValueError("Training protocol differs from the frozen diagnostic")
    queue_dir = source / stage
    queue = feedback_loop.read(queue_dir / "queue.json")
    if queue["status"] != "succeeded" or queue["code"] != spec["source_revision"]:
        raise ValueError("The original, complete training queue is required")
    tasks = []
    for seed in settings["seeds"]:
        dirs = {j["method"]: j["result"] for j in queue["jobs"] if j["seed"] == seed and j["status"] == "succeeded"}
        if set(dirs) != {"independent", "latent_factor"}:
            raise ValueError("Missing complete checkpoint pair")
        tasks.append((stage, seed, queue_dir, dirs, spec, directory))
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        pairs = list(pool.map(worker, tasks))

    deltas = {k: [] for k in ("learned_heads", "full_minus_diagonal", "gated_minus_diagonal", "gated_minus_native")}
    expected = list(range(spec["eval_seed"], spec["eval_seed"] + spec["eval_episodes"]))
    for row in pairs:
        outcomes = row["outcomes"]
        if any([v["seed"] for v in vals] != expected for vals in outcomes.values()):
            raise ValueError("Holdout reset pairing changed")
        values = {k: np.asarray([r["episode_return"] for r in episodes]) for k, episodes in outcomes.items()}
        selected = values[str(row["chosen"])]
        deltas["learned_heads"].append(values["0.0"] - values["independent"])
        deltas["full_minus_diagonal"].append(values["1.0"] - values["0.0"])
        deltas["gated_minus_diagonal"].append(selected - values["0.0"])
        deltas["gated_minus_native"].append(selected - values["independent"])
    return dict(selected=[r["chosen"] for r in pairs], effects={k: crossed(v, spec) for k, v in deltas.items()})


def advance(stage, result, inputs, spec):
    stages = spec["environments"] + ["done"]
    return stages[stages.index(stage) + 1], {}, "Frozen-weight holdout completed for this environment."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=rt.RUNS / "three-environment-factor-gate-v1")
    args = parser.parse_args()
    spec = feedback_loop.read(args.protocol)
    with rt.device_slot(None):
        feedback_loop.run(args.out.resolve(), spec, run_environment, first_stage=spec["environments"][0],
                          transition=advance)


if __name__ == "__main__":
    main()
