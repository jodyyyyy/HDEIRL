"""Measure the joint displacement of the actually deployed last collector on its own final replay."""

import argparse
from pathlib import Path
from statistics import median
import sys

import torch

from hdeirl import queue, runtime as rt
from hdeirl.joint_report import digest_file


def gaussian_scores(correlation):
    eigenvalues = torch.linalg.eigvalsh(correlation)
    if eigenvalues[0] <= 0:
        raise ValueError("Collector correlation is not positive definite")
    dim = len(eigenvalues)
    return dict(
        kl_nats=float(-0.5 * eigenvalues.log().sum()),
        rank_fraction=float(eigenvalues.sum().square() / (dim * eigenvalues.square().sum())),
        leading_variance_share=float(eigenvalues[-1] / dim),
        wasserstein_rms=float((eigenvalues.sqrt() - 1).square().mean().sqrt()),
    )


@torch.no_grad()
def measure(archive):
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.runner import set_seed
    from netcc_rl.environments import make_env

    manifest = queue.read(archive / "manifest.json")
    c = manifest["config"]
    cfg = load_config(rt.reference_config(c["environment"], c["arm"]),
                      [f"seed={c['seed']}", "device=cpu", "compile=false", "learner_cuda_graphs=false", "torch_threads=1"])
    set_seed(c["seed"], 1)
    env = make_env(cfg)
    try:
        agent = NetCCAgent(cfg)
        saved = torch.load(archive / "last.pt", map_location="cpu", weights_only=False)
        if saved["identity"] != manifest["identity"] or saved["step"] != c["steps"]:
            raise ValueError("Incomplete collection checkpoint")
        agent.model.load_state_dict(saved["training"]["model"])
        model = agent.model.eval()
        lower = saved["collector"]["chol"]
        corr = lower.double() @ lower.double().T
        ident = torch.eye(len(corr), dtype=corr.dtype)
        if (corr.diag() - 1).abs().max() > 1e-5:
            raise ValueError("Collector changed coordinate marginals")
        scores = gaussian_scores(corr)
        recorded = saved["collector_fits"][-1]["entropy_cost_nats"]
        if abs(scores["kl_nats"] - recorded) > 1e-4:
            raise ValueError("Stored collector differs from online log")
        low, high = 0., 1.
        for _ in range(36):
            mid = (low + high) / 2
            if gaussian_scores(ident + mid * (corr - ident))["kl_nats"] <= 0.125:
                low = mid
            else:
                high = mid
        offsets = c["replay_collection"]["observation_offsets"]
        window = c["replay_collection"]["recent_episodes"]
        obs = torch.cat([ep["obs"][offsets] for ep in saved["episodes"][-window:]])
        features, z = model.encode_actor_features(obs)
        mu, raw = model._pi(z, node_states=features).chunk(2, -1)
        log_std = model.policy_log_std(raw)
        generator = torch.Generator().manual_seed(684000 + c["seed"])
        eps = torch.randn((64, *mu.shape), generator=generator)
        perturb = lambda noise: model._squashed_gaussian(mu, log_std, noise)[0]
        orig = perturb(eps)
        changed = perturb(eps @ lower.T)
        independent = perturb(torch.randn(eps.shape, generator=generator))
        # cfg holds scalar endpoints for the project's continuous-action environments.
        interval = torch.as_tensor(cfg.gaussian_action_high) - torch.as_tensor(cfg.gaussian_action_low)
        rms = lambda x: float((x / interval).square().mean().sqrt())
        return dict(**scores, seed=c["seed"], dim=len(lower), last_fit=saved["collector_fits"][-1]["step"],
                    samples=list(eps.shape), locations=len(obs), capped_strength=low*c["replay_collection"]["strength"],
                    action_shift_fraction_of_range=rms(changed-orig),
                    independent_action_sd_fraction_of_range=rms(independent-orig)/2**0.5,
                    checkpoint_sha256=digest_file(archive / "last.pt"), config_sha256=manifest["config_sha256"])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=rt.RUNS/"three-environment-collection-only-v1")
    parser.add_argument("--out", type=Path, default=rt.RUNS/"collection-geometry-v1")
    args = parser.parse_args()
    rt.use_reference()
    torch.set_num_threads(1)
    spec = queue.read(args.source/"protocol.json")
    args.out.mkdir(exist_ok=True,parents=True)
    summary = {}
    for env in spec["environments"]:
        rows = []
        for seed in spec["seeds"]:
            block = args.source/env/f"s{seed}"
            state = queue.read(block/"queue.json")
            job = next(j for j in state["jobs"] if j["method"]=="replay_collection")
            if job["status"]!="succeeded":
                raise ValueError(f"Waiting for {env}, seed {seed}")
            rows.append(measure(block/job["result"]))
        metrics = ("kl_nats","rank_fraction","leading_variance_share","wasserstein_rms","capped_strength",
                   "action_shift_fraction_of_range","independent_action_sd_fraction_of_range")
        summary[env] = dict(rows=rows,medians={k:median(r[k] for r in rows) for k in metrics})
    rt.write_json(args.out/"evidence.json", dict(created=rt.now(),source=queue.read(args.source/"state.json")["code"],
                  netcc=rt.REVISION,code_sha256=digest_file(Path(__file__)),environments=summary,
                  command=[sys.executable,*sys.argv]))


if __name__=="__main__":
    main()
