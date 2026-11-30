"""Inspect conditional correlations and time policy/learner calls on matched states."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

from . import runtime as rt
from .screen import read_protocol, restore_training


def spectrum(matrix):
    import torch

    values = torch.linalg.eigvalsh(matrix.double()).clamp_min(0)
    probabilities = values / values.sum()
    rank = (-torch.special.xlogy(probabilities, probabilities).sum()).exp().item()
    offdiag = matrix - matrix.diag().diag()
    d = matrix.size(0)
    return dict(dim=d, effective_rank=rank, min_eigen=values[0].item(), max_eigen=values[-1].item(),
                mean_abs_offdiag=offdiag.abs().sum().item() / max(1, d * (d - 1)))


def inspect_arm(job, spec, checkpoint, obs, hardware):
    import torch
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.replay.buffer import Buffer
    from netcc_rl.algorithms.proposed.runner import set_seed
    from netcc_rl.environments import make_env
    from .exploration import attach_noise
    from .transport import TransportAgent

    dev, method = hardware["device"], job["method"]
    cfg = load_config(rt.CONFIG, [f"device={dev}", "compile=false", "learner_cuda_graphs=false",
                                  f"steps={spec['steps']}", f"batch_size={spec['batch_size']}",
                                  f"warmup_steps={spec['warmup']}", f"seed={job['seed']}"])
    set_seed(job["seed"], 1)
    make_env(cfg).close()
    agent = TransportAgent(cfg, spec["transport"]) if method == "qflow" else NetCCAgent(cfg)
    if method in ("phase", "pairs"):
        attach_noise(agent, method)
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    restore_training(agent, saved["training"])
    buf = Buffer(cfg)
    for rows in saved["episodes"]:
        buf.add(rows)

    def measure(call, repeats):
        def sync():
            if dev != "cpu":
                torch.cuda.synchronize()
        timings = []
        for _ in range(3):
            sync()
            start = perf_counter()
            for _ in range(repeats):
                call()
            sync()
            timings.append((perf_counter() - start) / repeats)
        return median(timings)

    diagnostics = []
    with torch.no_grad():
        eye = torch.eye(cfg.action_dim, device=dev)
        generator = torch.Generator(device=dev).manual_seed(9187)
        for state in obs:
            noise = torch.randn(1024, cfg.action_dim, device=dev, generator=generator)
            x = state.to(dev).expand(len(noise), -1)
            a = agent.act(x, noise=noise, return_cpu=False).double()
            active = a.var(0) > 0
            row = {"active_actions": int(active.sum())}
            if row["active_actions"] >= 2:
                row["executed"] = spectrum(torch.corrcoef(a[:, active].T))
            if method != "qflow":
                factor = eye
                if method != "independent":
                    nodes, _ = agent.model.encode_actor_features(x[:1])
                    factor, _ = agent.model._pi.exploration(eye, nodes[0])
                row["standard_noise"] = spectrum(factor.double().T @ factor.double())
            diagnostics.append(row)
        # Each collection call includes observation transfer and a CPU action, as in E8.
        for _ in range(8):
            agent.act(obs[0])
        sampling = measure(lambda: agent.act(obs[0]), 32)
    # Eight updates span one transport target fit. The benchmark mutates only this in-memory copy.
    for _ in range(8):
        agent.update(buf)
    learner = measure(lambda: agent.update(buf), 8)
    return dict(fixed_states=diagnostics, policy_us=sampling * 1e6, learner_ms=learner * 1e3,
                mean_executed_rank=mean(r["executed"]["effective_rank"] for r in diagnostics
                                        if "executed" in r))


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, choices=range(4))
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    rt.use_reference()
    spec = read_protocol(args.queue / "protocol.json")
    queue = json.loads((args.queue / "queue.json").read_text())
    if queue["status"] != "succeeded":
        raise ValueError("Expected a complete queue")
    jobs = {j["method"]: j for j in queue["jobs"] if j["seed"] == args.seed}
    with rt.device_slot(args.gpu) as hardware:
        out = rt.new_run(f"diagnostic-s{args.seed}")
        print(out, flush=True)
        paths = {k: args.queue / j["result"] / "last.pt" for k, j in jobs.items()}
        indices = [15, 45, 75, 105, 135]
        saved = torch.load(paths["independent"], weights_only=False, map_location="cpu")
        obs = saved["episodes"][0]["obs"][indices].clone()
        del saved
        settings = dict(queue=str(args.queue), training_commit=queue["code"], seed=args.seed,
                        rollout_rows=indices, samples=1024, protocol_sha256=rt.digest(spec),
                        timing_blocks=3, policy_calls_per_block=32, learner_updates_per_block=8)
        manifest = rt.provenance(settings, hardware, [sys.executable, "-m", "hdeirl.diagnose", *sys.argv[1:]])
        manifest["status"] = "running"
        rt.write_json(out / "manifest.json", manifest)
        try:
            result = {k: inspect_arm(j, spec, paths[k], obs, hardware) for k, j in jobs.items()}
            rt.write_json(out / "diagnostics.json", result)
            manifest["status"] = "succeeded"
        except BaseException as exc:
            manifest.update(status="failed", error=repr(exc))
            raise
        finally:
            manifest["ended"] = rt.now()
            rt.write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
