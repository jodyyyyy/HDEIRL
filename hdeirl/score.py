"""Summarize a complete paired queue at equal transitions and equal active wall time."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import mean, median, stdev
import math

import numpy as np
from scipy.stats import t

from . import runtime as rt


def paired(values):
    n = len(values)
    delta = mean(values)
    if n < 2:
        return dict(differences=values, mean=delta, wins=sum(v > 0 for v in values),
                    sd=None, ci95=None, sign_flip_p=None)
    sd = stdev(values)
    width = float(t.ppf(.975, n - 1)) * sd / math.sqrt(n)
    p = None
    if n <= 16:
        observed = abs(sum(values))
        p = sum(abs(sum(a * b for a, b in zip(signs, values))) >= observed - 1e-12
                for signs in itertools.product((-1, 1), repeat=n)) / 2**n
    return dict(differences=values, mean=delta, wins=sum(v > 0 for v in values),
                sd=sd, ci95=[delta - width, delta + width], sign_flip_p=p)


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


def read(path):
    return json.loads(path.read_text())


def summarize(root):
    state, spec = read(root / "queue.json"), read(root / "protocol.json")
    if state["status"] != "succeeded" or rt.digest(spec) != state["protocol_sha256"]:
        raise ValueError("A complete queue with its original protocol is required")
    methods, seeds = spec["methods"], spec["seeds"]
    if "independent" not in methods:
        raise ValueError("A paired screen requires the independent control")
    grid = {}
    for job in state["jobs"]:
        if job["status"] != "succeeded":
            raise ValueError(f"Incomplete job {job['id']}")
        directory = root / job["result"]
        manifest, s = read(directory / "manifest.json"), read(directory / "summary.json")
        key = job["method"], job["seed"]
        expected = {**spec, "method": key[0], "seed": key[1]}
        if (key in grid or (s["method"], s["seed"]) != key or s["steps"] != spec["steps"]
                or s["updates"] != spec["steps"] - spec["warmup"] + 1
                or manifest["status"] != "succeeded" or manifest["hdeirl_commit"] != state["code"]
                or manifest["config_sha256"] != rt.digest(expected)):
            raise ValueError(f"Run identity or accounting mismatch in {directory}")
        grid[key] = s
    if set(grid) != set(itertools.product(methods, seeds)):
        raise ValueError("The paired grid is incomplete")
    deadlines = [min(grid[m, seed]["evaluations"][-1]["elapsed"] for m in methods) for seed in seeds]
    timepoints = {}
    for m in methods:
        for seed, deadline in zip(seeds, deadlines):
            rows = grid[m, seed]["evaluations"]
            timepoints[m, seed] = max((r for r in rows if r["elapsed"] <= deadline),
                                      key=lambda r: r["step"])
    arms = {}
    for method in methods:
        runs = [grid[method, seed] for seed in seeds]
        finals = [s["evaluations"][-1]["episode_return"] for s in runs]
        matched_time = [timepoints[method, seed]["episode_return"] for seed in seeds]
        dt = paired([v - grid["independent", seed]["evaluations"][-1]["episode_return"]
                     for v, seed in zip(finals, seeds)])
        dw = paired([v - timepoints["independent", seed]["episode_return"]
                     for v, seed in zip(matched_time, seeds)])
        ratios = [s["wall_seconds"] / grid["independent", seed]["wall_seconds"] for s, seed in zip(runs, seeds)]
        promote = (method in {"pairs", "phase"} and len(seeds) == 6 and
                   all(v["ci95"][0] > 0 and v["wins"] >= 5 for v in (dt, dw)) and median(ratios) <= 1.10)
        arms[method] = dict(final_returns=finals, mean_final_return=mean(finals),
                            equal_steps=dt, equal_time=dw, equal_time_returns=matched_time,
                            equal_time_steps=[timepoints[method, seed]["step"] for seed in seeds],
                            paired_wall_ratios=ratios, median_slowdown_pct=100 * (median(ratios) - 1),
                            median_steps_s=median(s["steps_per_second"] for s in runs),
                            median_updates_s=median(s["updates_per_second"] for s in runs),
                            median_peak_cuda_MiB=median(s["peak_cuda_bytes"] / 2**20 for s in runs),
                            median_peak_host_MiB=median(s["peak_host_rss_KiB"] / 1024 for s in runs),
                            promote=promote)
    return dict(protocol=spec["name"], code=state["code"], seeds=seeds, deadlines_seconds=deadlines,
                steps=sum(s["steps"] for s in grid.values()), updates=sum(s["updates"] for s in grid.values()),
                worker_hours=sum(a["wall_seconds"] for j in state["jobs"] for a in j["attempts"]
                                 if "wall_seconds" in a) / 3600,
                created=state["created"], completed=state["updated"], arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    args = parser.parse_args()
    score = summarize(args.queue)
    rt.write_json(args.queue / "scoreboard.json", score)
    for method, row in score["arms"].items():
        print(f"{method:12s}  final={row['mean_final_return']:.3f}  "
              f"paired step/time deltas={row['equal_steps']['mean']:+.3f}/{row['equal_time']['mean']:+.3f}  "
              f"slowdown={row['median_slowdown_pct']:+.1f}%  promote={row['promote']}")


if __name__ == "__main__":
    main()
