"""Run matched CPU seed blocks for a behavior-only noise module on all three E8 tasks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from . import queue, runtime as rt, score


PROTOCOL = rt.ROOT / "experiments/collection_only.json"


def run_lane(environment, seeds, core, directory, spec):
    for seed in seeds:
        block = directory / f"s{seed}"
        block.mkdir(parents=True, exist_ok=True)
        source = {k:v for k,v in spec.items() if k != "environments"}
        order = spec["methods"] if spec["seeds"].index(seed) % 2 == 0 else list(reversed(spec["methods"]))
        source.update(environment=environment, seeds=[seed], methods=order)
        scheduler = block / "input.json"
        state = block / "queue.json"
        if scheduler.exists() and queue.read(scheduler) != source:
            raise ValueError(f"Seed block settings changed in {block}")
        rt.write_json(scheduler, source)
        if state.is_file() and queue.read(state)["status"] == "succeeded":
            continue
        args = ["taskset", "-c", str(core), sys.executable, "-m", "hdeirl.queue", "--out", str(block),
                "--protocol", str(scheduler)]
        if state.exists():
            args.append("--resume")
        with (block / "supervisor.log").open("a") as log:
            print(rt.now(), *args, file=log, flush=True)
            subprocess.run(args, cwd=rt.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def summarize(directory, spec, cores):
    import torch
    from .verify import exact

    rows, validation = [], []
    for i, seed in enumerate(spec["seeds"]):
        block = directory / f"s{seed}"
        state = queue.read(block / "queue.json")
        base, candidate = spec["methods"]
        runs = {j["method"]: block / j["result"] for j in state["jobs"]}
        captures = [torch.load(runs[m] / "last.pt", map_location="cpu", weights_only=False)
                    for m in (base, candidate)]
        warm = spec.get("continuation",{}).get("step", spec["warmup"]) // 150
        exact(captures[0]["episodes"][:warm], captures[1]["episodes"][:warm], "random warmup")
        summaries = [queue.read(runs[m] / "summary.json") for m in (base, candidate)]
        if "continuation" in spec:
            if summaries[0]["parent"] != summaries[1]["parent"] or any(
                    s["timed_updates"]!=spec["steps"]-spec["continuation"]["step"] for s in summaries):
                raise ValueError("Mismatched parent or continuation budget")
        initial = [s["evaluations"][0]["episodes"] for s in summaries]
        exact(initial[0], initial[1], "initial evaluation")
        expected = range(spec["validation"]["seed"], spec["validation"]["seed"] + spec["validation"]["episodes"])
        if any([v["seed"] for v in s["validation"]] != list(expected) for s in summaries):
            raise ValueError("Held-out resets differ between arms")
        deltas = [b["episode_return"] - a["episode_return"]
                  for a,b in zip(*(s["validation"] for s in summaries))]
        validation.append(deltas)
        entry = score.summarize(block)
        arm = entry["arms"][candidate]
        rows.append(dict(seed=seed, core=cores[i % len(cores)], steps=arm["equal_steps"]["mean"],
                         time=arm["equal_time"]["mean"], ratio=arm["paired_wall_ratios"][0],
                         cutoff_steps=[entry["arms"][m]["equal_time_steps"][0] for m in (base, candidate)],
                         throughput=[s["steps_per_second"] for s in summaries],
                         updates_s=[s["updates_per_second"] for s in summaries],
                         host_MiB=[s["peak_host_rss_KiB"]/1024 for s in summaries],
                         worker_hours=entry["worker_hours"], common_warmup_episodes=warm,
                         last_fit=summaries[1]["collector_fits"][-1], holdout_differences=deltas))
    steps, wall = (score.paired([r[k] for r in rows]) for k in ("steps","time"))
    fresh = score.crossed(validation,spec)
    ratio = median(r["ratio"] for r in rows)
    passed = min(steps["ci95"][0],wall["ci95"][0],fresh["crossed_ci95"][0]) > 0 and ratio <= 1 + spec["max_slowdown"]
    return dict(rows=rows, equal_steps=steps, equal_time=wall, heldout=fresh, median_slowdown_pct=100*(ratio-1),
                passed=bool(passed))


def run(root, spec, cores):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "state.json"
        if path.exists():
            state = queue.read(path)
            if (state["protocol_sha256"] != rt.digest(spec) or state["cores"] != cores
                    or state["code"] != rt.command("git","rev-parse","HEAD")):
                raise ValueError("Continue the original source, protocol and CPU placement")
            if state["status"] == "succeeded":
                return
        else:
            state = dict(created=rt.now(), protocol_sha256=rt.digest(spec), cores=cores,
                         code=rt.command("git","rev-parse","HEAD"), attempts=[])
            state["cpu_model"] = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                       if line.startswith("model name")), "unknown")
            rt.write_json(root/"protocol.json",spec)
        if len(state["attempts"]) >= 3:
            raise RuntimeError("Study supervisory launch budget exhausted")
        state["attempts"].append(dict(started=rt.now()))
        try:
            results = {}
            for environment in spec["environments"]:
                state.update(status="running", environment=environment, updated=rt.now())
                rt.write_json(path,state)
                directory = root / environment
                with ThreadPoolExecutor(max_workers=len(cores)) as executor:
                    jobs = [executor.submit(run_lane, environment, spec["seeds"][i::len(cores)], c, directory, spec)
                            for i,c in enumerate(cores)]
                    for job in jobs:
                        job.result()
                results[environment] = summarize(directory,spec,cores)
                rt.write_json(directory / "evidence.json", results[environment])
                print("Completed", environment, flush=True)
            rt.write_json(root/"evidence.json",dict(environments=results,all_passed=all(v["passed"] for v in results.values())))
            state.update(status="succeeded")
        except BaseException as exc:
            state.update(status="failed",error=repr(exc))
            raise
        finally:
            state["attempts"][-1]["ended"] = rt.now()
            state["updated"] = rt.now()
            rt.write_json(path,state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out", type=Path, default=rt.RUNS/"three-environment-collection-only-v1")
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    args = parser.parse_args()
    spec = queue.read(args.protocol)
    cores = args.cores
    if not set(cores) <= os.sched_getaffinity(0) or not 1 <= len(set(cores)) == len(cores) <= len(spec["seeds"]):
        parser.error("Select distinct available CPU cores, up to one per seed")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run(args.out.resolve(),spec,cores)


if __name__ == "__main__":
    main()
