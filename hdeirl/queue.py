"""Run finite seed blocks. A failed block stops all subsequent dispatch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from . import runtime as rt
from .screen import PROTOCOL, read_protocol


def read(path):
    return json.loads(path.read_text())


def make_jobs(spec, devices):
    jobs = []
    methods = spec["methods"]
    for i, seed in enumerate(spec["seeds"]):
        for j in range(len(methods)):
            method = methods[(i + j) % len(methods)]
            slot = i if spec.get("pair_seeds_on_devices") else j
            jobs.append(dict(id=f"s{seed}-{method}", seed=seed, method=method,
                             gpu=devices[slot % len(devices)], status="pending", attempts=[]))
    return jobs


def invoke(args, log, timeout):
    start = perf_counter()
    with log.open("x") as stream:
        try:
            result = subprocess.run(args, cwd=rt.ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=timeout)
            return result.returncode, perf_counter() - start
        except subprocess.TimeoutExpired:
            return 124, perf_counter() - start


def plan_attempt(job, root, timeout):
    tries = job["attempts"]
    if len(tries) >= 2:
        raise RuntimeError(f"{job['id']} exhausted its two launch attempts")
    previous = root / tries[-1]["dir"] if tries else None
    continuation = previous is not None and (previous / "last.pt").is_file()
    path = previous if continuation else root / f"{job['id']}-a{len(tries) + 1}"
    args = [sys.executable, "-m", "hdeirl.screen", "--protocol", str(root / "protocol.json"),
            "--method", job["method"], "--seed", str(job["seed"]), "--out", str(path)]
    if job["gpu"] is not None:
        args += ["--gpu", str(job["gpu"])]
    if continuation:
        args.append("--resume")
    log = root / f"{job['id']}-launch{len(tries) + 1}.log"
    tries.append(dict(started=rt.now(), dir=path.name, log=log.name, command=args))
    job["status"] = "running"
    return args, log, timeout


def reconcile(job, root):
    if not job["attempts"]:
        return
    path = root / job["attempts"][-1]["dir"]
    # A detached child may still own a run after the supervising process stops.
    if (path / ".worker.lock").exists():
        with (path / ".worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(path / "manifest.json") if (path / "manifest.json").exists() else {}
    if manifest.get("status") == "succeeded" and (path / "summary.json").is_file():
        job.update(status="succeeded", result=path.name)
    else:
        job["status"] = "failed"


def run(root, spec, devices, resume):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = root / "queue.json"
        if resume:
            state = read(state_path)
            if (state["protocol_sha256"] != rt.digest(spec) or state["devices"] != devices
                    or state["code"] != rt.command("git", "rev-parse", "HEAD")
                    or rt.digest(read(root / "protocol.json")) != state["protocol_sha256"]):
                raise ValueError("Queue identity differs from the original launch")
            for job in state["jobs"]:
                reconcile(job, root)
        else:
            if state_path.exists() or (root / "protocol.json").exists():
                raise FileExistsError(f"Queue already exists: {root}")
            state = dict(created=rt.now(), protocol_sha256=rt.digest(spec), devices=devices,
                         code=rt.command("git", "rev-parse", "HEAD"), jobs=make_jobs(spec, devices))
            rt.write_json(root / "protocol.json", spec)
        state.update(status="running", updated=rt.now())
        rt.write_json(state_path, state)
        try:
            with ThreadPoolExecutor(max_workers=len(devices)) as pool:
                pending = [j for j in state["jobs"] if j["status"] != "succeeded"]
                while pending:
                    if rt.command("git", "rev-parse", "HEAD") != state["code"]:
                        raise RuntimeError("Source revision changed during the queue")
                    wave = []
                    used = set()
                    for job in pending:
                        if spec.get("pair_seeds_on_devices"):
                            if job["gpu"] in used:
                                continue
                        elif job["seed"] != pending[0]["seed"] or job["gpu"] in used:
                            break
                        wave.append(job)
                        used.add(job["gpu"])
                        if len(used) == len(devices):
                            break
                    launches = [plan_attempt(j, root, spec["time_limit_seconds"]) for j in wave]
                    rt.write_json(state_path, state)
                    futures = [pool.submit(invoke, *launch) for launch in launches]
                    for job, future in zip(wave, futures):
                        code, duration = future.result()
                        job["attempts"][-1].update(ended=rt.now(), exit_code=code, wall_seconds=duration)
                        reconcile(job, root)
                        if code:
                            job["status"] = "failed"
                    state["updated"] = rt.now()
                    rt.write_json(state_path, state)
                    if any(j["status"] != "succeeded" for j in wave):
                        raise RuntimeError("A job failed. Inspect its launch log before resuming the queue.")
                    pending = [j for j in pending if j["status"] != "succeeded"]
            state["status"] = "succeeded"
        except BaseException as exc:
            state.update(status="failed", error=repr(exc))
            raise
        finally:
            state["updated"] = rt.now()
            rt.write_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    devices = args.gpus or [None]
    if len(devices) != len(set(devices)):
        parser.error("GPU indices must be distinct")
    run(args.out.resolve(), read_protocol(args.protocol), devices, args.resume)


if __name__ == "__main__":
    main()
