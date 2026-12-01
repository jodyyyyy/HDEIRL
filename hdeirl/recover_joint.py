"""Resume existing frozen training ledgers after a GPU refusal or a checkpointed timeout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from . import queue, runtime as rt


def locked(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def accessible(devices):
    for gpu in devices:
        try:
            with rt.device_slot(gpu):
                pass
        except (RuntimeError, BlockingIOError):
            return False
    return True


def check_failure(directory, job):
    """Only these two operational faults have a well-defined original-queue retry."""
    attempt = job["attempts"][-1]
    if len(job["attempts"]) >= 2:
        raise RuntimeError(f"{directory.name}/{job['id']} exhausted its original launch budget")
    if attempt.get("exit_code") == 124:
        previous = directory / attempt["dir"]
        progress = queue.read(previous / "progress.json")
        if not (previous / "last.pt").exists():
            raise RuntimeError(f"No resumable checkpoint in {previous}")
        path = directory / f"{job['id']}-resume{len(job['attempts'])}.json"
        if not path.is_file():
            rt.write_json(path, dict(job=job["id"], failed_attempt=len(job["attempts"]),
                                     saved_step=progress["step"], saved_elapsed=progress["elapsed"],
                                     attempt_worker_seconds=attempt["wall_seconds"]))
        return
    log = (directory / attempt["log"]).read_text()
    command = attempt["command"]
    original_gpu = command[command.index("--gpu") + 1]
    if attempt.get("exit_code") == 1 and f"GPU {original_gpu} is busy" in log:
        return
    raise RuntimeError(f"Inspect {directory / attempt['log']}")


def until(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("Bounded job-recovery wait expired")
    sleep(8)


def recover_directory(directory, worker_root, deadline):
    log_path = directory / "recovery.log"
    while monotonic() < deadline:
        if locked(directory / ".queue.lock"):
            until(deadline)
            continue
        state = queue.read(directory / "queue.json")
        if state["status"] == "succeeded":
            return
        if rt.command("git", "rev-parse", "HEAD", cwd=worker_root) != state["code"]:
            raise ValueError(f"Worker source differs from {directory.name}'s queue")
        for job in state["jobs"]:
            if job["status"] == "failed":
                check_failure(directory, job)
        devices = state["devices"]
        pending_devices = sorted({j["gpu"] for j in state["jobs"] if j["status"] != "succeeded"})
        if not accessible(pending_devices):
            until(deadline)
            continue
        args = [sys.executable, "-m", "hdeirl.queue", "--resume", "--protocol", str(directory / "protocol.json"),
                "--out", str(directory), "--gpus", *map(str, devices)]
        with log_path.open("a") as log:
            print(rt.now(), *args, file=log, flush=True)
            code = subprocess.run(args, cwd=worker_root, stdout=log, stderr=subprocess.STDOUT).returncode
            print(rt.now(), "return code", code, file=log, flush=True)
        # A refusal never spends a new attempt while the device remains occupied.
        until(deadline)
    raise TimeoutError(f"Wait for {directory.name} exceeded its budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-root", required=True, type=Path, help="Checkout of the training worker revision")
    parser.add_argument("--training", type=Path, default=rt.RUNS / "three-environment-joint-noise-v1")
    parser.add_argument("--holdout", type=Path, default=rt.RUNS / "three-environment-factor-gate-v1")
    parser.add_argument("--wait-seconds", type=int, default=7200)
    args = parser.parse_args()
    training, holdout = args.training.resolve(), args.holdout.resolve()
    deadline = monotonic() + args.wait_seconds
    with (training / ".recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = queue.read(training / "protocol.json")
        directories = [training / name for name in spec["environments"]]
        while queue.read(training / "state.json")["status"] != "succeeded":
            registered = [d for d in directories if (d / "queue.json").is_file()]
            if not registered:
                raise ValueError("Start the paired training queue before requesting recovery")
            with ThreadPoolExecutor(max_workers=len(registered)) as pool:
                futures = [pool.submit(recover_directory, d, args.worker_root, deadline) for d in registered]
                for future in futures:
                    future.result()
            while locked(training / ".cross.lock"):
                until(deadline)
            if queue.read(training / "state.json")["status"] == "succeeded":
                break
            devices = queue.read(training / "state.json")["gpus"]
            command = [sys.executable, "-m", "hdeirl.joint_screen", "--protocol", str(training / "protocol.json"),
                       "--out", str(training), "--gpus", *map(str, devices)]
            code = subprocess.run(command, cwd=args.worker_root).returncode
            if code:
                states = [queue.read(d / "queue.json") for d in directories if (d / "queue.json").is_file()]
                if not any(j["status"] == "failed" for st in states for j in st["jobs"]):
                    raise RuntimeError("Training aggregation stopped. Inspect the source supervisor log.")
                until(deadline)
        holdout.mkdir(exist_ok=True)
        while locked(holdout / ".loop.lock"):
            until(deadline)
        state = holdout / "state.json"
        if not state.exists() or queue.read(state)["status"] != "succeeded":
            subprocess.run([sys.executable, "-m", "hdeirl.factor_gate", "--out", str(holdout)],
                           cwd=rt.ROOT, check=True)
        subprocess.run([sys.executable, "-m", "hdeirl.joint_report", "--training", str(training),
                        "--holdout", str(holdout)], cwd=rt.ROOT, check=True)
        print("Completed training and validation ledgers and generated the local report.", flush=True)


if __name__ == "__main__":
    main()
