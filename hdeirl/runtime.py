"""Pin the reference implementation, isolate devices and record reproducible runs."""

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / ".cache" / "NetCC-RL"
REVISION = "97e1392baf658f6493ceb062458a64399b417708"
CONFIG = UPSTREAM / "configs/ablation/kuramoto/E8.yaml"
ENVIRONMENTS = ("kuramoto", "sis", "swing")
RUNS = ROOT / "runs"


def reference_config(environment="kuramoto", arm="E8"):
    if environment not in ENVIRONMENTS or arm not in ("E8", "E0"):
        raise ValueError("Unknown reference environment or ablation arm")
    return CONFIG.parents[1] / environment / f"{arm}.yaml"


def command(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def use_reference():
    if not UPSTREAM.is_dir() or command("git", "rev-parse", "HEAD", cwd=UPSTREAM) != REVISION:
        raise ValueError(f"Fetch NetCC-RL {REVISION} into {UPSTREAM}")
    if command("git", "status", "--porcelain", cwd=UPSTREAM):
        raise ValueError("Reference checkout has local changes")
    sys.path.insert(0, str(UPSTREAM))


@contextlib.contextmanager
def device_slot(index):
    """Acquire a local worker lock and expose a single idle physical GPU by UUID."""
    if index is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        yield {"device": "cpu"}
        return
    if index not in range(4):
        raise ValueError("Choose a physical GPU between 0 and 3")
    lock_dir = RUNS / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"gpu-{index}").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        details = command("nvidia-smi", "-i", str(index),
                          "--query-gpu=uuid,name,driver_version,utilization.gpu,memory.total",
                          "--format=csv,noheader,nounits")
        gpu_id, name, driver, utilization, memory = details.split(", ")
        users = command("nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader")
        if gpu_id in users.splitlines() or int(utilization) > 5:
            raise RuntimeError(f"GPU {index} is busy")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        yield {"device": "cuda:0", "physical_index": index, "gpu": name,
               "uuid": gpu_id, "driver": driver, "memory_MiB": int(memory)}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def new_run(label):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS / f"{stamp}-{label}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def provenance(settings, hardware, argv):
    import torch

    return dict(started=now(), hdeirl_commit=command("git", "rev-parse", "HEAD"),
                tracked_changes=bool(command("git", "status", "--porcelain", "--untracked-files=no")),
                netcc_commit=REVISION, config=settings, config_sha256=digest(settings),
                hardware=hardware, python=sys.version.split()[0], platform=platform.platform(),
                torch=torch.__version__, cuda=torch.version.cuda, command=argv)
