"""Independent CPU factorial on the same archived data when the exact GPU study is waiting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from . import queue, runtime as rt
from .replay_paths import CELLS, fit, key, summarize


PROTOCOL = rt.ROOT / "experiments/swing_cpu_paths.json"


def seed_cells(root,spec,seed,core):
    rt.use_reference()
    hardware=dict(device="cpu",physical_index=core,cpu_affinity=sorted(os.sched_getaffinity(0)))
    if hardware["cpu_affinity"] != [core]:
        raise ValueError("Expected one dedicated CPU core for this pair")
    if seed == -1:
        source=rt.ROOT/spec["control_source"]
        job=next(j for j in queue.read(source/"queue.json")["jobs"] if j["method"]=="independent" and j["status"]=="succeeded")
        control={**spec,"exact_reference":True,"source_revision":spec["control_revision"],"validation_episodes":1}
        fit(root/"native_cpu_control","independent","independent",source/job["result"],control,hardware)
        return
    source=rt.ROOT/spec["source"]
    if rt.digest(queue.read(source/"protocol.json"))!=spec["source_protocol"]:
        raise ValueError("Archived training protocol changed")
    directory=source/spec["environment"]
    original=queue.read(directory/"queue.json")
    if original["status"]!="succeeded" or original["code"]!=spec["source_revision"]:
        raise ValueError("Incomplete or different source grid")
    handoff=queue.read(source/"HANDOFF.json")
    archives={}
    for j in original["jobs"]:
        if j["seed"]==seed:
            run=directory/j["result"]
            ck=(run/"last.pt").resolve()
            if hashlib.sha256(ck.read_bytes()).hexdigest()!=handoff["files"][str(ck.relative_to(source.resolve().parent))]:
                raise ValueError("Archived training data have changed")
            archives[j["method"]]=run
    out=root/f"s{seed}"
    out.mkdir(exist_ok=True)
    rt.write_json(out/"allocation.json",dict(core=core,device="cpu"))
    first=spec["seeds"].index(seed)%len(CELLS)
    for data,learner in CELLS[first:]+CELLS[:first]:
        fit(out/key(data,learner),data,learner,archives[data],spec,hardware)
    rt.write_json(out/"complete.json",dict(seed=seed,core=core,ended=rt.now()))


def lane(root,spec,seeds,core):
    for seed in seeds:
        if seed != -1 and (root/f"s{seed}"/"complete.json").exists():
            continue
        cmd=["taskset","-c",str(core),sys.executable,"-m","hdeirl.replay_cpu_control","--out",str(root),
             "--spec",str(root/"protocol.json"),"--seed",str(seed),"--core",str(core)]
        with (root/f"s{seed}-worker.log").open("a") as stream:
            print(rt.now(),*cmd,file=stream,flush=True)
            subprocess.run(cmd,cwd=rt.ROOT,check=True,timeout=spec["seed_timeout_seconds"],stdout=stream,stderr=subprocess.STDOUT)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec",type=Path,default=PROTOCOL)
    ap.add_argument("--out",type=Path,default=rt.RUNS/"swing-cpu-paths-v1")
    ap.add_argument("--seed",type=int)
    ap.add_argument("--core",type=int)
    args=ap.parse_args()
    spec=queue.read(args.spec)
    root=args.out.resolve()
    if args.seed is not None:
        seed_cells(root,spec,args.seed,args.core)
        return
    root.mkdir(parents=True,exist_ok=True)
    with (root/".study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        path=root/"state.json"
        state=queue.read(path) if path.exists() else dict(created=rt.now(),code=rt.command("git","rev-parse","HEAD"),
                                                          protocol_sha256=rt.digest(spec),attempts=[])
        if state["code"]!=rt.command("git","rev-parse","HEAD") or state["protocol_sha256"]!=rt.digest(spec):
            raise ValueError("Resume the original CPU study")
        if state.get("status")=="succeeded":
            return
        if len(state["attempts"])>=3:
            raise RuntimeError("CPU study resume budget exhausted")
        rt.write_json(root/"protocol.json",spec)
        state["attempts"].append(dict(start=rt.now()))
        state.update(status="running",updated=rt.now())
        rt.write_json(path,state)
        try:
            cores=spec["cpu_cores"]
            lane(root,spec,[-1],cores[0])
            if not queue.read(root/"native_cpu_control"/"result.json")["same_source_verified"]:
                raise ValueError("CPU native end-to-end replay control failed")
            with ThreadPoolExecutor(max_workers=len(cores)) as pool:
                jobs=[pool.submit(lane,root,spec,spec["seeds"][i::len(cores)],core) for i,core in enumerate(cores)]
                for job in jobs:
                    job.result()
            rt.write_json(root/"evidence.json",summarize(root,spec))
            state.update(status="succeeded")
        except BaseException as exc:
            state.update(status="failed",error=repr(exc))
            raise
        finally:
            state["updated"]=rt.now()
            state["attempts"][-1]["end"]=state["updated"]
            rt.write_json(path,state)


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    if os.environ.get("PYTHONHASHSEED")!="0":
        os.execve(sys.executable,[sys.executable,"-m","hdeirl.replay_cpu_control",*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED="0"))
    main()
