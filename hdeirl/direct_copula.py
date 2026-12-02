"""Run paired simulator interventions with frozen reward copulas and no importance weighting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import os
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from . import queue, runtime as rt
from .joint_report import digest_file
from .score import crossed


PROTOCOL = rt.ROOT/"experiments/direct_copula.json"
ARMS = ("independent","fitted","shuffled")


def roots(direction):
    r = np.asarray(direction["covariance"])
    s = np.asarray(direction["signs"])
    values, vectors = np.linalg.eigh(r)
    if (values <= 0).any() or not np.allclose(r.diagonal(),1) or not np.all(np.abs(s)==1):
        raise ValueError("Invalid frozen correlation or null signs")
    fitted = (vectors * np.sqrt(values)) @ vectors.T
    return (np.eye(len(s)), fitted, s[:,None] * fitted * s[None,:])


def block(env, square_roots, spec, i):
    dim = square_roots[0].shape[0]
    rng = np.random.default_rng(spec["action_seed"] + i)
    horizon = spec["return_horizon"]
    offset = int(rng.integers(spec["episode_steps"] - horizon + 1))
    prefix = rng.uniform(-1, 1, (offset,dim)).astype(np.float32)
    innovation = rng.standard_normal(dim)
    future = rng.uniform(-1, 1, (horizon-1,dim)).astype(np.float32)
    reset = spec["reset_seed"] + i
    discounts = spec["discount"] ** np.arange(horizon)
    state = None
    returns = {}
    for name, root in zip(ARMS,square_roots):
        # The negative vector is the antithetic counterpart in the normalized action box.
        action = (2 * ndtr(root @ innovation) - 1).astype(np.float32)
        pair = []
        for sign in (1,-1):
            observed = env.reset(seed=reset)
            for value in prefix:
                observed, _, done, _ = env.step(value)
                if done:
                    raise ValueError("Prefix passed the horizon")
            if state is None:
                state = np.asarray(observed).copy()
            elif not np.array_equal(state, np.asarray(observed)):
                raise ValueError("Arms reached different pre-intervention states")
            rewards = []
            for j,value in enumerate((sign*action, *future)):
                _, reward, done, _ = env.step(value)
                if done != (offset+j+1 == spec["episode_steps"]):
                    raise ValueError("Unexpected environment boundary")
                rewards.append(float(reward))
            pair.append(float(discounts @ rewards))
        returns[name] = pair
    if not np.isfinite(list(returns.values())).all():
        raise ValueError("Nonfinite direct rewards")
    return dict(reset=reset,offset=offset,transitions=len(ARMS)*2*(offset+horizon),returns=returns)


def run_seed(out,spec,seed):
    import torch
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.environments import make_env

    torch.set_num_threads(1)
    sources=queue.read(rt.ROOT/spec["source"]/"evidence.json")["environments"]
    for name in spec["environments"]:
        directory = out/name/f"s{seed}"
        directory.mkdir(parents=True,exist_ok=True)
        direction = next(d for d in sources[name]["directions"] if d["seed"]==seed)
        matrices = roots(direction)
        cfg = load_config(rt.reference_config(name,spec["arm"]),["device=cpu","seed=0","compile=false","torch_threads=1"])
        with contextlib.closing(make_env(cfg)) as env:
            if len(matrices[0])!=cfg.action_dim or cfg.episode_length!=spec["episode_steps"]:
                raise ValueError("Frozen action layout or episode length changed")
            for i in range(spec["blocks"]):
                path = directory/f"b{i}.json"
                if not path.exists():
                    rt.write_json(path,block(env,matrices,spec,i))


def summarize(out,spec):
    results={}
    for name in spec["environments"]:
        pairs={k:[] for k in ("versus_independent","versus_shuffled")}
        total=0
        for seed in spec["fit_seeds"]:
            rows=[queue.read(out/name/f"s{seed}"/f"b{i}.json") for i in range(spec["blocks"])]
            if [r["reset"] for r in rows]!=list(range(spec["reset_seed"],spec["reset_seed"]+spec["blocks"])):
                raise ValueError("Evaluation blocks are incomplete")
            total+=sum(r["transitions"] for r in rows)
            for k,control in (("versus_independent","independent"),("versus_shuffled","shuffled")):
                pairs[k].append([float(np.mean(r["returns"]["fitted"])-np.mean(r["returns"][control])) for r in rows])
        effects={k:crossed(v,spec) for k,v in pairs.items()}
        results[name]=dict(effects=effects,simulator_transitions=total,
                           both_positive=all(v["crossed_ci95"][0]>0 for v in effects.values()))
    return dict(environments=results,all_positive=all(v["both_positive"] for v in results.values()))


def launch(out,spec,seeds,core):
    for seed in seeds:
        args=["taskset","-c",str(core),sys.executable,"-m","hdeirl.direct_copula","--out",str(out),
              "--protocol",str(out/"protocol.json"),"--seed",str(seed)]
        with (out/f"s{seed}.log").open("a") as log:
            print(rt.now(),*args,file=log,flush=True)
            subprocess.run(args,cwd=rt.ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=spec["lane_wall_limit"])


def runtime_info():
    import scipy
    import torch

    cpu = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")),platform.processor())
    return dict(recorded=rt.now(),device="cpu",cpu_model=cpu,platform=platform.platform(),
                python=sys.version.split()[0],executable=sys.executable,numpy=np.__version__,
                scipy=scipy.__version__,torch=torch.__version__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=PROTOCOL)
    p.add_argument("--out",type=Path,default=rt.RUNS/"warmup-reward-direct-v1")
    p.add_argument("--cores",type=int,nargs="+")
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    rt.use_reference()
    spec=queue.read(args.protocol)
    out=args.out.resolve()
    if args.seed is not None:
        if args.seed not in spec["fit_seeds"]:
            p.error("Unregistered fit seed")
        run_seed(out,spec,args.seed)
        return
    cores=args.cores or []
    if not 1<=len(cores)==len(set(cores))<=len(spec["fit_seeds"]) or not set(cores)<=os.sched_getaffinity(0):
        p.error("Select distinct available CPU cores")
    source=rt.ROOT/spec["source"]
    src=queue.read(source/"state.json")
    if src["status"]!="succeeded" or src["code"]!=spec["source_revision"]:
        raise ValueError("Frozen source directions are unavailable")
    out.mkdir(exist_ok=True,parents=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=out/"state.json"
        identity=dict(code=rt.command("git","rev-parse","HEAD"),netcc=rt.REVISION,cores=cores,
                      protocol_sha256=rt.digest(spec),source_sha256=digest_file(source/"evidence.json"))
        state=queue.read(path) if path.exists() else dict(**identity,attempts=[])
        if any(state[k]!=v for k,v in identity.items()):
            raise ValueError("Resume the original direct-evaluation configuration")
        if state.get("status")=="succeeded":
            return
        if len(state["attempts"])>=2:
            raise RuntimeError("Direct evaluation retry budget exhausted")
        rt.write_json(out/"protocol.json",spec)
        if not (out/"runtime.json").exists():
            rt.write_json(out/"runtime.json",runtime_info())
        state["attempts"].append(dict(started=rt.now(),command=[sys.executable,"-m","hdeirl.direct_copula",*sys.argv[1:]]))
        state.update(status="running")
        rt.write_json(path,state)
        start=perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=len(cores)) as pool:
                jobs=[pool.submit(launch,out,spec,spec["fit_seeds"][i::len(cores)],core) for i,core in enumerate(cores)]
                for j in jobs:
                    j.result()
            rt.write_json(out/"evidence.json",summarize(out,spec))
            state.update(status="succeeded")
        except BaseException as exc:
            state.update(status="failed")
            state["attempts"][-1]["error"]=repr(exc)
            raise
        finally:
            state["attempts"][-1].update(ended=rt.now(),seconds=perf_counter()-start)
            rt.write_json(path,state)


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    main()
