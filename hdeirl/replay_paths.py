"""Cross the two stored Swing replay histories with the original two E8 learners."""

import argparse
from copy import copy
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import monotonic, perf_counter, sleep

from . import queue, runtime as rt


PROTOCOL = rt.ROOT / "experiments/swing_replay_paths.json"
CELLS = (("independent","independent"), ("independent","latent_factor"),
         ("latent_factor","latent_factor"), ("latent_factor","independent"))


def key(data, learner):
    return ("J" if data == "latent_factor" else "I") + ("J" if learner == "latent_factor" else "I")


class DeviceInUse(Exception):
    """Yield the card at a durable episode boundary."""


def foreign_compute(hardware):
    rows = rt.command("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits")
    return any(uuid == hardware["uuid"] and int(pid) != os.getpid()
               for uuid, pid in (line.split(", ") for line in rows.splitlines() if line))


def rng_state(agent):
    import numpy as np
    import torch

    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if agent.device.type == "cuda" else None,
                evaluation=agent.eval_generator.get_state())


def restore_rng(state, agent):
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    agent.eval_generator.set_state(state["evaluation"])


def fit(directory, data, learner, archive, spec, hardware):
    import torch
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.replay.buffer import Buffer
    from netcc_rl.algorithms.proposed.runner import set_seed, evaluate
    from netcc_rl.environments import make_env
    from . import screen
    from .exploration import attach_noise
    from .verify import exact

    directory.mkdir(exist_ok=True)
    original = queue.read(archive / "manifest.json")
    c = original["config"]
    cuda = hardware["device"].startswith("cuda")
    strict = spec.get("exact_reference", True)
    settings = dict(source=original["identity"], protocol=rt.digest(spec), data=data, learner=learner, device=hardware["device"],
                    seed=c["seed"], environment=c["environment"], physical_index=hardware["physical_index"])
    manifest_path = directory / "manifest.json"
    final = directory / "result.json"
    if final.exists():
        manifest = queue.read(manifest_path)
        if (manifest["config_sha256"] != rt.digest(settings) or
                manifest["hdeirl_commit"] != rt.command("git","rev-parse","HEAD")):
            raise ValueError("Previously completed cell has a different identity")
        if manifest["status"] != "succeeded":
            manifest.update(status="succeeded", ended=queue.read(final)["ended"])
            rt.write_json(manifest_path,manifest)
        return
    check = torch.load(archive / "last.pt", map_location="cpu", weights_only=False)
    episodes = check["episodes"]
    if (original["hdeirl_commit"] != spec["source_revision"] or original["netcc_commit"] != rt.REVISION or
            (strict and original["hardware"]["device"] != hardware["device"]) or
            (strict and cuda and (original["hardware"]["gpu"] != hardware["gpu"] or original["hardware"]["driver"] != hardware["driver"]))
            or c["method"] != data or check["identity"] != original["identity"] or check["step"] != c["steps"]):
        raise ValueError("Training archive or hardware class differs from its declared identity")
    opts = [f"device={hardware['device']}", f"seed={c['seed']}", f"steps={c['steps']}",
            f"warmup_steps={c['warmup']}", f"batch_size={c['batch_size']}", f"eval_episodes={c['eval_episodes']}",
            f"eval_seed={c['eval_seed']}", "compile=false","learner_cuda_graphs=false","torch_threads=1"]
    cfg = load_config(rt.reference_config(c["environment"],c["arm"]),opts)
    set_seed(c["seed"],1)
    torch.use_deterministic_algorithms(True)
    module = "hdeirl.replay_paths" if cuda else "hdeirl.replay_cpu_control"
    provenance = rt.provenance(settings,hardware,[sys.executable,"-m",module,*sys.argv[1:]])
    if manifest_path.exists():
        old = queue.read(manifest_path)
        if old["config_sha256"] != provenance["config_sha256"] or old["hdeirl_commit"] != provenance["hdeirl_commit"]:
            raise ValueError("Restore the original replay worker")
        provenance = old
    provenance.setdefault("starts",[]).append(rt.now())
    provenance.update(status="running")
    rt.write_json(manifest_path,provenance)
    try:
        with contextlib.closing(make_env(cfg)):
            agent = NetCCAgent(cfg)
            if learner == "latent_factor":
                attach_noise(agent,learner)
            buffer = Buffer(cfg)
            path = directory / "last.pt"
            step, updates, elapsed, trace = 0, 0, 0., []
            if path.exists():
                saved = torch.load(path,map_location="cpu",weights_only=False)
                if saved["identity"] != provenance["config_sha256"]:
                    raise ValueError("Replay checkpoint identity mismatch")
                step, updates, elapsed, trace = (saved[k] for k in ("step","updates","elapsed","trace"))
                screen.restore_training(agent,saved["training"])
                for episode in episodes[:step // screen.EPISODE]:
                    buffer.add(episode)
                restore_rng(saved["rng"],agent)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()

            def wall():
                if cuda:
                    torch.cuda.synchronize()
                return elapsed + perf_counter() - start

            def evaluate_diagonal(config):
                with screen.diagonal_evaluator(agent.model,learner == "latent_factor"):
                    return [row["return"] for row in evaluate(agent,config)["episodes"]]

            grid = set(c["evaluation_steps"])
            if not trace:
                returns = evaluate_diagonal(cfg)
                trace.append(dict(step=0, returns=returns, elapsed=wall()))
            while step < c["steps"]:
                step += 1
                if step > c["warmup"]:
                    # The native behavior action consumes this draw before the learner update.
                    torch.randn((1,cfg.action_dim),device=agent.device)
                if step % screen.EPISODE == 0:
                    buffer.add(episodes[step // screen.EPISODE - 1])
                if step >= c["warmup"] and buffer.num_eps:
                    metrics = agent.update(buffer)
                    if not torch.stack([v.reshape(()) for v in metrics.values()]).isfinite().all():
                        raise FloatingPointError("Nonfinite learner metric")
                    updates += 1
                if step in grid:
                    values = evaluate_diagonal(cfg)
                    trace.append(dict(step=step,returns=values,elapsed=wall()))
                release = cuda and step >= c["warmup"] and step % screen.EPISODE == 0 and foreign_compute(hardware)
                if step in spec["checkpoint_steps"] or release:
                    payload = dict(identity=provenance["config_sha256"],step=step,updates=updates,trace=trace,
                                   elapsed=wall(),training=screen.training_state(agent),rng=rng_state(agent))
                    tmp = path.with_suffix(".tmp")
                    torch.save(payload,tmp)
                    os.replace(tmp,path)
                    rt.write_json(directory/"progress.json",dict(step=step,updates=updates,elapsed=wall()))
                if release:
                    raise DeviceInUse(f"Pausing at step {step} for another GPU user")
            duration = wall()
            if updates != check["updates"] or step != check["step"]:
                raise ValueError("Replay missed scheduled updates or transitions")
            if strict and data == learner:
                restored = torch.load(path,map_location="cpu",weights_only=False)
                exact(check["training"],restored["training"],"source learner")
                for k in ("torch","cuda","evaluation"):
                    exact(check["rng"][k],restored["rng"][k],k)
                online = queue.read(archive/"summary.json")["evaluations"]
                exact([(r["step"],[ep["return"] for ep in r["episodes"]]) for r in online],
                      [(r["step"],r["returns"]) for r in trace],"online evaluation trajectory")
            heldout = copy(cfg)
            heldout.eval_seed, heldout.eval_episodes = spec["validation_seed"],spec["validation_episodes"]
            returns = evaluate_diagonal(heldout)
            result = dict(ended=rt.now(),data=data,learner=learner,seed=c["seed"],trace=trace,
                          validation=dict(seeds=list(range(heldout.eval_seed,heldout.eval_seed+len(returns))),returns=returns),
                          same_source_verified=strict and data==learner,steps=step,updates=updates,wall_seconds=duration,
                          updates_s=updates/duration,peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20 if cuda else 0,
                          peak_host_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            rt.write_json(final,result)
            provenance.update(status="succeeded",ended=result["ended"])
    except DeviceInUse as exc:
        provenance.update(status="paused", pause_reason=str(exc))
        raise
    except BaseException as exc:
        provenance.update(status="failed",ended=rt.now(),error=repr(exc))
        raise
    finally:
        rt.write_json(manifest_path,provenance)


def worker(directory,spec,seed,hardware):
    rt.use_reference()
    root = rt.ROOT / spec["source"]
    if rt.digest(queue.read(root/"protocol.json")) != spec["source_protocol"]:
        raise ValueError("Source training specification changed")
    parent = root / spec["environment"]
    source = queue.read(parent/"queue.json")
    handoff = queue.read(root/"HANDOFF.json")
    if source["status"] != "succeeded" or source["code"] != spec["source_revision"]:
        raise ValueError("A complete, pinned original queue is required")
    archives = {}
    for j in source["jobs"]:
        if j["seed"] == seed:
            archive = parent / j["result"]
            path = (archive/"last.pt").resolve()
            relative = str(path.relative_to(root.resolve().parent))
            if hashlib.sha256(path.read_bytes()).hexdigest() != handoff["files"][relative]:
                raise ValueError("Source weights and replay differ from the sealed archive")
            archives[j["method"]] = archive
    directory.mkdir(exist_ok=True)
    allocation = directory/"allocation.json"
    gpu = hardware["physical_index"]
    if allocation.exists() and queue.read(allocation)["gpu"] != gpu:
        raise ValueError("All cells of one seed must use the same physical device")
    rt.write_json(allocation,dict(gpu=gpu))
    first = spec["seeds"].index(seed) % len(CELLS)
    for data, learner in CELLS[first:] + CELLS[:first]:
        fit(directory/key(data,learner),data,learner,archives[data],spec,hardware)
    rt.write_json(directory/"complete.json",dict(seed=seed,ended=rt.now(),gpu=gpu))


def contrasts(cells):
    ii, ji, ij, jj = (cells[k] for k in ("II","JI","IJ","JJ"))
    return dict(total=jj-ii, data_native=ji-ii, data_joint=jj-ij,
                learner_native=ij-ii, learner_joint=jj-ji, interaction=jj-ji-ij+ii,
                data_average=((ji-ii)+(jj-ij))/2, learner_average=((ij-ii)+(jj-ji))/2)


def summarize(root,spec):
    import numpy as np
    from .score import crossed, paired

    fresh, fixed, timed = {}, {}, {}
    rows = []
    for seed in spec["seeds"]:
        directory=root/f"s{seed}"
        cells={key(*c):queue.read(directory/key(*c)/"result.json") for c in CELLS}
        if spec.get("exact_reference",True) and not all(cells[k]["same_source_verified"] for k in ("II","JJ")):
            raise ValueError("Both historical learners must reproduce exactly")
        valid=list(range(spec["validation_seed"],spec["validation_seed"]+spec["validation_episodes"]))
        if any(v["validation"]["seeds"]!=valid for v in cells.values()):
            raise ValueError("Evaluation reset mismatch")
        for k,v in contrasts({k:np.array(d["validation"]["returns"]) for k,d in cells.items()}).items():
            fresh.setdefault(k,[]).append(v.tolist())
        deadline=min(d["trace"][-1]["elapsed"] for d in cells.values())
        cutoff={k:max((t for t in d["trace"] if t["elapsed"]<=deadline),key=lambda t:t["step"]) for k,d in cells.items()}
        for store, traces in ((fixed,{k:d["trace"][-1] for k,d in cells.items()}),(timed,cutoff)):
            for k,v in contrasts({k:float(np.mean(t["returns"])) for k,t in traces.items()}).items():
                store.setdefault(k,[]).append(v)
        allocation=queue.read(directory/"allocation.json")
        rows.append(dict(seed=seed,allocation=allocation,gpu=allocation.get("gpu"),
                         cutoff_steps={k:t["step"] for k,t in cutoff.items()},deadline=deadline,
                         wall_seconds={k:d["wall_seconds"] for k,d in cells.items()},
                         validation_means={k:float(np.mean(v["validation"]["returns"])) for k,v in cells.items()}))
    return dict(rows=rows,fresh={k:crossed(v,spec) for k,v in fresh.items()},
                equal_steps={k:paired(v) for k,v in fixed.items()},equal_time={k:paired(v) for k,v in timed.items()})


def available(devices):
    rows=rt.command("nvidia-smi","--query-gpu=index,uuid,utilization.gpu","--format=csv,noheader,nounits")
    users=set(rt.command("nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader").splitlines())
    free=set()
    for row in rows.splitlines():
        index,uuid,use=row.split(", ")
        if int(index) in devices and uuid not in users and int(use)<=5:
            free.add(int(index))
    return free


def schedule(root,spec,gpus):
    root.mkdir(parents=True,exist_ok=True)
    with (root/".study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=root/"state.json"
        state=queue.read(path) if path.is_file() else dict(created=rt.now(),protocol_sha256=rt.digest(spec),
                                                           code=rt.command("git","rev-parse","HEAD"),attempts=[])
        if (state["protocol_sha256"]!=rt.digest(spec) or state["code"]!=rt.command("git","rev-parse","HEAD")):
            raise ValueError("Use the registered replay protocol and source")
        if state.get("status")=="succeeded":
            return
        if len(state["attempts"])>=3:
            raise RuntimeError("Supervisory retry budget exhausted")
        rt.write_json(root/"protocol.json",spec)
        if "error" in state and state["attempts"]:
            state["attempts"][-1].setdefault("error",state.pop("error"))
        state["attempts"].append(dict(started=rt.now()))
        state.update(status="running",gpus=gpus)
        rt.write_json(path,state)
        active={}
        deadline=monotonic()+spec["max_wait_seconds"]
        try:
            while True:
                for seed,(proc,gpu,log,started) in list(active.items()):
                    if monotonic()-started>spec["seed_timeout_seconds"] and proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=15)
                        raise TimeoutError(f"Seed {seed} reached its finite worker limit")
                    code=proc.poll()
                    if code is not None:
                        log.close()
                        del active[seed]
                        if code not in (0,75):
                            raise RuntimeError(f"Seed {seed} failed with exit {code}. Its log is in {root}.")
                pending=[s for s in spec["seeds"] if not (root/f"s{s}"/"complete.json").is_file() and s not in active]
                if not pending and not active:
                    break
                if monotonic()>=deadline:
                    raise TimeoutError("Timed out waiting for authorized idle GPUs")
                slots=available(gpus)-{a[1] for a in active.values()}
                for seed in pending:
                    if not slots:
                        break
                    allocation=root/f"s{seed}"/"allocation.json"
                    gpu=queue.read(allocation)["gpu"] if allocation.is_file() else min(slots)
                    if gpu not in slots:
                        continue
                    slots.remove(gpu)
                    log=(root/f"s{seed}-worker.log").open("a")
                    cmd=[sys.executable,"-m","hdeirl.replay_paths","--out",str(root),"--protocol",str(root/"protocol.json"),
                         "--seed",str(seed),"--gpu",str(gpu)]
                    print(rt.now(),*cmd,file=log,flush=True)
                    proc=subprocess.Popen(cmd,cwd=rt.ROOT,stdout=log,stderr=subprocess.STDOUT)
                    active[seed]=(proc,gpu,log,monotonic())
                state.update(active={str(s):v[1] for s,v in active.items()},updated=rt.now())
                rt.write_json(path,state)
                sleep(8)
            rt.write_json(root/"evidence.json",summarize(root,spec))
            state.update(status="succeeded",active={})
        except BaseException as exc:
            state.update(status="failed",error=repr(exc))
            state["attempts"][-1]["error"]=repr(exc)
            raise
        finally:
            # Finish already-started bounded children, preserving checkpoints on errors.
            for proc,_,log,started in active.values():
                try:
                    proc.wait(timeout=max(1,spec["seed_timeout_seconds"]-(monotonic()-started)))
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=15)
                log.close()
            state["attempts"][-1]["ended"]=rt.now()
            state["updated"]=rt.now()
            rt.write_json(path,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=PROTOCOL)
    parser.add_argument("--out",type=Path,default=rt.RUNS/"swing-replay-paths-v1")
    parser.add_argument("--gpus",nargs="+",type=int,choices=range(4),default=[0,1,2,3])
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    spec=queue.read(args.protocol)
    if args.seed is None:
        schedule(args.out.resolve(),spec,args.gpus)
        return
    if args.gpu is None or args.seed not in spec["seeds"]:
        parser.error("A registered seed and one authorized physical GPU are required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    with contextlib.ExitStack() as stack:
        try:
            hw=stack.enter_context(rt.device_slot(args.gpu))
        except BlockingIOError:
            sys.exit(75)
        except RuntimeError as exc:
            if str(exc)==f"GPU {args.gpu} is busy":
                sys.exit(75)
            raise
        try:
            worker(args.out.resolve()/f"s{args.seed}",spec,args.seed,hw)
        except DeviceInUse:
            sys.exit(75)


if __name__=="__main__":
    if os.environ.get("PYTHONHASHSEED")!="0":
        os.execve(sys.executable,[sys.executable,"-m","hdeirl.replay_paths",*sys.argv[1:]],dict(os.environ,PYTHONHASHSEED="0"))
    main()
