"""Test what a trained curiosity covariance targets using matched, frozen actors and real transitions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import torch

from . import queue, runtime as rt
from .joint_report import digest_file
from .score import crossed, paired
from .wm_curiosity import CuriosityNoise, forward_error, parent_checkpoint


TRAINING_REVISION = "d877494c69fd027ad1f0b4a26ed7098899d985a9"
DEFAULT = rt.RUNS/"three-environment-wm-curiosity-v1"


@torch.no_grad()
def collect(env,agent,reset,head=None,sign=None):
    generator = torch.Generator().manual_seed(reset)
    obs = env.reset(seed=reset)
    states = [obs.clone()]
    actions = []
    total = 0.
    for t in range(env.max_episode_steps):
        eps = torch.randn(agent.cfg.action_dim,generator=generator)
        if head is None:
            action = agent.act(obs,noise=eps)
        else:
            action,_ = head.draw(agent,obs,eps[None],sign)
        obs,reward,done,_ = env.step(action)
        if done != (t+1==env.max_episode_steps):
            raise ValueError("Unexpected evaluation horizon")
        actions.append(action)
        states.append(obs.clone())
        total += float(reward)
    states=torch.stack(states)
    return (states[:-1],torch.stack(actions),states[1:]),total


@torch.no_grad()
def errors(agent,trajectory,floor):
    residual, persistence = forward_error(agent,*trajectory)
    values = torch.stack((residual.mean(),persistence.mean(),(residual+floor).log().mean()))
    if not values.isfinite().all():
        raise FloatingPointError("Invalid held-out world-model scores")
    return dict(mse=float(values[0]),persistence=float(values[1]),log_error=float(values[2]))


def normalized_error(score):
    return (score["mse"]+1e-12)/(score["persistence"]+1e-12)


@torch.no_grad()
def frozen_inputs(parent,trajectory):
    obs,action,next_obs=trajectory
    return torch.cat((parent.model.encode(obs,None),action),-1),parent.model.encode(next_obs,None)


def data_predictor(parent,trajectory,seed,settings):
    features,target=frozen_inputs(parent,trajectory)
    model=deepcopy(parent.model._dynamics).train()
    optimizer=torch.optim.Adam(model.parameters(),lr=settings["lr"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings["seed"]+seed)
        generator=torch.Generator().manual_seed(settings["seed"]+seed)
        for _ in range(settings["updates"]):
            idx=torch.randint(len(features),(settings["batch_size"],),generator=generator)
            loss=(model(features[idx])-target[idx]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def cell(training,name,seed):
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config

    block = training/name/f"s{seed}"
    ledger = queue.read(block/"queue.json")
    if ledger["status"]!="succeeded" or ledger["code"]!=TRAINING_REVISION:
        raise ValueError("Training source has not completed under the frozen revision")
    archives = {j["method"]:block/j["result"] for j in ledger["jobs"]}
    spec = queue.read(block/"protocol.json")
    parent, identity = parent_checkpoint(spec,seed,"cpu")
    cfg=load_config(rt.reference_config(name,spec["arm"]),["device=cpu",f"seed={seed}","compile=false",
                    "learner_cuda_graphs=false","torch_threads=1"])
    return archives,spec,parent,identity,cfg,NetCCAgent


def evaluate(training,name,seed):
    from netcc_rl.environments import make_env

    destination = training/"probe"/name/f"s{seed}"
    destination.mkdir(parents=True,exist_ok=True)
    archives,spec,parent,parent_identity,cfg,agent_class = cell(training,name,seed)
    with contextlib.closing(make_env(cfg)) as env:
        agents, acquired, sources, predictors = {}, {}, {}, {}
        extra=queue.read(rt.ROOT/"experiments/wm_curiosity_probe.json")
        if extra["training_revision"] != TRAINING_REVISION:
            raise ValueError("Secondary probe revision mismatch")
        original = agent_class(cfg)
        original.model.load_state_dict(parent["training"]["model"])
        original.model.eval()
        del parent
        c=spec["curiosity"]
        head=CuriosityNoise(cfg.latent_dim,cfg.action_dim,c,seed,"cpu")
        for method,folder in archives.items():
            manifest=queue.read(folder/"manifest.json")
            ck=folder/"last.pt"
            if (manifest["parent"]!=parent_identity or manifest["hdeirl_commit"]!=TRAINING_REVISION or
                    manifest["config_sha256"]!=rt.digest({**spec,"method":method,"seed":seed})):
                raise ValueError("Wrong trained branch or parent")
            saved=torch.load(ck,map_location="cpu",weights_only=False)
            if saved["identity"]!=manifest["identity"] or saved["step"]!=spec["steps"]:
                raise ValueError("Incomplete child checkpoint")
            agent=agent_class(cfg)
            agent.model.load_state_dict(saved["training"]["model"])
            agent.model.eval()
            agents[method]=agent
            tail=saved["episodes"][spec["continuation"]["step"]//cfg.episode_length:]
            data = [torch.cat([ep[k][sl] for ep in tail]) for k,sl in
                    (("obs",slice(0,-1)),("action",slice(1,None)),("obs",slice(1,None)))]
            if len(data[0]) != spec["steps"]-spec["continuation"]["step"]:
                raise ValueError("Incomplete real data acquisition")
            acquired[method]=errors(original,data,c["log_floor"])
            predictors[method]=data_predictor(original,data,seed,extra["residual_data_fit"])
            if method=="wm_curiosity":
                head.load_state_dict(saved["collector"])
                if int(head.updates)!=len(data[0])//c["block"]:
                    raise ValueError("Curiosity update accounting differs")
            sources[method]=dict(checkpoint=str(ck.resolve().relative_to(rt.RUNS.resolve())),sha256=digest_file(ck))
            del saved
        p=spec["probe"]
        generator=torch.Generator().manual_seed(p["sign_seed"]+seed)
        signs=(2*torch.randint(0,2,(cfg.action_dim,),generator=generator)-1).float()
        ident=rt.digest(dict(protocol=rt.digest(spec),secondary=rt.digest(extra),branches=sources,code=rt.command("git","rev-parse","HEAD")))
        blocks=[]
        for i in range(p["resets"]):
            cache=destination/f"block-{i}.json"
            if cache.exists():
                part=queue.read(cache)
                if part["identity"]!=ident:
                    raise ValueError("Different saved probe inputs")
            else:
                common=agents["wm_curiosity"]
                targeting={}
                for mode,noise,flip in (("independent",None,None),("trained",head,None),("shuffled",head,signs)):
                    data,total=collect(env,common,p["gate_seed"]+i,noise,flip)
                    targeting[mode]=dict(**errors(common,data,c["log_floor"]),task_return=total)
                test,_=collect(env,original,p["reference_seed"]+i)
                accuracy={m:errors(a,test,c["log_floor"]) for m,a in agents.items()}
                features,target=frozen_inputs(original,test)
                with torch.no_grad():
                    data_mse={m:float((f(features)-target).square().mean()) for m,f in predictors.items()}
                part=dict(identity=ident,gate_seed=p["gate_seed"]+i,reference_seed=p["reference_seed"]+i,
                          targeting=targeting,accuracy=accuracy,data_mse=data_mse)
                rt.write_json(cache,part)
            blocks.append(part)
        result=dict(finished=rt.now(),name=name,seed=seed,identity=ident,blocks=blocks,acquired=acquired,
                    sources=sources,parent=parent_identity,head_updates=int(head.updates),
                    learned_weight_norm=float(head.weight.detach().norm()),
                    simulator_transitions=cfg.episode_length*4*p["resets"])
        rt.write_json(destination/"result.json",result)


def summarize(training,spec):
    result={}
    for name in spec["environments"]:
        cells=[queue.read(training/"probe"/name/f"s{s}"/"result.json") for s in spec["seeds"]]
        outcomes={k:[] for k in ("target_native","target_shuffled","wm_gain","data_gain","deployment_delta")}
        collected=[]
        for c in cells:
            parts=c["blocks"]
            acquired=c["acquired"]
            collected.append(acquired["wm_curiosity"]["log_error"]-acquired["independent"]["log_error"])
            outcomes["target_native"].append([p["targeting"]["trained"]["log_error"]-p["targeting"]["independent"]["log_error"] for p in parts])
            outcomes["target_shuffled"].append([p["targeting"]["trained"]["log_error"]-p["targeting"]["shuffled"]["log_error"] for p in parts])
            outcomes["deployment_delta"].append([p["targeting"]["trained"]["task_return"]-p["targeting"]["independent"]["task_return"] for p in parts])
            outcomes["data_gain"].append([float(np.log((p["data_mse"]["independent"]+1e-12)/(p["data_mse"]["wm_curiosity"]+1e-12))) for p in parts])
            outcomes["wm_gain"].append([float(np.log(normalized_error(p["accuracy"]["independent"])/normalized_error(p["accuracy"]["wm_curiosity"]))) for p in parts])
        stats={k:crossed(v,spec) for k,v in outcomes.items()}
        result[name]=dict(effects=stats,acquired_log_error=paired(collected),
                          targeting_pass=all(stats[k]["crossed_ci95"][0]>0 for k in ("target_native","target_shuffled")),
                          transitions=sum(c["simulator_transitions"] for c in cells))
    return dict(environments=result)


def lane(training,spec,seeds,core,until):
    for name in spec["environments"]:
        for seed in seeds:
            out=training/"probe"/name/f"s{seed}"
            log=training/name/f"s{seed}"/"queue.json"
            if (out/"result.json").exists():
                continue
            while not log.is_file() or queue.read(log)["status"]!="succeeded":
                if queue.read(training/"state.json")["status"]=="failed" or monotonic()>=until:
                    raise RuntimeError(f"Waiting for training {name} / {seed}")
                sleep(12)
            if monotonic()>=until:
                raise TimeoutError("Probe supervisory wall limit reached")
            out.mkdir(parents=True,exist_ok=True)
            cmd=["taskset","-c",str(core),sys.executable,"-m","hdeirl.wm_curiosity_probe","--training",str(training),
                 "--environment",name,"--seed",str(seed)]
            with (out/"log").open("a") as stream:
                print(rt.now(),*cmd,file=stream,flush=True)
                subprocess.run(cmd,cwd=rt.ROOT,check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=1200)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,default=DEFAULT)
    p.add_argument("--environment")
    p.add_argument("--seed",type=int)
    p.add_argument("--cores",nargs="+",type=int)
    p.add_argument("--wait-seconds",type=int,default=7200)
    args=p.parse_args()
    training=args.training.resolve()
    spec=queue.read(training/"protocol.json")
    if rt.digest(spec)!=rt.digest(queue.read(rt.ROOT/"experiments/wm_curiosity.json")):
        raise ValueError("Use the frozen study protocol")
    if args.seed is not None:
        rt.use_reference()
        torch.set_num_threads(1)
        if args.seed not in spec["seeds"] or args.environment not in spec["environments"]:
            p.error("Unregistered environment or seed")
        evaluate(training,args.environment,args.seed)
        return
    cores=args.cores or []
    if not 1<=len(set(cores))==len(cores)<=len(spec["seeds"]) or not set(cores)<=os.sched_getaffinity(0):
        p.error("Select distinct available CPU cores")
    out=training/"probe"
    out.mkdir(exist_ok=True)
    with (out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source=queue.read(training/"state.json")
        identity=dict(code=rt.command("git","rev-parse","HEAD"),training=source["code"],netcc=rt.REVISION,
                      protocol_sha256=rt.digest(spec),probe_protocol_sha256=rt.digest(queue.read(rt.ROOT/"experiments/wm_curiosity_probe.json")),cores=cores)
        path=out/"state.json"
        state=queue.read(path) if path.exists() else dict(**identity,attempts=[],platform=sys.platform,
                                                         torch=torch.__version__,cpu_model=source["cpu_model"])
        if any(state[k]!=v for k,v in identity.items()):
            raise ValueError("Resume the original probe guards")
        if state.get("status")=="succeeded":
            return
        if len(state["attempts"])>=3:
            raise RuntimeError("Probe retry budget exhausted")
        state["attempts"].append(dict(started=rt.now(),command=[sys.executable,"-m","hdeirl.wm_curiosity_probe",*sys.argv[1:]]))
        state.update(status="running")
        rt.write_json(path,state)
        try:
            deadline=monotonic()+args.wait_seconds
            with ThreadPoolExecutor(max_workers=len(cores)) as pool:
                jobs=[pool.submit(lane,training,spec,spec["seeds"][i::len(cores)],c,deadline) for i,c in enumerate(cores)]
                for j in jobs:
                    j.result()
            rt.write_json(out/"evidence.json",summarize(training,spec))
            state.update(status="succeeded")
        except BaseException as exc:
            state.update(status="failed")
            state["attempts"][-1]["error"]=repr(exc)
            raise
        finally:
            state["attempts"][-1]["ended"]=rt.now()
            rt.write_json(path,state)


if __name__=="__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    main()
