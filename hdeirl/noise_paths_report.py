"""Build the local decision report from completed acquisition and replay experiments."""

import argparse
from pathlib import Path
from statistics import mean, median
from time import monotonic, sleep

from . import queue, runtime as rt
from .joint_report import digest_file, interval


def table(header, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"]*len(header), *rows])


def build(out, online, replay, replication):
    sources = [queue.read(p / "state.json") for p in (online,replay,replication)]
    if any(s["status"]!="succeeded" for s in sources):
        raise ValueError("All three studies must have complete evidence")
    live=queue.read(online/"evidence.json")["environments"]
    paths=queue.read(replay/"evidence.json")
    exact_replay=queue.read(replay/"protocol.json").get("exact_reference",True)
    if not exact_replay and not queue.read(replay/"native_cpu_control"/"result.json")["same_source_verified"]:
        raise ValueError("CPU-native positive control has not passed")
    repeat=queue.read(replication/"swing"/"evidence.json")
    old=rt.ROOT/queue.read(replay/"protocol.json")["source"]/"swing"
    old_jobs=queue.read(old/"queue.json")["jobs"]
    traces={(j["seed"],j["method"]):queue.read(old/j["result"]/"summary.json")["evaluations"] for j in old_jobs}
    trajectory=[]
    for i,row in enumerate(traces[610,"independent"]):
        differences=[traces[s,"latent_factor"][i]["episode_return"]-traces[s,"independent"][i]["episode_return"]
                     for s in range(610,616)]
        trajectory.append([str(row["step"]),f"{mean(differences):+.3f}",str(sum(x>0 for x in differences))])
    effects=paths["fresh"]
    labels={"total":"原始联合训练减独立训练","data_native":"固定独立学习规则，交换数据",
            "data_joint":"固定联合学习规则，交换数据","learner_native":"固定独立采集的数据，交换学习规则",
            "learner_joint":"固定联合采集的数据，交换学习规则","interaction":"两因素交互",
            "data_average":"数据差的两种顺序平均","learner_average":"学习规则差的两种顺序平均"}
    if not exact_replay:
        labels["total"]="固定旧数据，在 CPU 上联合组合减独立组合"
    row_paths=[[label,interval(effects[k],"crossed_ci95"),interval(paths["equal_steps"][k]),interval(paths["equal_time"][k])]
               for k,label in labels.items()]
    online_rows, costs=[],[]
    for name in ("kuramoto","sis","swing"):
        data=live[name]
        online_rows.append([name,interval(data["equal_steps"]),interval(data["equal_time"]),
                            interval(data["heldout"],"crossed_ci95"),f"{data['median_slowdown_pct']:+.1f}%",
                            str(data["equal_steps"]["wins"])+"/6","通过" if data["passed"] else "未通过"])
        rows=data["rows"]
        pair=lambda k:" / ".join(f"{median(row[k][i] for row in rows):.2f}" for i in range(2))
        costs.append([name,pair("throughput"),pair("updates_s"),pair("host_MiB"),
                      f"{median(r['last_fit']['rms_correlation'] for r in rows):.4f}",
                      f"{sum(r['worker_hours'] for r in rows):.3f}"])
    passes=sum(v["passed"] for v in live.values())
    def reliability(k):
        low,high=effects[k]["crossed_ci95"]
        return "区间完全低于零" if high<0 else "区间完全高于零" if low>0 else "区间包含零"
    report=[
        "# 采集噪声、训练数据与学习规则",
        f"新采集器在三个环境中有 {passes} 个满足预先规定的全部收益和耗时条件。"
        + ("可以推进更长预算的独立复验。" if passes==3 else "继续用原生独立噪声作为跨环境默认。"),
        "## Swing 的历史差距何时出现",
        "六组旧训练 seed 610–615 使用同一批上游初态，用对角策略评估每个训练检查点。下表为联合训练减独立训练的回报差。"
        "中途检查点用于定位时间窗口，没有对多次查看作显著性推断。",
        table(["原始转移步","平均成对差","联合臂胜数"],trajectory),
        "## 交换真实回放与学习规则",
        "独立或联合采集者的已记录回合，分别交给独立或联合学习规则。每种子的四次重训都从同一初始化出发，"
        "严格按照原时间顺序开放回合，复现采样和学习随机数，每次 1,301 个更新。"
        + ("两个原始组合在全部六个种子上逐位复现模型、两个优化器、Q 尺度、学习随机流和历史评估。" if exact_replay else
           "本表在 CPU 上重训旧 GPU 策略采集的数据。独立的 CPU 原生阳性对照逐位复现模型、两个优化器、Q 尺度、学习随机流和所有历史评估。"
           "CPU 的噪声随机流与 GPU 不同，以下 CPU 分解只能回答换训练后端后固定数据的反应。") +
        "反事实组合没有收集新的训练转移。所有结论使用原始回报单位，数值越高越好。",
        table(["配对对照","12 个新初态","等转移，原评估初态","等回放耗时，原评估初态"],row_paths),
        "新初态 641000–641011 的区间按训练种子和共用初态交叉重采样。其余两列按训练种子给出配对 t 区间。"
        "等时点取四个组合的最短终点的最近一次已完成评估，回放时间包含指定评估及已执行的检查点维护。"
        "数据差和学习规则差各自对两种交换顺序取平均，两者逐种子、逐初态之和等于观测到的总差。"
        f"本轮数据分量{reliability('data_average')}，学习规则分量{reliability('learner_average')}，交互分量{reliability('interaction')}。"
        "历史联合策略收集的数据包含当时均值、尺度和采样相关性共同造成的轨迹变化。固定回放的交换无法再把这些历史影响逐个剥离。"
        "这里的学习规则同时控制 TD 目标与 Actor 更新。",
        "## 新种子的真实在线检验",
        "采集器对近期普通观测上原生有界动作位置的变化估计相关性，收缩到单位阵并每回合更新一次。"
        "训练过程中仅行为动作使用相关创新，两个学习臂均使用原生 TD 目标、Actor 目标和评估分布。"
        "同一算法和超参数分别在三个 E8 环境训练，六个新种子 710–715，每次 6,300 个真实转移、5,000 步随机预热。"
        "同一种子共用一个 CPU 物理核心，顺序交替。初始策略和所有完整预热轨迹在每对运行中严格一致。",
        table(["环境","等转移回报差","等训练时长回报差","12 个新初态回报差","配对训练耗时增幅","等转移胜数","判据"],online_rows),
        "在线的等步与等时列采用四个共享评估初态，显示按训练种子计算的配对 95% t 区间。"
        "额外的 12 个初态 652000–652011 只用于终点确认，区间对训练种子和初态交叉重采样。"
        "同一环境须在三列均达到正的区间下界，且配对耗时中位数增加不超过 10%。"
        "这些是多个短训练样本，无法确定正式训练预算下的渐近回报。",
        "## Swing 的独立复验",
        "首轮线上实验结束后，根据 Swing 的逐种子分布选定一次独立复验。"
        "训练参数、相关强度、预算和判断规则全部锁定，改用 12 个新训练种子 730–741 以及全新的评估初态。"
        "两个阶段分别计分。首轮选择该任务对复验动机的影响保存在本机 decision.json。",
        table(["阶段","等转移差","等时差","12 个新初态差","按训练种子的回报差中位数","正差种子","训练耗时增幅"],[
            [label,interval(d["equal_steps"]),interval(d["equal_time"]),interval(d["heldout"],"crossed_ci95"),
             f"{median(d['heldout']['paired_training']['differences']):+.3f}",
             f"{d['heldout']['paired_training']['wins']}/{len(d['rows'])}",f"{d['median_slowdown_pct']:+.1f}%"]
            for label,d in [("首轮筛选",live["swing"]),("独立复验",repeat)]]),
        "独立复验通过预设的三个区间和耗时条件。" if repeat["passed"] else
        "独立复验未达到预设的三个区间和耗时条件。",
        "## 实际开销与运行记录",
        table(["环境","转移/秒，原生 / 新采集","更新/秒，原生 / 新采集","峰值主存 MiB，原生 / 新采集",
               "末次非对角相关 RMS","全部在线进程小时"],costs),
        "首轮在线比较共 36 次训练，226,800 个转移和 46,836 次更新。Swing 独立复验另有 24 次训练、151,200 个转移、31,224 次更新。"
        "固定数据比较共 24 次重训、31,224 次更新。"
        "真实在线训练时间和历史数据重训时间分别计量。每次运行的设备、配对顺序、实际墙钟、回放截止步、"
        "回合回报、完整权重、随机数和优化器状态位于对应账本。",
        f"在线工作代码 {sources[0]['code']}，历史回放工作代码 {sources[1]['code']}，只读上游 {rt.REVISION}。"
        " GitHub 保存工程与协议，本机保留数值报告与模型。"
        " [复现协议](https://github.com/jodyyyyy/HDEIRL/blob/main/experiments/noise_paths.md)"
    ]
    out.mkdir(parents=True,exist_ok=True)
    path=out/"REPORT.md"
    path.write_text("\n\n".join(report)+"\n")
    indexed=[path,old/"queue.json",old/"evidence.json"]
    for directory in (online,replay,replication):
        indexed.extend(directory/f for f in ("protocol.json","state.json","evidence.json"))
    if (replication/"decision.json").exists():
        indexed.append(replication/"decision.json")
    for directory in list(online.iterdir()) + list(replication.iterdir()):
        if not (directory/"evidence.json").exists():
            continue
        indexed.append(directory/"evidence.json")
        for state in directory.glob("s*/queue.json"):
            indexed.extend((state,state.parent/"protocol.json"))
            for job in queue.read(state)["jobs"]:
                indexed.extend(state.parent/job["result"]/f for f in ("last.pt","manifest.json","summary.json"))
    for done in replay.glob("s*/complete.json"):
        indexed.extend((done,done.parent/"allocation.json"))
        for f in done.parent.glob("*/result.json"):
            indexed.extend((f,f.parent/"last.pt",f.parent/"manifest.json"))
    if not exact_replay:
        indexed.extend(replay/"native_cpu_control"/f for f in ("result.json","last.pt","manifest.json"))
        indexed.append(replay/"decision.json")
    rt.write_json(out/"HANDOFF.json",dict(created=rt.now(),reporter=rt.command("git","rev-parse","HEAD"),
                  reporter_sha256=digest_file(Path(__file__)),netcc=rt.REVISION,online=sources[0]["code"],
                  exact_historical_gpu_replay=exact_replay,
                  replay=sources[1]["code"],replication=sources[2]["code"],base=str(rt.RUNS.resolve()),
                  files={str(f.resolve().relative_to(rt.RUNS.resolve())):digest_file(f) for f in indexed}))
    print(path,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online",type=Path,default=rt.RUNS/"three-environment-collection-only-v1")
    p.add_argument("--replay",type=Path,default=rt.RUNS/"swing-replay-paths-v1")
    p.add_argument("--replication",type=Path,default=rt.RUNS/"swing-collection-replication-v1")
    p.add_argument("--out",type=Path,default=rt.RUNS/"noise-paths-v1")
    p.add_argument("--wait-seconds",type=int,default=0)
    args=p.parse_args()
    deadline=monotonic()+args.wait_seconds
    while True:
        states=[queue.read(d/"state.json")["status"] if (d/"state.json").exists() else "pending" for d in (args.online,args.replay,args.replication)]
        if all(s=="succeeded" for s in states):
            break
        if "failed" in states or monotonic()>=deadline:
            raise RuntimeError(f"Awaiting completed study ledgers: {states}")
        sleep(15)
    build(args.out.resolve(),args.online.resolve(),args.replay.resolve(),args.replication.resolve())


if __name__=="__main__":
    main()
