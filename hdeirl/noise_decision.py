"""Build the private research decision and a small portable evidence bundle."""

import argparse
import os
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from hdeirl import queue, runtime as rt
from hdeirl.score import paired
from hdeirl.joint_report import digest_file, interval
from hdeirl.noise_paths_report import table


def completed(directory):
    state = queue.read(directory/"state.json")
    if state["status"] != "succeeded":
        raise ValueError(f"Required evidence has not completed in {directory}")
    return queue.read(directory/"evidence.json")


def interpolated_time(directory):
    differences = []
    end_gaps, spacings = [], []
    for ledger in sorted(directory.glob("s*/queue.json")):
        trace = {job["method"]: queue.read(ledger.parent/job["result"]/"summary.json")["evaluations"]
                 for job in queue.read(ledger)["jobs"]}
        deadline = min(rows[-1]["elapsed"] for rows in trace.values())
        returns = {}
        for method, rows in trace.items():
            x = np.asarray([row["elapsed"] for row in rows])
            y = np.asarray([row["episode_return"] for row in rows])
            returns[method] = float(np.interp(deadline,x,y))
            if deadline < x[-1]:
                idx = int(np.searchsorted(x,deadline))
                end_gaps.append(float(x[-1]-deadline))
                spacings.append(float(x[idx]-x[idx-1]))
        differences.append(returns["replay_collection"] - returns["independent"])
    return dict(paired=paired(differences),median_final_gap=median(end_gaps),median_grid_spacing=median(spacings))


def build(base):
    out = base/"noise-paths-v1"
    online = base/"three-environment-collection-only-v1"
    rep = base/"swing-collection-replication-v1"
    reward = base/"warmup-reward-copula-v1"
    geom = base/"collection-geometry-v1"
    direct = base/"warmup-reward-direct-v1"
    direct_results = completed(direct)["environments"]
    live = completed(online)["environments"]
    repeat = completed(rep)["environments"]["swing"]
    screen = completed(reward)["environments"]
    geometry = queue.read(geom/"evidence.json")["environments"]
    tasks = ("kuramoto","sis","swing")
    timing = {k:interpolated_time(online/k) for k in tasks}
    timing["Swing 独立复验"] = interpolated_time(rep/"swing")
    rt.write_json(out/"time-sensitivity.json",timing)
    metric = lambda e: interval(e, "crossed_ci95", 2)
    live_rows = []
    for env, sample in [*((key,live[key]) for key in tasks),("Swing 独立复验",repeat)]:
        training = sample["heldout"]["paired_training"]
        live_rows.append([env,str(len(sample["rows"])),interval(sample["equal_steps"],digits=2),
                          interval(sample["equal_time"],digits=2),metric(sample["heldout"]),
                          f"{training['wins']}/{len(sample['rows'])}",f"{sample['median_slowdown_pct']:+.1f}%"])
    summary = [f"# 三环境 E8 联合探索噪声的研究结论",
        f"近期策略变化作为相关方向的采集器，在三个任务中有 {sum(live[k]['passed'] for k in tasks)} 个通过预设标准。"
        f"直接从随机动作与真实回报估计相关方向的预热检验，有 {sum(screen[k]['passed'] for k in tasks)} 个任务通过。"
        + ("进入在线验证。" if all(screen[k]["passed"] for k in tasks) else "本轮保留独立高斯作为三任务共用基线。"),
        "## 相同模块在三个真实训练环境中的效果",
        table(["任务","训练种子","等步回报差 [95%]","等时回报差 [95%]","12 个新初态回报差 [95%]","新初态胜数","配对耗时变化"],live_rows),
        "同一 E8 原生学习器只在收集经验时改变动作的联合采样，两臂保持每个坐标的边缘分布。前三行训练种子是 710–715，最后一行使用独立的 730–741。"
        "每次运行 6,300 步，前 5,000 步沿用均匀预热，随后完成 1,301 次更新。两组在线实验共 60 次训练、378,000 个真实转移。"
        "等步和等时按训练种子计算配对 t 区间，等时按每对任务中较短耗时取最近已完成的评估。新初态同时按训练种子和共用初态交叉自助重采样。",
        "首轮与复验的 Swing 逐训练种子新初态回报差分别为 " +
        " 和 ".join(", ".join(f"{a:+.2f}" for a in v["heldout"]["paired_training"]["differences"]) for v in (live["swing"],repeat))+
        f"。独立复验的种子中位差为 {median(repeat['heldout']['paired_training']['differences']):+.2f}。",
        "## 等时比较对评估间隔有多敏感",
        "主协议使用在共同截止时间之前真实完成的最后一次评估。Swing 复验中这一规则在每一对种子上都比较 6,150 与 6,300 步。"
        f"两臂终点评估耗时的中位差为 {timing['Swing 独立复验']['median_final_gap']:.1f} 秒，"
        f"相邻末段评估间隔的中位数为 {timing['Swing 独立复验']['median_grid_spacing']:.1f} 秒。"
        "下表同时给出事后敏感性检验，用相邻两个实际评估之间的线性插值估计共同截止时刻的回报。插值依赖局部线性假设。",
        table(["任务","已完成的评估 [95%]","线性插值 [95%]"],[
            [k,interval((repeat if k=="Swing 独立复验" else live[k])["equal_time"],digits=2),interval(timing[k]["paired"],digits=2)] for k in timing]),
        "## 同一相关强度实际改变了多少",
        "当前行为高斯的相关矩阵为 R=0.75I+0.25C。C 来自最近四个回合不同观测上原生有界动作位置的变化。"
        "保持边缘时，每步联合 KL 距离为 −½ log det R。三个环境的数值取六个训练种子的中位数。"
        "位移用冻结的末端策略、60 个实际状态和每状态 64 组共用随机数估计。原生标准差用两次独立抽样估计，两个动作指标都除以动作的物理范围。",
        table(["任务","动作维度","联合 KL，nat","有效秩 / 维度","动作位移，占范围","原生标准差，占范围","0.125 nat 下的收缩系数"],
              [[k,str(geometry[k]["rows"][0]["dim"]),f"{g['kl_nats']:.3f}",f"{g['rank_fraction']:.3f}",
                f"{100*g['action_shift_fraction_of_range']:.2f}%",f"{100*g['independent_action_sd_fraction_of_range']:.2f}%",
                f"{g['capped_strength']:.3f}"] for k in tasks for g in [geometry[k]["medians"]]]),
        "## 用真实奖励学习动作相关方向",
        "每个任务使用 6 个种子的随机预热动作和未来 10 步折扣奖励拟合方向，再在另外 6 个种子上用精确的单动作密度比估计干预效应。"
        "36 个组合共用拟合种子与检验种子，统计区间按两个种子维度重采样。在同一状态只替换一次动作的联合分布，后续动作仍由原随机策略产生。"
        "随机翻转坐标符号的对照与候选具有完全相同的特征值和联合熵。",
        table(["任务","相对独立的十步回报差 [95%]","相对等谱随机方向 [95%]","最小有效样本比例","晋级"],
              [[k,interval(screen[k]["effects"]["versus_independent"],"crossed_ci95",5),
                interval(screen[k]["effects"]["versus_shuffled"],"crossed_ci95",5),f"{screen[k]['minimum_ess']:.1%}",
                "通过" if screen[k]["passed"] else "未通过"] for k in tasks]),
        "该离线估计适用于随机预热的状态、均匀动作边缘和十步目标。整回合策略收益和最终训练收益需要单独在线检验。"
        "代码只读取普通交互提供的动作、奖励和回合边界。"]
    summary.extend(["## 新初态上的直接模拟器对照",
        "保留上述全部方向和强度。每个方向在 24 个新初态上检验，先执行同一组随机动作直至预先抽取的时点，"
        "在该处分别使用独立、已学方向与等谱随机方向抽样，再执行相同的九步随机动作。每个初态平均正负一对创新，使用原生模拟器直接计算十步折扣回报。"
        "每个种子的实验都逐项检查干预前观测相同。",
        table(["任务","相对独立的十步回报差 [95%]","相对等谱随机方向 [95%]","模拟器转移数"],[
            [k,interval(d["effects"]["versus_independent"],"crossed_ci95",6),interval(d["effects"]["versus_shuffled"],"crossed_ci95",6),
             f"{d['simulator_transitions']:,}"] for k,d in direct_results.items()]),
        f"直接检验中 {sum(v['both_positive'] for v in direct_results.values())}/3 个环境的两项区间下界同时为正。"
        "这项检验消除了重要性权重集中的影响，估计目标仍是随机预热状态上换一次动作的短期回报。"])
    files = [geom/"evidence.json",rep/"decision.json",out/"RESUME.md",out/"time-sensitivity.json"]
    files.extend(direct/f for f in ("state.json","protocol.json","evidence.json"))
    files.extend(direct.glob("*/s*/b*.json"))
    if (direct/"runtime.json").is_file():
        files.append(direct/"runtime.json")
    for stage in (online,rep,reward):
        files.extend(stage/f for f in ("state.json","protocol.json","evidence.json"))
    for title, name, detailed in (("CPU 固定数据敏感性","swing-cpu-paths-v1","noise-cpu-sensitivity-report-v1"),
                                  ("原始 GPU 的精确归因","swing-replay-paths-v1","noise-paths-v1")):
        directory=base/name
        state=queue.read(directory/"state.json")
        if state["status"] != "succeeded":
            summary.append(f"## {title}\n\n生成本报告时账本状态为 {state['status']}，已完成历史组合 {len(list(directory.glob('s*/*/result.json')))}/24。")
            continue
        effect = queue.read(directory/"evidence.json")["fresh"]
        summary.append(f"## {title}\n\n"+table(["固定回放的 Swing 对照","12 个新初态的回报差 [95%]"],
                    [[label,metric(effect[k])] for k,label in [("total","联合组合减独立组合"),("data_native","独立学习规则下换数据"),
                     ("learner_native","原生数据上换学习规则"),("data_average","两种顺序平均的数据分量"),
                     ("learner_average","两种顺序平均的学习规则分量"),("interaction","数据与学习规则的交互")]]))
        summary.append("这里重训了六个种子的真实历史数据。学习规则同时包含 TD 目标和 Actor 更新。数据分量包括旧策略均值、尺度和噪声对采集轨迹的共同影响。" +
            ("CPU 原生阳性对照重现了权重、两个优化器、Q 尺度、学习与评估随机流和完整评估轨迹。此表使用 CPU 随机流重训旧 GPU 数据。"
            if name=="swing-cpu-paths-v1" else "十二个原始数据与学习规则相匹配的组合均逐位重现原训练，并重现每次原始评估。"))
        files.extend(directory/f for f in ("state.json","protocol.json","evidence.json"))
        files.extend(base/detailed/f for f in ("REPORT.md","HANDOFF.json") if (base/detailed/f).is_file())
        if name=="swing-cpu-paths-v1":
            files.extend([directory/"decision.json",directory/"native_cpu_control"/"result.json"])
    summary.extend(["## 推断范围与接手",
        "固定边缘的相关性没有任务无关的收益保证。例如只用两个零均值单位高斯动作，奖励取动作乘积或其相反数，"
        "从独立改成相关系数 ρ 后，两个任务的期望回报分别改变 +ρ 与 −ρ。三任务实测检验的是可迁移的学习规则。"
        "本轮证据对应 E8 的短程训练，无法确定长训练或其他策略架构的效果。",
        "代码、数学协议和工作提交登记在 GitHub。本机 runs 目录保留原始权重、回放及完整证据。"
        "相邻的 DECISION_DATA.zip 包含数值摘要及校验索引，可单独交给下一次对话。"
        " [GitHub 交接入口](https://github.com/jodyyyyy/HDEIRL/blob/main/CODEX_START.md)"])
    path=out/"DECISION.md"
    path.write_text("\n\n".join(summary)+"\n")
    files=sorted(set([*files,path]))
    index=out/"DECISION_INDEX.json"
    rt.write_json(index,dict(created=rt.now(),code=rt.command("git","rev-parse","HEAD"),
                             writer_sha256=digest_file(Path(__file__)),root=str(base),
                             files={str(f.relative_to(base)):digest_file(f) for f in files}))
    tmp=out/"DECISION_DATA.tmp"
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as bundle:
        for f in [*files,index]:
            bundle.write(f,str(f.relative_to(base)))
    os.replace(tmp,out/"DECISION_DATA.zip")
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=rt.RUNS)
    print(build(p.parse_args().base.resolve()))
