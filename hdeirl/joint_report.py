"""Summarize the completed E8 training and held-out deployment studies on this host."""

import argparse
import contextlib
import hashlib
import os
from pathlib import Path
from statistics import median

import torch

from . import queue, runtime as rt
from .score import paired


@torch.no_grad()
def replay_coverage(root, spec):
    """Compare post-warmup visits with the shared warmup in native actor input features."""
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.models.node_features import node_features
    from netcc_rl.environments import make_env

    jobs = queue.read(root / "queue.json")["jobs"]
    cfg = load_config(rt.reference_config(spec["environment"], spec["arm"]), ["device=cpu"])
    with contextlib.closing(make_env(cfg)):
        horizon = cfg.episode_length
        warm_count = spec["warmup"] // horizon
        first_clean = (spec["warmup"] + horizon - 1) // horizon
        offsets = list(range(15, horizon, 15))

        def features(episodes):
            obs = torch.cat([ep["obs"][offsets] for ep in episodes])
            return node_features(obs, cfg).flatten(1).double()

        rows = []
        for seed in spec["seeds"]:
            cases = {}
            for job in jobs:
                if job["seed"] == seed:
                    ckpt = torch.load(root / job["result"] / "last.pt", map_location="cpu", weights_only=False)
                    cases[job["method"]] = ckpt["episodes"]
            control, factor = cases["independent"], cases["latent_factor"]
            if any(not torch.equal(a["obs"], b["obs"]) for a, b in zip(control[:warm_count], factor[:warm_count])):
                raise ValueError(f"Different warmup observations in {root.name} seed {seed}")
            reference = features(control[:warm_count - 5])
            spread = reference.std(0, unbiased=False)
            active = spread > 1e-6
            ref_scaled = reference[:, active] / spread[active]

            def distance(episodes):
                x = features(episodes)[:, active] / spread[active]
                return torch.cdist(x, ref_scaled).min(1).values.mean().item()

            calibration = distance(control[warm_count - 5:warm_count])
            if calibration <= 0:
                raise ValueError("A positive held-out warmup distance is required")
            rows.append(dict(seed=seed, calibration=calibration, active_coordinates=int(active.sum()),
                             independent=distance(control[first_clean:]) / calibration,
                             latent_factor=distance(factor[first_clean:]) / calibration))
    return dict(pairs=rows, effect=paired([r["latent_factor"] - r["independent"] for r in rows]),
                reference_episodes=warm_count - 5, calibration_episodes=5,
                post_episodes=len(control) - first_clean, observation_offsets=offsets)


def interval(effect, key="ci95", digits=3):
    lo, hi = effect[key]
    return f"{effect['mean']:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def charged_time(directory, spec, jobs):
    """Charge discarded work after the last durable checkpoint. Exclude idle queue time."""
    costs, timings = {}, {}
    for job in jobs:
        key = (job["seed"], job["method"])
        attempts = job["attempts"]
        completed = queue.read(directory / job["result"] / "summary.json")
        # A replacement control is a second measurement on the paired device.
        # Its first successful measurement contributes to total resources, separately.
        costs[key] = sum(a["wall_seconds"] for a in attempts if a.get("exit_code") != 0)
        costs[key] += attempts[-1]["wall_seconds"]
        charges = []
        for i, attempt in enumerate(attempts[:-1], 1):
            if attempt.get("exit_code") == 124:
                point = queue.read(directory / f"{job['id']}-resume{i}.json")
                charges.append((point["saved_step"], max(0, attempt["wall_seconds"] - point["saved_elapsed"])))
            elif attempt.get("exit_code") != 0:
                charges.append((-1, attempt["wall_seconds"]))
        timings[key] = [(v["step"], v["episode_return"], v["elapsed"] + sum(
            seconds for step, seconds in charges if v["step"] > step)) for v in completed["evaluations"]]
    differences, cutoffs, ratios = [], [], []
    for seed in spec["seeds"]:
        control, factor = (timings[seed, method] for method in spec["methods"])
        deadline = min(control[-1][-1], factor[-1][-1])
        a, b = (max((v for v in trace if v[-1] <= deadline), key=lambda v: v[0]) for trace in (control, factor))
        cutoffs.append([a[0], b[0]])
        differences.append(b[1] - a[1])
        ratios.append(costs[seed, "latent_factor"] / costs[seed, "independent"])
    return dict(equal_time=paired(differences), cutoff_steps=cutoffs, worker_ratios=ratios,
                worker_slowdown_pct=100 * (median(ratios) - 1))


def digest_file(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def run(training, holdout, direction):
    if any(queue.read(root / "state.json")["status"] != "succeeded" for root in (training, holdout)):
        raise ValueError("Both studies must have completed successfully")
    source = queue.read(training / "evidence.json")
    gate_spec = queue.read(holdout / "protocol.json")
    if source["protocol_sha256"] != gate_spec["source_protocol"] or source["code"] != gate_spec["source_revision"]:
        raise ValueError("The validation did not use these training checkpoints")
    rt.use_reference()
    torch.set_num_threads(1)
    coverage, charges, learning_signals = {}, {}, []
    direct_signals = 0
    rows, frozen, behavior, hardware, operational = [], [], [], [], []
    indexed = [training / n for n in ("protocol.json", "state.json", "evidence.json")]
    indexed.extend(holdout / n for n in ("protocol.json", "state.json"))
    for name, result in source["environments"].items():
        directory = training / name
        spec = queue.read(directory / "protocol.json")
        jobs = queue.read(directory / "queue.json")["jobs"]
        arms = result["score"]["arms"]
        base, arm = arms["independent"], arms["latent_factor"]
        validation = queue.read(holdout / name / "evidence.json")["result"]
        fx = validation["effects"]
        lo, hi = fx["learned_heads"]["crossed_ci95"]
        if lo > 0 or hi < 0:
            learning_signals.append(f"{name} 的新初态学习差为 {interval(fx['learned_heads'], 'crossed_ci95')}。")
        lo, hi = fx["full_minus_diagonal"]["crossed_ci95"]
        direct_signals += int(lo > 0 or hi < 0)
        coverage[name] = replay_coverage(directory, spec)
        charges[name] = charged_time(directory, spec, jobs)
        op = charges[name]
        operational.append([name, interval(op["equal_time"]), f"{op['worker_slowdown_pct']:+.1f}%",
                            " / ".join(f"{a}–{b}" for a, b in op["cutoff_steps"])])
        indexed.extend(directory.glob("*-resume*.json"))
        if (directory / "device-reassignment.json").exists():
            indexed.extend(directory / f for f in ("device-reassignment.json", "queue-before-device-change.json"))
            original = directory / queue.read(directory / "device-reassignment.json")["previous_result"]
            indexed.extend(original / f for f in ("manifest.json", "summary.json", "last.pt"))
        sums = [queue.read(directory / j["result"] / "summary.json")["noise_diagnostics"]
                for j in jobs if j["method"] == "latent_factor"]
        rows.append([name, f"{base['mean_final_return']:.3f}", f"{arm['mean_final_return']:.3f}",
                     interval(arm["equal_steps"]), interval(arm["equal_time"]),
                     f"{arm['equal_steps']['wins']}/6", f"{arm['median_slowdown_pct']:+.1f}%"])
        frozen.append([name, " / ".join(f"{v:g}" for v in validation["selected"]),
                       *[interval(fx[k], "crossed_ci95", 4) for k in
                         ("learned_heads", "full_minus_diagonal", "gated_minus_diagonal", "gated_minus_native")]])
        behavior.append([name, *[f"{median(s[k] for s in sums):.4f}" for k in
                                 ("rms_offdiagonal", "mean_signed_offdiagonal", "mean_marginal_std",
                                  "paired_action_rms", "mean_entropy_cost_nats")],
                         interval(coverage[name]["effect"])])
        pair = lambda k: f"{base[k]:.1f} / {arm[k]:.1f}"
        actual_devices = sorted({j["gpu"] for j in jobs})
        hardware.append([name, ", ".join(map(str, actual_devices)), pair("median_steps_s"), pair("median_updates_s"),
                         pair("median_peak_cuda_MiB"), pair("median_peak_host_MiB"),
                         f"{result['score']['worker_hours']:.3f}"])
        indexed.extend(directory / f for f in ("queue.json", "protocol.json", "scoreboard.json", "evidence.json"))
        indexed.append(holdout / name / "evidence.json")
        for job in jobs:
            indexed.extend(directory / job["result"] / f for f in ("manifest.json", "summary.json", "last.pt"))
        for seed in spec["seeds"]:
            indexed.extend(holdout / name / f"s{seed}" / f for f in ("manifest.json", "result.json"))
    rt.write_json(training / "coverage.json", coverage)
    rt.write_json(training / "operational-time.json", charges)

    def table(header, entries):
        return "\n".join("| " + " | ".join(row) + " |" for row in [header, ["---"] * len(header), *entries])

    passed = sum(row["passed"] for row in source["environments"].values())
    outcome = f"三个任务中有 {passed} 个通过预设门槛。"
    conclusion = ("该候选具备进入更长训练验证的初步证据。" if passed == 3 else
                  "当前证据不足以将此候选作为三环境通用改进迁移到主配置。")
    steps = sum(r["score"]["steps"] for r in source["environments"].values())
    updates = sum(r["score"]["updates"] for r in source["environments"].values())
    changed = training / "swing" / "device-reassignment.json"
    hardware_note = ""
    if changed.is_file():
        change = queue.read(changed)
        old, new = change["devices"]
        hardware_note = (f"Swing 的 {change['previous_result']} 已保留。因设备 {old} 占用，在空闲设备 {new} "
                         "重测这个对照，并与同卡联合臂配对。总进程小时包含额外的对照，配对增幅采用新设备上的对照。")
    report = [
        "# 三个 E8 环境的联合探索噪声", outcome + conclusion,
        "旧的相位参照控制器利用振子相位及可控节点分组来改变动作均值。本实验只给噪声头已有 Actor 的全局隐状态。"
        "相同超参数在三个任务上分别拟合权重。两个训练臂保持原生均值和尺度头，以及相同的环境、奖励与优化目标。",
        "## 共同评估噪声下的训练效果",
        "每个环境 6 对训练种子，每次 6,300 个真实转移，原生随机预热 5,000 步，1,301 次学习更新。"
        f"共 {steps:,} 个转移、{updates:,} 次更新。两臂的初始评估和完整预热回合逐种子一致。"
        "训练期间联合噪声同时用于采集、TD 目标和 Actor 更新。评估两臂一律用独立创新。"
        "回报越高越好，各行采用该任务的原始单位。括号内为按 6 个训练种子配对的 95% t 区间。"
        "等时列按每个种子的较短运行时刻取双方各自最近一次评估。通过要求两列区间下界均大于零，配对耗时中位数增加不超过 10%。",
        table(["环境", "独立回报", "联合训练回报", "等转移回报差", "等时回报差", "等转移胜数", "耗时增幅"], rows),
        "## 冻结策略，切换部署时的噪声",
        "每个权重使用另外 12 个从未参与选择的初态，所有比较共享初态和基础噪声。先用最后八个训练回合与原有 critic 选择相关强度。"
        "下表的区间对训练种子和评估初态交叉重采样。0 表示独立，1 表示全部使用已学相关。"
        "“学习差”将两个训练臂都以 0 强度执行。中间两列在同一冻结策略上切换强度。“总差”将选强度的策略与原生独立基线比较。",
        table(["环境", "按种子选出的强度", "学习差", "全强度减独立", "选强度减独立", "总差"], frozen),
        f"在同一个联合训练策略上，只切换执行噪声时，有 {direct_signals} 个环境的 95% 区间排除零。"
        + "".join(learning_signals),
        "## 相关结构、实际动作与状态访问",
        "下列前五项取六个训练种子的中位数。每个种子在其最后三个训练回合的观察上计算。"
        "相关系数在标准化噪声中测量，动作 RMS 在 tanh 和动作区间变换后测量，共用同一组随机数。"
        "熵损失以每个联合动作为单位。初始化的非对角相关系数为 0.1225。",
        table(["环境", "非对角相关 RMS", "非对角相关均值", "边缘标准差均值", "执行动作差 RMS", "熵损失 nat", "访问距离差"], behavior),
        "访问距离是附加的探索性指标。对同一种子，用两臂相同的前 28 个预热回合作为参照，"
        "用随后 5 个完整预热回合标定尺度。在预热后 8 个完整回合，每 15 步取一次已有 Actor 输入的原生节点特征，"
        "按参照坐标标准差标准化，忽略参照标准差不超过 10⁻⁶ 的常数坐标。测量到最近参照状态的距离，除以标定回合的平均距离。"
        "正差表示联合训练的轨迹在这套表示中离预热样本更远。它测量此时段的访问变化，无法单独判断是否探索到更高价值状态。",
        "## 运行成本",
        "每格依次给出独立、联合训练的六种子中位数。显存使用 PyTorch 峰值分配量，主存为进程峰值 RSS。"
        "最后一列是各训练进程实际用时之和，含启动及退出；独立的 CPU 新初态评估另计。",
        table(["环境", "物理 GPU", "转移/秒", "更新/秒", "显存 MiB", "主存 MiB", "训练进程小时"], hardware),
        "## 超时和设备调度的耗时敏感性",
        "预先指定的等时估计采用可恢复训练时钟。下表将已启动任务超时后从上一检查点到中止之间的进程耗时补计在重启后的评估上，"
        "并计入设备拒绝产生的进程耗时。设备闲置等待不占用训练进程。耗时增幅用完整进程时长，含最终评估及诊断。"
        "每个种子的截止步按独立–联合顺序排列。" + hardware_note,
        table(["环境", "计入回滚后的等时回报差", "完整进程耗时增幅", "逐种子截止步"], operational),
        "## 数学边界",
        "固定状态、逐维均值与尺度时，令 R = diag(1 − u²) + uuᵀ，其中 u = 0.8 tanh(Wz+b)。"
        "每个边缘策略保持原样。联合熵相对独立噪声减少 −½ log det R。Price 定理把固定状态的期望 Q 变化写成非对角相关"
        "与对应混合偏导沿协方差路径的积分之和。因此不同任务、不同状态可以需要相反的相关方向。若 Q(a) 可按动作维度相加，"
        "则该状态的期望 Q 完全相同。学习期间的状态分布和较长训练周期仍需实验判断。"
        " [Price 定理原文](https://arxiv.org/abs/1710.03576)",
        "## 归因与范围",
        "共同噪声评估检验训练路径留下的策略差异。训练时的干预同时改变了行为采样、TD 目标与 Actor 更新，这一比较无法区分三个来源。"
        "冻结同一策略、共用基础随机数的切换实验单独检验执行时的相关性。三套实验使用原生任务各自的拓扑和奖励，每个环境单独拟合参数。"
        "六个训练种子、五千步预热后的早期学习窗口限制了对收敛表现和更长时间探索的外推。部署时的 critic 方向检验采用既有权重，"
        "不涉及使用该方向重新训练。",
        "## 复现与交接",
        f"训练代码 {source['code']}，上游 NetCC-RL {rt.REVISION}。"
        "三个任务分别保留队列、模型、原始评估回合、配对差和两种预算的各自截止步。强度评估位于相邻的 three-environment-factor-gate-v1 目录。"
        "工程与协议保存在仓库 main。研究数据、权重和本报告保存在训练主机。"
        " [仓库协议](https://github.com/jodyyyyy/HDEIRL/blob/main/experiments/joint_noise.md)"
    ]
    direction_revision = None
    if (direction / "evidence.json").is_file() and queue.read(direction / "state.json")["status"] == "succeeded":
        evidence = queue.read(direction / "evidence.json")
        direction_spec = queue.read(direction / "protocol.json")
        if direction_spec["source_protocol"] != source["protocol_sha256"]:
            raise ValueError("Interaction direction used a different set of source policies")
        direction_revision = queue.read(direction / "state.json")["attempts"][-1]["code"]
        direction_rows = []
        for name, data in evidence["environments"].items():
            effects = data["effects"]
            direction_rows.append([name, " / ".join(f"{v:g}" for v in data["selected"]),
                                   f"{median(data['derivatives']):.3g}",
                                   interval(effects["full"], "crossed_ci95", 4),
                                   interval(effects["selected"], "crossed_ci95", 4)])
            indexed.append(direction / name / "evidence.json")
            indexed.extend((direction / name).glob("s*/manifest.json"))
            indexed.extend((direction / name).glob("s*/result.json"))
        indexed.extend(direction / f for f in ("protocol.json", "state.json", "evidence.json"))
        position = report.index("## 相关结构、实际动作与状态访问")
        report[position:position] = [
            "## 从原生 critic 估计动作维度的相互作用",
            "这一轮只读取独立训练的原生策略。用 4 个后预热回合估计标准化动作价值的平均非对角 Hessian，"
            "取其最大特征值方向，缩放到最大载荷 0.7。估计方向和选择强度使用互不重叠的回合。"
            "在另外 12 个新初态（631000–631011）上，将同一策略的原生独立噪声与全强度、选定强度比较。"
            "导数为原生独立噪声处、在用于拟合方向的状态上，critic 预测的缩放价值对相关强度的一阶导数，取训练种子中位数。"
            "它与模拟器回报差采用不同单位。“选强度减独立”为预先确定的主检验，区间对训练种子和初态交叉重采样。",
            table(["环境", "选出的强度", "critic 方向导数", "全强度减独立", "选强度减独立"], direction_rows),
            "该方向在三个任务上的新初态检验均通过。" if evidence["all_positive"] else
            "按三个新初态评估区间下界都为正的预设条件，这次替换相关方向的检验未通过。"
        ]
    report_path = training / "REPORT.md"
    report_path.write_text("\n\n".join(report) + "\n")
    indexed.extend([training / "coverage.json", training / "operational-time.json", report_path])
    indexed.extend(path for path in (training / "rehome_swing.py", holdout / "prefetch.py") if path.is_file())
    shared = Path(os.path.commonpath([str(p.resolve().parent) for p in indexed]))
    rt.write_json(training / "HANDOFF.json", dict(created=rt.now(), reporter=rt.command("git", "rev-parse", "HEAD"),
                  training_revision=source["code"], training_protocol=source["protocol_sha256"],
                  interaction_revision=direction_revision, report_script_sha256=digest_file(Path(__file__)),
                  holdout_protocol=rt.digest(gate_spec), netcc_revision=rt.REVISION,
                  base=str(shared), files={str(p.resolve().relative_to(shared)): digest_file(p) for p in indexed}))
    print(report_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=rt.RUNS / "three-environment-joint-noise-v1")
    parser.add_argument("--holdout", type=Path, default=rt.RUNS / "three-environment-factor-gate-v1")
    parser.add_argument("--direction", type=Path, default=rt.RUNS / "three-environment-interaction-direction-v1")
    args = parser.parse_args()
    run(args.training.resolve(), args.holdout.resolve(), args.direction.resolve())


if __name__ == "__main__":
    main()
