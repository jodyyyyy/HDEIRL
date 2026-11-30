"""Paired native and calibrated residual comparisons on fresh training seeds."""

import contextlib
import json
from statistics import mean, median

from . import queue, runtime as rt
from .feedback import PhaseFeature
from .feedback_stages import avg_return, cpu_config, fixed, trial
from .score import paired, summarize


def neural_protocol(stage, inputs, spec):
    arm = "E8" if stage == "confirm" else "E0"
    methods = (["independent", "feedback_iid", "feedback_shared"] if arm == "E8" else
               ["independent", "feedback_" + inputs["candidate"]])
    warmup, every, steps = spec["confirm_warmup"], spec["eval_every"], spec["confirm_steps"]
    scheduled = {2 * spec["pairs"] * 150, warmup // every * every, steps}
    scheduled.update(range((warmup // every + 1) * every, steps + 1, every))
    settings = {k: spec[k] for k in ("pairs", "perturbation", "action_noise", "learning_rate",
                                    "max_gain_step", "gain_limit", "residual_fraction")}
    return dict(name=f"calibrated-{arm.lower()}-v2", arm=arm, methods=methods,
                seeds=spec["confirm_seeds"], warmup=warmup, steps=steps, batch_size=spec["batch_size"],
                eval_every=every, evaluation_steps=sorted(scheduled), eval_seed=spec["confirm_eval_seed"],
                eval_episodes=spec["confirm_eval_episodes"], checkpoint_every=spec["checkpoint_every"],
                feedback={**settings, "feature": inputs["feature"]}, time_limit_seconds=1800)


def neural_stage(stage, inputs, spec, directory, gpus):
    from netcc_rl.environments import make_env

    setting = neural_protocol(stage, inputs, spec)
    root = directory / "queue"
    state_path = root / "queue.json"
    saved = queue.read(state_path) if state_path.exists() else None
    if saved is None or saved["status"] != "succeeded":
        queue.run(root, setting, gpus or [None], saved is not None)
    elif saved["protocol_sha256"] != rt.digest(setting):
        raise ValueError("Completed queue differs from the confirmation protocol")
    score = summarize(root)
    rt.write_json(root / "scoreboard.json", score)
    jobs = queue.read(root / "queue.json")["jobs"]
    seeds = setting["seeds"]
    resets = list(range(setting["eval_seed"], setting["eval_seed"] + setting["eval_episodes"]))
    methods = [m for m in setting["methods"] if m != "independent"]
    cfg = cpu_config()
    controls = {}
    with contextlib.closing(make_env(cfg)) as env:
        feature = PhaseFeature.from_config(cfg, inputs["feature"])
        for job in jobs:
            if job["method"] == "independent":
                continue
            j = job
            summary = json.loads((root / j["result"] / "summary.json").read_text())
            g = summary["calibration"]["gain"]
            def ablations():
                return dict(gain=g, gain_only=avg_return(fixed(env, feature, g, resets, spec["action_noise"])),
                            zero_residual=avg_return(fixed(env, feature, g, resets, 0, 1 - spec["residual_fraction"])))
            controls[j["method"], j["seed"]] = trial(directory, "ablate-" + j["id"],
                dict(queue_commit=score["code"], feature=inputs["feature"], seed=j["seed"], gain=g,
                     resets=resets, action_noise=spec["action_noise"], residual_fraction=spec["residual_fraction"]),
                ablations)
    comparison = {}
    for m in methods:
        returns = score["arms"][m]["final_returns"]
        group = [controls[m, seed] for seed in seeds]
        gain_only = [row["gain_only"] for row in group]
        comparison[m] = dict(gains=[row["gain"] for row in group], gain_only=gain_only,
                             mean_gain_only=mean(gain_only),
                             residual_minus_gain=paired([a - b for a,b in zip(returns, gain_only)]),
                             residual_minus_zeroed=paired([a - r["zero_residual"] for a,r in zip(returns, group)]))
    candidate = "feedback_" + inputs["candidate"]
    primary = score["arms"][candidate]
    gate = (primary["equal_steps"]["ci95"][0] > 0 and primary["equal_time"]["ci95"][0] > 0 and
            comparison[candidate]["residual_minus_gain"]["ci95"][0] > 0 and
            median(primary["paired_wall_ratios"]) <= 1 + spec["max_slowdown"])
    result = dict(arm=setting["arm"], candidate=candidate, transfer_gate=gate,
                  score=score, ablations=comparison)
    if len(methods) == 2:
        shared, iid = (score["arms"][m] for m in ("feedback_shared", "feedback_iid"))
        for budget in ("final_returns", "equal_time_returns"):
            result["shared_minus_iid_" + budget] = paired([a - b for a,b in zip(shared[budget], iid[budget])])
    if stage == "transfer":
        result["conclusion"] = ("E0 retained the whole-policy gain including its residual contribution."
                                if gate else "The E8 promotion did not meet all gates on E0.")
    return result
