"""Evidence-driven research stages with durable, restartable decisions."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean

from . import runtime as rt


PROTOCOL = rt.ROOT / "experiments/feedback.json"


def read(path):
    return json.loads(path.read_text())


def audit(spec):
    root = rt.ROOT / spec["source_queue"]
    queue = read(root / "queue.json")
    if queue["status"] != "succeeded":
        raise ValueError("Source experiment is incomplete")
    rows = []
    for job in queue["jobs"]:
        if job["method"] != "independent":
            continue
        progress = read(root / job["result"] / "summary.json")["evaluations"]
        record = {"seed": job["seed"]}
        for tag, evaluation in (("initial", progress[0]), ("final", progress[-1])):
            for key in ("return", "synchronization_reward", "control_cost", "mean_squared_action"):
                record[f"{tag}_{key}"] = mean(e[key] for e in evaluation["episodes"])
        rows.append(record)
    return dict(source_commit=queue["code"], seeds=rows,
                return_drop=mean(r["initial_return"] - r["final_return"] for r in rows),
                synchronization_drop=mean(r["initial_synchronization_reward"] - r["final_synchronization_reward"]
                                          for r in rows),
                cost_increase=mean(r["final_control_cost"] - r["initial_control_cost"] for r in rows))


def decide(stage, result, inputs, spec):
    """Return the next question and the evidence supporting the branch."""
    margin = spec["min_return_gain"]
    if stage == "audit":
        focus = "synchronization" if result["synchronization_drop"] > result["cost_increase"] else "cost"
        return "probe", {"focus": focus}, f"The larger contribution to the return change was {focus}."
    if stage == "probe":
        ranking = sorted(result["features"], key=lambda k: result["features"][k]["lower"], reverse=True)
        return "pilot", {"feature": ranking[0], "other": ranking[1]}, "Test the best-supported feedback feature first."
    if stage in ("pilot", "alternate"):
        candidate = max(result["arms"], key=lambda m: result["arms"][m]["vs_zero"]["mean"])
        lower = result["arms"][candidate]["vs_zero"]["ci95"][0]
        if lower > margin:
            return "confirm", {"feature": inputs["feature"], "candidate": candidate}, "Proceed to fresh training seeds and the E8 control."
        if stage == "pilot":
            return "alternate", {"feature": inputs["other"]}, "Revise the observation feature and repeat development."
        return "done", {}, "Both reward-trained feature families missed the development threshold."
    if stage == "confirm":
        if result["transfer_gate"]:
            return "transfer", inputs, "The residual cleared the native and standalone controls. Test E0."
        return "validate", inputs, "Validate the standalone policy and its fixed-gain control on untouched resets."
    if stage in ("validate", "transfer"):
        return "done", {}, result["conclusion"]
    raise ValueError(f"Unknown feedback stage {stage}")


def run(root, spec, backend, *, through=None, first_stage="audit", transition=decide):
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "state.json"
    with (root / ".loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_file.exists():
            state = read(state_file)
            if state["protocol_hash"] != rt.digest(spec) or read(root / "protocol.json") != spec:
                raise ValueError("Continue with the original research protocol")
        else:
            if (root / "protocol.json").exists() and read(root / "protocol.json") != spec:
                raise ValueError("Existing protocol differs")
            rt.write_json(root / "protocol.json", spec)
            state = dict(protocol_hash=rt.digest(spec), created=rt.now(), stage=first_stage, inputs={},
                         status="ready", history=[], attempts={})
            rt.write_json(state_file, state)
        while state["stage"] != "done":
            stage, inputs = state["stage"], state["inputs"]
            directory = root / stage
            directory.mkdir(exist_ok=True)
            result_path = directory / "evidence.json"
            if not result_path.exists():
                attempts = state["attempts"].setdefault(stage, [])
                if len(attempts) >= spec["max_stage_attempts"]:
                    raise RuntimeError(f"Stage {stage} exhausted its launch budget")
                attempt = dict(start=rt.now(), code=rt.command("git", "rev-parse", "HEAD"))
                attempts.append(attempt)
                state.update(status="running", updated=rt.now())
                rt.write_json(state_file, state)
                try:
                    result = backend(stage, inputs, spec, directory)
                    envelope = dict(stage=stage, inputs=inputs, spec_hash=rt.digest(spec),
                                    code=attempt["code"], completed=rt.now(), result=result)
                    rt.write_json(result_path, envelope)
                except BaseException as exc:
                    attempt.update(end=rt.now(), error=repr(exc))
                    state.update(status="failed", updated=rt.now())
                    rt.write_json(state_file, state)
                    raise
            envelope = read(result_path)
            if (envelope["stage"], envelope["inputs"], envelope["spec_hash"]) != (stage, inputs, rt.digest(spec)):
                raise ValueError("Saved stage evidence differs from the active research question")
            next_stage, next_inputs, reason = transition(stage, envelope["result"], inputs, spec)
            state["attempts"][stage][-1]["end"] = envelope["completed"]
            decision = dict(stage=stage, inputs=inputs, next=next_stage, next_inputs=next_inputs,
                            reason=reason, evidence=str(result_path.relative_to(root)), code=envelope["code"])
            state["history"].append(decision)
            state.update(stage=next_stage, inputs=next_inputs, updated=rt.now(),
                         status="succeeded" if next_stage == "done" else "ready")
            rt.write_json(state_file, state)
            print(f"{stage} -> {next_stage}. {reason}", flush=True)
            if through == stage:
                break
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=rt.RUNS / "policy-feedback-v2")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--through", choices=("audit", "probe", "pilot", "alternate", "confirm", "validate", "transfer"))
    parser.add_argument("--gpus", nargs="+", type=int, choices=range(4))
    args = parser.parse_args()
    if args.gpus and len(set(args.gpus)) != len(args.gpus):
        parser.error("Each physical card can occupy one slot")
    def backend(stage, inputs, spec, directory):
        if stage == "audit":
            return audit(spec)
        from .feedback_stages import execute_stage
        return execute_stage(stage, inputs, spec, directory, args.gpus)
    run(args.out.resolve(), read(args.protocol), backend, through=args.through)


if __name__ == "__main__":
    main()
