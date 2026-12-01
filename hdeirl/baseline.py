"""Train and independently reload the pinned upstream E8 smoke baseline."""

import argparse
import hashlib
import json
import os
import subprocess
import sys

from . import runtime as rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--environment", choices=rt.ENVIRONMENTS, default="kuramoto")
    args = parser.parse_args()
    rt.use_reference()
    with rt.device_slot(args.gpu) as hardware:
        out = rt.new_run(f"upstream-{args.environment}-E8-s{args.seed}")
        print(out, flush=True)
        base = ["--config", str(rt.reference_config(args.environment)), "--device", hardware["device"], "--seed", str(args.seed)]
        train = [sys.executable, "-m", "netcc_rl.train", *base, "--smoke", "--output", str(out / "train")]
        evaluate = [sys.executable, "-m", "netcc_rl.evaluate", *base, "--checkpoint",
                    str(out / "train/final.pt"), "--episodes", "1", "--output", str(out / "reload.json")]
        info = rt.provenance(dict(arm="E8", task=args.environment, seed=args.seed, profile="upstream-smoke",
                                  steps=152, warmup=150, batch_size=8), hardware, [train, evaluate])
        info.update(status="running", directory=str(out))
        rt.write_json(out / "manifest.json", info)
        env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
        try:
            for name, argv in [("train", train), ("evaluate", evaluate)]:
                with (out / f"{name}.log").open("x") as log:
                    subprocess.run(argv, cwd=rt.UPSTREAM, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=600)
            summary = json.loads((out / "train/summary.json").read_text())
            before = json.loads((out / "train/evaluation.json").read_text())["episode_return"]
            after = json.loads((out / "reload.json").read_text())["episode_return"]
            if (summary["steps"], summary["updates"]) != (152, 3) or before != after:
                raise ValueError(f"Upstream accounting or reload mismatch: {before} / {after}")
            info.update(status="succeeded", steps=summary["steps"], updates=summary["updates"],
                        steps_per_second=summary["steps_per_second"],
                        updates_per_second=summary["updates"] / summary["wall_seconds"],
                        evaluation_return=after, resolved_config_sha256=hashlib.sha256(
                            (out / "train/config.yaml").read_bytes()).hexdigest())
        except BaseException as exc:
            info.update(status="failed", error=str(exc))
            raise
        finally:
            info["ended"] = rt.now()
            rt.write_json(out / "manifest.json", info)


if __name__ == "__main__":
    main()
