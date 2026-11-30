"""Compare trusted local E8 checkpoints across an interruption at an episode boundary."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDictBase


def exact(left, right, path="state"):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True, msg=path)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, (Mapping, TensorDictBase)):
        assert set(left.keys()) == set(right.keys()), path
        for key in left.keys():
            exact(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            exact(a, b, f"{path}[{i}]")
    else:
        assert left == right, path


def compare(uninterrupted, resumed):
    a, b = [torch.load(p / "last.pt", weights_only=False, map_location="cpu")
            for p in (uninterrupted, resumed)]
    for key in ("identity", "step", "updates", "training", "rng", "episodes", "collection"):
        exact(a[key], b[key], key)
    if "calibration" in a or "calibration" in b:
        exact(a["calibration"], b["calibration"], "calibration")
    for state in (a, b):
        for row in state["evaluations"]:
            row.pop("elapsed")
    exact(a["evaluations"], b["evaluations"], "evaluations")
    return a["step"], a["updates"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("uninterrupted", type=Path)
    p.add_argument("resumed", type=Path)
    args = p.parse_args()
    print("Exact state agreement at steps, updates =", compare(args.uninterrupted, args.resumed))
