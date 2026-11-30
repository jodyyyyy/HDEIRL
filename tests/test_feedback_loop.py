import json

import pytest

from hdeirl.feedback_loop import PROTOCOL, decide, read, run


def test_feedback_resumes_and_revises_without_rerunning_evidence(tmp_path):
    spec = read(PROTOCOL)
    calls = []
    def backend(stage, inputs, spec, directory):
        calls.append(stage)
        if stage == "audit":
            return {"synchronization_drop": 18, "cost_increase": 3}
        if stage == "probe":
            return {"features": {"global": {"lower": 10}, "local": {"lower": 1}}}
        if stage == "pilot" and calls.count(stage) == 1:
            raise RuntimeError("interrupted")
        if stage in ("pilot", "alternate"):
            lower = 0 if stage == "pilot" else 9
            return {"arms": {"shared": {"vs_zero": {"mean": 12, "ci95": [lower, 15]}}}}
        if stage == "confirm":
            return {"transfer_gate": False}
        return {"conclusion": "standalone check complete"}
    with pytest.raises(RuntimeError, match="interrupted"):
        run(tmp_path, spec, backend)
    assert read(tmp_path / "state.json")["stage"] == "pilot"
    state = run(tmp_path, spec, backend)
    assert state["status"] == "succeeded"
    assert calls == ["audit", "probe", "pilot", "pilot", "alternate", "confirm", "validate"]
    assert run(tmp_path, spec, backend) == state
    assert state["history"][3]["inputs"] == {"feature": "local"}
    with pytest.raises(ValueError):
        run(tmp_path, {**spec, "pairs": 99}, backend)


def test_negative_stop_and_positive_transfer():
    spec = read(PROTOCOL)
    result = {"arms": {"iid": {"vs_zero": {"mean": 1, "ci95": [-1, 3]}}}}
    assert decide("alternate", result, {"feature": "local"}, spec)[0] == "done"
    assert decide("confirm", {"transfer_gate": True}, {"feature": "global"}, spec)[0] == "transfer"
