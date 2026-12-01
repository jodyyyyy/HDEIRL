from hdeirl import joint_report, runtime


def test_timeout_cost_begins_after_checkpoint_and_replaced_control_is_archived(tmp_path):
    spec = {"seeds": [11], "methods": ["independent", "latent_factor"]}
    base = {"seed": 11, "id": "base", "method": "independent", "result": "base-a2",
            "attempts": [{"exit_code": 124, "wall_seconds": 5}, {"exit_code": 0, "wall_seconds": 6}]}
    factor = {"seed": 11, "id": "factor", "method": "latent_factor", "result": "factor-a2",
              "attempts": [{"exit_code": 0, "wall_seconds": 9}, {"exit_code": 0, "wall_seconds": 10}]}
    for job, times in ((base, [1, 3, 6]), (factor, [1, 5, 7])):
        run = tmp_path / job["result"]
        run.mkdir()
        rows = [dict(step=i, elapsed=v, episode_return=i) for i, v in enumerate(times)]
        runtime.write_json(run / "summary.json", dict(evaluations=rows))
    runtime.write_json(tmp_path / "base-resume1.json", dict(saved_step=1, saved_elapsed=3))
    result = joint_report.charged_time(tmp_path, spec, [base, factor])
    assert result["cutoff_steps"] == [[1, 2]]
    assert result["equal_time"]["mean"] == 1
    assert result["worker_ratios"] == [10 / 11]


def test_retry_recognizes_original_card_and_preserves_checkpoint_cost(tmp_path):
    from hdeirl.recover_joint import check_failure

    (tmp_path / "first.log").write_text("RuntimeError: GPU 0 is busy\n")
    job = dict(id="s14-independent", gpu=3, attempts=[
        dict(exit_code=1, command=["python", "--gpu", "0"], log="first.log")
    ])
    check_failure(tmp_path, job)
    directory = tmp_path / "attempt"
    directory.mkdir()
    (directory / "last.pt").touch()
    runtime.write_json(directory / "progress.json", dict(step=900, elapsed=7.0))
    job["attempts"] = [dict(exit_code=124, dir="attempt", wall_seconds=12.0)]
    check_failure(tmp_path, job)
    runtime.write_json(directory / "progress.json", dict(step=1800, elapsed=15.0))
    check_failure(tmp_path, job)
    import json
    marker = json.loads((tmp_path / "s14-independent-resume1.json").read_text())
    assert (marker["saved_step"], marker["saved_elapsed"], marker["attempt_worker_seconds"]) == (900, 7.0, 12.0)
