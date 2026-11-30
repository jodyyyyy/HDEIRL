from hdeirl import runtime as rt, score


def test_negative_interval_decision_can_be_persisted(tmp_path):
    estimate = score.paired([-2., -3., -1.])
    gate = estimate["ci95"][0] > 0 and estimate["wins"] >= 2
    rt.write_json(tmp_path / "evidence.json", {"gate": gate, "effect": estimate})
    assert score.read(tmp_path / "evidence.json")["gate"] is False


def test_wall_comparison_uses_only_completed_evaluations(tmp_path):
    methods = ["independent", "pairs"]
    spec = dict(name="clock-test", methods=methods, seeds=[0, 1], steps=600, warmup=150)
    rt.write_json(tmp_path / "protocol.json", spec)
    jobs = []
    for seed in spec["seeds"]:
        for m in methods:
            run = tmp_path / f"{m}-{seed}"
            run.mkdir()
            extra = int(m == "pairs")
            jobs.append(dict(id=run.name, method=m, seed=seed, result=run.name,
                             status="succeeded", attempts=[{"wall_seconds": 15}]))
            rt.write_json(run / "manifest.json", dict(status="succeeded", hdeirl_commit="abc",
                          config_sha256=rt.digest({**spec, "method": m, "seed": seed})))
            rt.write_json(run / "summary.json", dict(method=m, seed=seed, steps=600,
                          updates=451, wall_seconds=12 + extra, steps_per_second=50,
                          updates_per_second=38, peak_cuda_bytes=0, peak_host_rss_KiB=100,
                          evaluations=[dict(step=300, elapsed=5, episode_return=10 + seed),
                                       dict(step=600, elapsed=10 + extra, episode_return=20 + extra + seed)]))
    rt.write_json(tmp_path / "queue.json", dict(status="succeeded", jobs=jobs,
                  protocol_sha256=rt.digest(spec), code="abc", created="start", updated="end"))
    result = score.summarize(tmp_path)["arms"]["pairs"]
    assert result["equal_steps"]["differences"] == [1, 1]
    assert result["equal_time"]["differences"] == [-10, -10]
    assert result["equal_time_steps"] == [300, 300]
