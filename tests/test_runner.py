import json

import pytest
import torch

from hdeirl import queue, runtime as rt, screen


def test_optimizer_restore_uses_parameter_names():
    layer = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(layer.parameters())
    layer(torch.ones(1, 2)).sum().backward()
    opt.step()
    snapshot = screen.optimizer_snapshot(opt, layer)
    replacement = torch.optim.Adam(reversed(list(layer.parameters())))
    screen.restore_optimizer(replacement, layer, snapshot)
    for p in layer.parameters():
        torch.testing.assert_close(opt.state[p]["exp_avg"], replacement.state[p]["exp_avg"])


def test_failed_queue_stops_and_limits_retries(tmp_path, monkeypatch):
    spec = screen.read_protocol(screen.PROTOCOL)
    spec.update(methods=["independent"], seeds=[0, 1])
    monkeypatch.setattr(queue, "invoke", lambda *args: (42, 0.01))
    for resume in (False, True, True):
        with pytest.raises(RuntimeError):
            queue.run(tmp_path, spec, [None], resume)
    state = queue.read(tmp_path / "queue.json")
    assert state["status"] == "failed"
    assert [len(j["attempts"]) for j in state["jobs"]] == [2, 0]


@pytest.mark.parametrize("environment", rt.ENVIRONMENTS)
def test_unmodified_policy_matches_upstream_training(tmp_path, monkeypatch, environment):
    rt.use_reference()
    from netcc_rl.algorithms.proposed import NetCCAgent
    from netcc_rl.algorithms.proposed.config import load_config
    from netcc_rl.algorithms.proposed.runner import set_seed, train
    from netcc_rl.environments import make_env

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    spec = screen.read_protocol(screen.PROTOCOL)
    spec.update(environment=environment, steps=300, warmup=297, batch_size=8, eval_episodes=1)
    ref = tmp_path / "upstream"
    cfg = load_config(rt.reference_config(environment), ["device=cpu", "compile=false", "learner_cuda_graphs=false",
                                  "steps=300", "warmup_steps=297", "batch_size=8", "seed=17",
                                  "eval_freq=150", "eval_episodes=1", "torch_threads=1", f"work_dir={ref}"])
    set_seed(17, 1)
    env = make_env(cfg)
    try:
        native = train(NetCCAgent(cfg), env, cfg)
    finally:
        env.close()
    out = tmp_path / "screen"
    out.mkdir()
    screen.execute(out, spec, "independent", 17, {"device": "cpu"}, False, None)
    result = json.loads((out / "summary.json").read_text())
    assert (result["steps"], result["updates"]) == (native["steps"], native["updates"])
    with (ref / "metrics.jsonl").open() as stream:
        evaluations = [r["episode_return"] for r in map(json.loads, stream) if r["kind"] == "eval"]
    assert [r["episode_return"] for r in result["evaluations"]] == evaluations
    upstream = torch.load(ref / "final.pt", weights_only=False)["model"]
    experiment = torch.load(out / "last.pt", weights_only=False)["training"]["model"]
    from hdeirl.verify import exact
    exact(upstream, experiment)


def test_parallel_seed_pairs_keep_both_arms_on_the_same_card():
    spec = dict(methods=['independent', 'latent_factor'], seeds=[8, 9, 10, 11], pair_seeds_on_devices=True)
    jobs = queue.make_jobs(spec, [1, 2, 3])
    for i, seed in enumerate(spec['seeds']):
        pair = [j for j in jobs if j['seed'] == seed]
        assert [j['gpu'] for j in pair] == [1 + i % 3] * 2
        assert pair[0]['method'] == spec['methods'][i % 2]
