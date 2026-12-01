import json

import torch

from hdeirl import runtime as rt, screen
from hdeirl.replay_collection import shrunk_correlation
from hdeirl.verify import compare, exact


def test_collector_has_unit_margins_signed_correlations_and_independent_static_channels():
    x = torch.tensor([-2., -1., 0., 1., 2.])
    changes = torch.stack((x, -x, x * 0 + 2, 0.1 * x), -1)
    r = shrunk_correlation(changes, 0.25)
    torch.testing.assert_close(r.diag(), torch.ones(4, dtype=torch.double))
    assert r[0, 1] < -0.249 and r[0, 3] > 0.249
    assert torch.count_nonzero(r[2]) == 1
    assert torch.linalg.eigvalsh(r).min() > 0.749999
    torch.testing.assert_close(shrunk_correlation(changes, 0.), torch.eye(4, dtype=torch.double))


def test_zero_strength_matches_native_and_nonzero_can_resume(tmp_path):
    rt.use_reference()
    s = json.loads((rt.ROOT / "experiments/collection_only.json").read_text())
    s.update(environment="swing", steps=450, warmup=299, batch_size=8,
             checkpoint_every=150, eval_episodes=1, evaluation_steps=[300,450], validation={"seed":701000,"episodes":1})
    hw = {"device": "cpu"}
    for name, method, strength, stop in [("native","independent",0.,None), ("identity","replay_collection",0.,None),
                                          ("continuous","replay_collection",.25,None), ("resumed","replay_collection",.25,300)]:
        path = tmp_path / name
        path.mkdir()
        s["replay_collection"]["strength"] = strength
        screen.execute(path, s, method, 27, hw, False, stop)
        if stop:
            screen.execute(path, s, method, 27, hw, True, None)
    load = lambda name: torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=False)
    a, b = load("native"), load("identity")
    for key in ("training", "episodes", "rng", "collection"):
        exact(a[key], b[key], key)
    assert compare(tmp_path / "continuous",tmp_path / "resumed") == (450,152)
    c, d = load("continuous"), load("resumed")
    exact(c["collector"],d["collector"])
    exact(c["collector_fits"],d["collector_fits"])
    assert c["collector_fits"][-1]["rms_correlation"] > 0
