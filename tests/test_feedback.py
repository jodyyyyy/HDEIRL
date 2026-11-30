from types import SimpleNamespace

import torch

from hdeirl.feedback import GainSearch, PhaseFeature, residual_policy
from hdeirl.feedback_loop import read, PROTOCOL


def test_phase_feature_is_rotation_invariant_and_respects_driver_order():
    theta = torch.tensor([[0.3, 1.2, -0.4], [0.8, -0.1, 2.1]], dtype=torch.float64)
    for weights in (None, torch.tensor([[.5, .5, 0.], [0., .5, .5]], dtype=theta.dtype)):
        f = PhaseFeature([2, 0], weights)
        torch.testing.assert_close(f.observed(theta), f.observed(theta + 1.7))
        assert f.observed(theta).abs().max() <= 1
        torch.testing.assert_close(f.observed(torch.zeros_like(theta)), torch.zeros(2, 2, dtype=theta.dtype))


def test_gain_search_pairs_share_environment_and_action_innovations_after_resume():
    spec = read(PROTOCOL)
    feature = PhaseFeature(range(12))
    for method in ("shared", "iid"):
        search = GainSearch(spec, method, 52, feature)
        seed = search.begin(0)
        plus, noise = search.gains.clone(), search.noise.clone()
        search.finish(0, 100)
        other = GainSearch(spec, method, 52, feature)
        other.load_state_dict(search.state_dict())
        assert seed == other.begin(1)
        torch.testing.assert_close(plus, -other.gains)
        torch.testing.assert_close(noise, other.noise)
        if method == "shared":
            assert plus.unique().numel() == 1
        other.finish(1, 55)
        assert abs(other.gain) <= spec["max_gain_step"]


def test_residual_transform_includes_log_determinant():
    class Model:
        def pi(self, z, *args, **kwargs):
            return z, {"mean": z, "entropy": z[..., :1] * 0}
    m = Model()
    m._pi = SimpleNamespace(feedback_gain=torch.tensor(1.0), feedback_feature=lambda x: x, residual_fraction=.2)
    z = torch.tensor([[.3, -.1]])
    nodes = torch.tensor([[.4, -.5]])
    action, info = residual_policy(m, z, node_states=nodes)
    torch.testing.assert_close(action, .8 * nodes.tanh() + .2 * z)
    torch.testing.assert_close(info["scaled_entropy"], torch.tensor([[.2]]).log())
