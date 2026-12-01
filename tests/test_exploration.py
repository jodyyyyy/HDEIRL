import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hdeirl import runtime
from hdeirl.exploration import PairNoise, PhaseNoise, nearest_pairs, sample_policy


@pytest.fixture(params=("pairs", "phase"))
def case(request):
    torch.manual_seed(23)
    torch.set_num_threads(1)
    phase = torch.tensor([0.1, 1.2, 2.5, -0.4, 3.0], dtype=torch.double)
    nodes = torch.stack((phase.sin(), phase.cos()), -1)
    transform = PairNoise([1, 3, 0, 4, 2]) if request.param == "pairs" else PhaseNoise(range(5))
    return transform.double(), nodes


def test_covariance_logdet_and_empirical_moments(case):
    transform, nodes = case
    eye = torch.eye(5, dtype=torch.double)
    rows, log_det = transform(eye, nodes)
    covariance = rows.T @ rows
    torch.testing.assert_close(covariance.diag(), torch.ones_like(covariance.diag()))
    assert torch.linalg.eigvalsh(covariance).min() > 0
    assert (covariance - eye).abs().max() > .1
    torch.testing.assert_close(log_det.squeeze(), torch.linalg.slogdet(rows).logabsdet)
    sample, _ = transform(torch.randn(80000, 5, dtype=torch.double), nodes)
    torch.testing.assert_close(sample.mean(0), torch.zeros(5, dtype=torch.double), atol=.014, rtol=0)
    torch.testing.assert_close(torch.cov(sample.T), covariance, atol=.022, rtol=0)


class Head(nn.Module):
    def forward(self, z, *, node_states):
        return z


def test_density_matches_dense_reference_and_gradients(case):
    runtime.use_reference()
    from netcc_rl.algorithms.proposed.models.world_model import WorldModel

    transform, nodes = case
    cfg = SimpleNamespace(action_dim=5, gaussian_action_low=-2., gaussian_action_high=4.)
    model = SimpleNamespace(cfg=cfg, _pi=Head(), policy_log_std=lambda x: x)
    model._pi.exploration = transform
    model._squashed_gaussian = lambda *args: WorldModel._squashed_gaussian(model, *args)
    logits = (.2 * torch.randn(2, 3, 10, dtype=torch.double)).requires_grad_()
    eps = torch.randn_like(logits[..., :5])
    action, info = sample_policy(model, logits, noise=eps, node_states=nodes)
    mean, log_std = logits.chunk(2, -1)
    rows, _ = transform(torch.eye(5, dtype=torch.double), nodes)
    matrix = log_std.exp().unsqueeze(-1) * rows.T
    x = mean + (matrix @ eps.unsqueeze(-1)).squeeze(-1)
    reference = torch.distributions.MultivariateNormal(mean, covariance_matrix=matrix @ matrix.mT)
    expected = reference.log_prob(x) - (math.log(3.) + torch.log1p(-x.tanh().square())).sum(-1)
    torch.testing.assert_close(action, 1 + 3 * x.tanh())
    torch.testing.assert_close(info["scaled_entropy"].squeeze(-1), -expected / 5)
    variables = (logits, *transform.parameters())
    actual_grad = torch.autograd.grad(info["entropy"].sum(), variables, retain_graph=True)
    dense_grad = torch.autograd.grad(-expected.sum(), variables)
    for actual, dense in zip(actual_grad, dense_grad):
        torch.testing.assert_close(actual, dense, rtol=1e-8, atol=1e-8)
    extreme = torch.cat((logits[..., :5].detach() + 100, logits[..., 5:].detach() - 10), -1)
    at_boundary, boundary_info = sample_policy(model, extreme, noise=eps, node_states=nodes)
    assert torch.isfinite(boundary_info["entropy"]).all()
    assert at_boundary.min() >= -2 and at_boundary.max() <= 4


def test_zero_phase_direction_and_odd_driver_pairing():
    nodes = torch.tensor([[0., 1.], [0., 1.]])
    eps = torch.tensor([[1., 2.]])
    residual, logdet = PhaseNoise([0, 1])(eps, nodes)
    torch.testing.assert_close(residual, eps)
    assert logdet.item() == 0
    order = nearest_pairs([[0, 1, 0], [1, 0, 1], [0, 1, 0]], [0, 2, 1])
    assert order == [0, 2, 1]
    single, _ = PairNoise([0])(eps[:, :1], None)
    torch.testing.assert_close(single, eps[:, :1])


def test_latent_factor_marginals_density_entropy_and_gradients():
    from hdeirl.exploration import LatentFactorNoise
    runtime.use_reference()
    from netcc_rl.algorithms.proposed.models.world_model import WorldModel

    torch.manual_seed(14)
    transform = LatentFactorNoise(10, 5).double()
    with torch.no_grad():
        transform.weight.normal_(0, .3)
        transform.bias.copy_(torch.tensor([-.7, .5, -.2, .4, .8]))
    logits = torch.randn(2, 3, 10, dtype=torch.double, requires_grad=True)
    eps = torch.randn_like(logits[..., :5]); u = transform.loadings(logits)
    R = torch.diag_embed(1-u.square()) + u.unsqueeze(-1) * u.unsqueeze(-2)
    torch.testing.assert_close(R.diagonal(dim1=-2,dim2=-1), torch.ones_like(u))
    assert torch.linalg.eigvalsh(R).min() >= .36 - 1e-12
    obs = logits[0,0].detach()
    sample,_ = transform(torch.randn(48000,5,dtype=torch.double), obs)
    torch.testing.assert_close(torch.cov(sample.T),R[0,0],atol=.024,rtol=0)
    torch.testing.assert_close(sample.mean(0),torch.zeros(5,dtype=torch.double),atol=.017,rtol=0)
    cfg = SimpleNamespace(action_dim=5,gaussian_action_low=-1.,gaussian_action_high=1.)
    model = SimpleNamespace(cfg=cfg,_pi=Head(),policy_log_std=lambda raw:raw)
    model._pi.exploration = transform
    model._squashed_gaussian = lambda *args: WorldModel._squashed_gaussian(model,*args)
    a,info = sample_policy(model, logits, noise=eps, node_states=None)
    mu, log_std = logits.chunk(2,-1)
    perturbed,logdet = transform(eps,logits)
    pre = mu+log_std.exp()*perturbed
    dense = torch.distributions.MultivariateNormal(mu,covariance_matrix=R*log_std.exp().unsqueeze(-1)*log_std.exp().unsqueeze(-2))
    entropy = -dense.log_prob(pre) + torch.log1p(-pre.tanh().square()).sum(-1)
    torch.testing.assert_close(a,pre.tanh())
    torch.testing.assert_close(2*logdet.squeeze(-1),torch.linalg.slogdet(R).logabsdet)
    torch.testing.assert_close(info['entropy'].squeeze(-1),entropy)
    variables=(logits,*transform.parameters())
    analytic=torch.autograd.grad(info['entropy'].sum(),variables,retain_graph=True)
    for x,y in zip(analytic,torch.autograd.grad(entropy.sum(),variables)):
        torch.testing.assert_close(x,y,rtol=1e-7,atol=1e-7)
    with torch.no_grad():
        transform.weight.zero_(); transform.bias.zero_()
        pure,det=transform(eps,logits)
        torch.testing.assert_close(pure,eps,rtol=0,atol=0)
        assert torch.count_nonzero(det)==0
        transform.bias.fill_(1e3)
        extremes,det=transform(eps,logits)
        assert extremes.isfinite().all() and det.isfinite().all()


def test_strength_interpolates_correlations_and_recovers_native_draws():
    from hdeirl.exploration import LatentFactorNoise
    from hdeirl.factor_gate import select_strength

    factor = LatentFactorNoise(3, 4).double()
    with torch.no_grad():
        factor.bias.copy_(torch.tensor([0.8, -0.3, 0.2, -1.0]))
    z, eye = torch.zeros(3, dtype=torch.double), torch.eye(4, dtype=torch.double)
    full, _ = factor(eye, z)
    for strength in (0.0, 0.25, 0.5, 1.0):
        factor.strength = strength
        draws, logdet = factor(eye, z)
        covariance = (1 - strength) * eye + strength * (full.T @ full)
        torch.testing.assert_close(draws.T @ draws, covariance)
        torch.testing.assert_close(2 * logdet.squeeze(), torch.linalg.slogdet(covariance).logabsdet)
        if strength == 0.0:
            assert torch.equal(eye, draws)
    assert select_strength({0.25: [2.0, 2.0], 1.0: [2.0, 2.0]}) == 0.25
    assert select_strength({0.5: [4.0, 3.0], 1.0: [9.0, -1.0]}) == 0.5
    assert select_strength({0.0: [0.0, 0.0], 1.0: [-3.0, 1.0]}) == 0.0
