"""Invertible noise transforms in standard-normal coordinates."""

import math
from types import MethodType

import torch
from torch import nn


class PairNoise(nn.Module):
    """One trainable correlation per disjoint pair, with unit marginal variances."""

    def __init__(self, order):
        super().__init__()
        order = torch.as_tensor(order, dtype=torch.long)
        if sorted(order.tolist()) != list(range(len(order))):
            raise ValueError("Pair order must be a permutation of the action indices")
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort())
        self.raw = nn.Parameter(torch.full((len(order) // 2,), math.atanh(0.25 / 0.8)))

    def forward(self, eps, nodes):
        ordered = eps.index_select(-1, self.order)
        pairs = ordered[..., :2 * self.raw.numel()].unflatten(-1, (self.raw.numel(), 2))
        first, second = pairs.unbind(-1)
        rho = 0.8 * self.raw.tanh()
        log_scale = 0.5 * torch.log1p(-rho.square())
        coupled = torch.stack((first, rho * first + log_scale.exp() * second), -1).flatten(-2)
        result = torch.cat((coupled, ordered[..., 2 * self.raw.numel():]), -1)
        return result.index_select(-1, self.inverse), log_scale.sum()


class PhaseNoise(nn.Module):
    """One centered collective mode aligned with the local synchronization direction."""

    def __init__(self, drivers):
        super().__init__()
        self.register_buffer("drivers", torch.as_tensor(drivers, dtype=torch.long))
        self.raw_gain = nn.Parameter(torch.zeros(()))

    def forward(self, eps, nodes):
        sine, cosine = nodes.unbind(-1)
        direction = sine.mean(-1, keepdim=True) * cosine - cosine.mean(-1, keepdim=True) * sine
        direction = direction.index_select(-1, self.drivers)
        v = direction / direction.norm(dim=-1, keepdim=True).clamp_min(0.1)
        norm_sq = v.square().sum(-1, keepdim=True)
        gain = 3 * self.raw_gain.sigmoid()
        log_scale = 0.5 * torch.log1p((2 * gain + gain.square() * norm_sq) * v.square())
        residual = (eps + gain * v * (eps * v).sum(-1, keepdim=True)) * (-log_scale).exp()
        log_det = torch.log1p(gain * norm_sq) - log_scale.sum(-1, keepdim=True)
        return residual, log_det


class LatentFactorNoise(nn.Module):
    """One latent-conditioned factor with unit marginal variance in every action."""

    def __init__(self, latent_dim, action_dim, initial_loading=0.35):
        super().__init__()
        self.limit = 0.8
        self.strength = 1.0
        self.weight = nn.Parameter(torch.zeros(action_dim, latent_dim))
        self.bias = nn.Parameter(torch.full((action_dim,), math.atanh(initial_loading / self.limit)))

    def loadings(self, z):
        return self.limit * nn.functional.linear(z.detach(), self.weight, self.bias).tanh()

    def forward(self, eps, z):
        u = self.loadings(z)
        if self.strength != 1.0:
            u = math.sqrt(self.strength) * u
        return self.transform(eps, u)

    @staticmethod
    def transform(eps, u):
        diagonal = 1 - u.square()
        scale = diagonal.sqrt()
        w = u / scale
        norm_sq = w.square().sum(-1, keepdim=True)
        # A rank-one square root uses exactly the same D base draws as the control.
        projection = (w * eps).sum(-1, keepdim=True) / (1 + (1 + norm_sq).sqrt())
        residual = scale * (eps + w * projection)
        log_det = 0.5 * (torch.log1p(-u.square()).sum(-1, keepdim=True) + torch.log1p(norm_sq))
        return residual, log_det


@torch.no_grad()
def factor_diagnostics(model, observations, seed):
    nodes, z = model.encode_actor_features(observations)
    transform = model._pi.exploration
    u = transform.loadings(z)
    squared = u.square()
    cross = (squared.sum(-1).square() - squared.square().sum(-1)).clamp_min(0)
    denom = max(1, u.shape[-1] * (u.shape[-1] - 1))
    mean, raw = model._pi(z, node_states=nodes).chunk(2, -1)
    log_std = model.policy_log_std(raw)
    generator = torch.Generator(device=z.device).manual_seed(seed)
    eps = torch.randn(16, *mean.shape, device=z.device, dtype=z.dtype, generator=generator)
    eta, log_det = transform(eps, z)
    native, _ = model._squashed_gaussian(mean, log_std, eps)
    joint, _ = model._squashed_gaussian(mean, log_std, eta)
    return dict(rms_offdiagonal=float((cross.mean() / denom).sqrt()),
                mean_signed_offdiagonal=float((u.sum(-1).square() - squared.sum(-1)).mean() / denom),
                mean_marginal_std=float(log_std.exp().mean()), mean_entropy_cost_nats=float(-log_det.mean()),
                paired_action_rms=float((joint - native).square().mean().sqrt()),
                joint_saturation=float((joint.abs() >= .99).float().mean()), observations=observations.shape[0])


def nearest_pairs(adjacency, drivers):
    """Greedily match actuators by graph distance, tie-breaking in driver order."""
    import numpy as np
    from scipy.sparse.csgraph import shortest_path

    distance = shortest_path(np.asarray(adjacency), directed=False, unweighted=True)
    remaining = set(range(len(drivers)))
    order = []
    for _, i, j in sorted((distance[drivers[i], drivers[j]], i, j)
                          for i in remaining for j in remaining if i < j):
        if i in remaining and j in remaining:
            order.extend((i, j))
            remaining.difference_update((i, j))
    return order + sorted(remaining)


def sample_policy(model, z, task=None, *, noise=None, generator=None, node_states=None):
    if task is not None:
        raise ValueError("The E8 policy accepts one task")
    mean, raw = model._pi(z, node_states=node_states).chunk(2, dim=-1)
    log_std = model.policy_log_std(raw)
    if noise is None:
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    elif noise.shape != mean.shape or not torch.isfinite(noise).all():
        raise ValueError("Expected finite action-shaped Gaussian noise")
    eps = noise.to(mean)
    transform = model._pi.exploration
    residual, log_det = transform(eps, z if isinstance(transform, LatentFactorNoise) else node_states)
    # The reference density already includes the scale and tanh/affine Jacobians.
    action, info = model._squashed_gaussian(mean, log_std, residual)
    correction = 0.5 * (residual.square() - eps.square()).sum(-1, keepdim=True) - log_det
    info["entropy"] = info["entropy"] - correction
    info["scaled_entropy"] = info["entropy"] / mean.shape[-1]
    return action, info


def attach_noise(agent, method):
    if agent.cfg.compile or agent.cfg.learner_cuda_graphs:
        raise ValueError("This integration is validated for the eager E8 path")
    if method == "latent_factor":
        module = LatentFactorNoise(agent.cfg.latent_dim, agent.cfg.action_dim)
    elif method in ("pairs", "phase"):
        from netcc_rl.algorithms.proposed.models.node_features import fixed_driver_nodes, prior_adjacency
        drivers = fixed_driver_nodes(agent.cfg)
        module = (PairNoise(nearest_pairs(prior_adjacency(agent.cfg).numpy(), drivers))
                  if method == "pairs" else PhaseNoise(drivers))
    else:
        raise ValueError(f"Unknown noise transform {method!r}")
    agent.model._pi.add_module("exploration", module.to(agent.device))
    agent.pi_optim.add_param_group({"params": module.parameters()})
    agent.model.pi = MethodType(sample_policy, agent.model)
