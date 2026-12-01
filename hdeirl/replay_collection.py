"""Fit a behavior-noise correlation from recent changes of the native policy location."""

import torch
from torch import nn


def shrunk_correlation(changes, shrinkage):
    if not 0 <= shrinkage < 1:
        raise ValueError("Correlation strength must lie in [0, 1)")
    centered = changes.double() - changes.double().mean(0)
    norm = torch.linalg.vector_norm(centered, dim=0)
    # The threshold is in bounded action units per observed interval.
    active = norm > 1e-6 * len(changes) ** .5
    columns = torch.where(active, centered / norm.clamp_min(1e-12), 0.)
    correlation = shrinkage * (columns.T @ columns)
    correlation.fill_diagonal_(1.)
    return correlation


class ReplayCollection(nn.Module):
    def __init__(self, action_dim, settings, device):
        super().__init__()
        self.settings = settings
        self.register_buffer("chol", torch.eye(action_dim, device=device))

    @torch.no_grad()
    def refresh(self, agent, episodes, step):
        from netcc_rl.algorithms.proposed.utils.math import affine_action

        model, cfg = agent.model, agent.cfg
        spec = self.settings
        recent = episodes[-spec["recent_episodes"]:]
        if not recent:
            raise ValueError("A complete past replay episode is required")
        offsets = torch.tensor(spec["observation_offsets"])
        # Never cross an episode boundary when comparing two locations.
        pairs = torch.cat([torch.stack((ep["obs"][offsets], ep["obs"][offsets + spec["lag"]]), 1)
                           for ep in recent])
        nodes, z = model.encode_actor_features(pairs.flatten(0, 1).to(agent.device))
        mu = model._pi(z, node_states=nodes).chunk(2, -1)[0]
        locations = affine_action(mu.tanh(), cfg.gaussian_action_low, cfg.gaussian_action_high)
        left, right = locations.reshape(len(pairs), 2, cfg.action_dim).unbind(1)
        correlation = shrunk_correlation(right - left, spec["strength"])
        self.chol.copy_(torch.linalg.cholesky(correlation))
        off = correlation - torch.eye(cfg.action_dim, device=correlation.device)
        rms = (off.square().sum() / (cfg.action_dim * (cfg.action_dim - 1))).sqrt()
        return dict(step=step, samples=len(pairs), rms_correlation=float(rms),
                    entropy_cost_nats=float(-self.chol.diag().log().sum()))

    @torch.no_grad()
    def act(self, agent, observation):
        model = agent.model
        nodes, z = model.encode_actor_features(observation.to(agent.device).unsqueeze(0))
        mean, raw = model._pi(z, node_states=nodes).chunk(2, -1)
        eps = torch.randn_like(mean)
        action, _ = model._squashed_gaussian(mean, model.policy_log_std(raw), eps @ self.chol.T)
        return action[0].cpu()
