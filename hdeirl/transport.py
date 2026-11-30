"""QFlex-inspired behavior control using the E8 Gaussian, world model and critics."""

import math

import torch
from torch import nn

from netcc_rl.algorithms.proposed import NetCCAgent
from netcc_rl.algorithms.proposed.utils.math import two_hot_inv


class TransportAgent(NetCCAgent):
    """Fit a velocity field to bounded action-gradient targets on real replay states."""

    def __init__(self, cfg, transport):
        super().__init__(cfg)
        self.transport = transport
        self.field = nn.Sequential(
            nn.Linear(cfg.latent_dim + cfg.action_dim + 1, 64), nn.SiLU(),
            nn.Linear(64, cfg.action_dim),
        ).to(self.device)
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)
        self.field_optim = torch.optim.Adam(self.field.parameters(), lr=cfg.lr)
        self.gradient_updates = 0

    def velocity(self, z, action, t):
        return self.field(torch.cat((z, action, t), -1))

    @torch.no_grad()
    def act(self, obs, *args, return_cpu=True, **kwargs):
        action = super().act(obs, *args, return_cpu=False, **kwargs)
        z = self.model.encode(obs.to(self.device).reshape(-1, obs.shape[-1]), None)
        x = action.reshape(-1, action.shape[-1])
        count = self.transport["euler_steps"]
        for j in range(count):
            t = x.new_full((*x.shape[:-1], 1), j / count)
            x = (x + self.velocity(z, x, t) / count).clamp(-1, 1)
        result = x.reshape_as(action)
        return result.cpu() if return_cpu else result

    def _update(self, obs, action, reward, terminated, task=None, model_valid_mask=None):
        metrics = super()._update(obs, action, reward, terminated, task, model_valid_mask)
        self.gradient_updates += 1
        if self.gradient_updates % self.transport["every_updates"] == 0:
            # Every selected start has a real t=0 -> t=1 transition, including tails.
            with torch.no_grad():
                nodes, z = self.model.encode_actor_features(obs[1, :self.transport["batch"]])
                source, _ = self.model.pi(z, node_states=nodes)
            target = source
            for _ in range(self.transport["gradient_steps"]):
                x = target.detach().requires_grad_(True)
                logits = self.model.Q(z, x, None, return_type="all", target=True)[:2]
                value = two_hot_inv(logits, self.cfg).amin(0)
                grad, = torch.autograd.grad(value.sum(), x)
                step = (2 * math.sqrt(x.shape[-1]) / grad.norm(dim=-1, keepdim=True)
                        .clamp_min(1e-6)).clamp_max(self.transport["step_size"])
                target = (x.detach() + step * grad).clamp(-1, 1)
            t = torch.rand_like(source[..., :1])
            velocity = self.velocity(z, torch.lerp(source, target, t), t)
            loss = (velocity - (target - source)).square().mean()
            self.field_optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.field.parameters(), self.cfg.grad_clip_norm,
                                           error_if_nonfinite=True)
            self.field_optim.step()
            metrics["flow_matching_loss"] = loss.detach()
        return metrics
