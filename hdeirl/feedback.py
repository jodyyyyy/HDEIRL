"""Return-trained phase feedback and a bounded residual policy for Kuramoto."""

import math
from types import MethodType

import numpy as np
import torch
from torch import nn


class PhaseFeature(nn.Module):
    """Signed phase error to the global or neighbor phasor, in actuator order."""

    def __init__(self, drivers, neighbor_weights=None):
        super().__init__()
        self.register_buffer("drivers", torch.as_tensor(drivers, dtype=torch.long))
        self.register_buffer("weights", neighbor_weights)

    @classmethod
    def from_config(cls, cfg, feature):
        from netcc_rl.algorithms.proposed.models.node_features import fixed_driver_nodes, prior_adjacency

        drivers = fixed_driver_nodes(cfg)
        if feature == "global":
            return cls(drivers)
        if feature != "neighbor":
            raise ValueError(f"Unknown feedback feature {feature}")
        rows = prior_adjacency(cfg)[drivers]
        return cls(drivers, rows / rows.sum(-1, keepdim=True).clamp_min(1))

    def forward(self, nodes):
        local = nodes.index_select(-2, self.drivers)
        pooled = nodes.mean(-2, keepdim=True) if self.weights is None else self.weights @ nodes
        cross = pooled[..., 0] * local[..., 1] - pooled[..., 1] * local[..., 0]
        return cross / pooled.norm(dim=-1).clamp_min(0.1)

    def observed(self, obs):
        return self(torch.stack((obs.sin(), obs.cos()), -1))


class GainSearch:
    """Paired black-box updates of a single shared mean coefficient."""

    def __init__(self, spec, method, seed, feature):
        if method not in ("shared", "iid"):
            raise ValueError("Expected shared or iid gain perturbations")
        self.spec, self.method, self.seed, self.feature = spec, method, seed, feature
        self.gain, self.plus_return, self.history = 0.0, None, []

    def begin(self, episode):
        pair, sign_index = divmod(episode, 2)
        keys = np.random.SeedSequence([self.seed, pair, 1931]).generate_state(3)
        sign_rng = np.random.default_rng(int(keys[0]))
        signs = torch.from_numpy(sign_rng.choice([-1., 1.], len(self.feature.drivers)).astype("float32"))
        if self.method == "shared":
            signs = signs[0].expand_as(signs)
        self.multiplier = float(signs[0] if self.method == "shared" else signs.sum())
        self.gains = self.gain + self.spec["perturbation"] * (1 - 2 * sign_index) * signs
        generator = torch.Generator().manual_seed(int(keys[1]))
        self.noise = self.spec["action_noise"] * torch.randn(150, len(signs), generator=generator)
        return int(keys[2])

    def act(self, obs, index):
        return torch.tanh(self.gains * self.feature.observed(obs) + self.noise[index])

    def finish(self, episode, episode_return):
        if episode % 2 == 0:
            self.plus_return = episode_return
            return
        if self.plus_return is None:
            raise ValueError("Missing positive member of antithetic pair")
        difference = self.plus_return - episode_return
        gradient = difference * self.multiplier / (2 * self.spec["perturbation"] * 150)
        step = np.clip(self.spec["learning_rate"] * gradient,
                       -self.spec["max_gain_step"], self.spec["max_gain_step"])
        self.gain = float(np.clip(self.gain + step, -self.spec["gain_limit"], self.spec["gain_limit"]))
        self.history.append(dict(plus=self.plus_return, minus=episode_return, gradient=gradient, gain=self.gain))
        self.plus_return = None

    def state_dict(self):
        return dict(gain=self.gain, plus_return=self.plus_return, history=list(self.history))

    def load_state_dict(self, state):
        self.gain, self.plus_return, self.history = state["gain"], state["plus_return"], list(state["history"])


def residual_policy(model, z, task=None, *, noise=None, generator=None, node_states=None):
    action, info = type(model).pi(model, z, task, noise=noise, generator=generator, node_states=node_states)
    head = model._pi
    base = torch.tanh(head.feedback_gain * head.feedback_feature(node_states))
    b = head.residual_fraction
    info["mean"] = torch.lerp(base, info["mean"], b)
    info["entropy"] = info["entropy"] + action.shape[-1] * math.log(b)
    info["scaled_entropy"] = info["entropy"] / action.shape[-1]
    return torch.lerp(base, action, b), info


def attach_feedback(agent, settings):
    if agent.cfg.compile or agent.cfg.learner_cuda_graphs:
        raise ValueError("Feedback requires the eager policy entry point")
    fraction = settings["residual_fraction"]
    if not 0 < fraction <= 1:
        raise ValueError("Residual fraction must lie in (0, 1]")
    head = agent.model._pi
    head.feedback_feature = PhaseFeature.from_config(agent.cfg, settings["feature"]).to(agent.device)
    head.register_buffer("feedback_gain", torch.zeros((), device=agent.device))
    head.residual_fraction = fraction
    agent.model.pi = MethodType(residual_policy, agent.model)
