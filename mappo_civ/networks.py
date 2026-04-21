"""
Actor and Critic networks for MAPPO.

Actor  — takes local obs  (10 floats)      → action distribution
Critic — takes global state (5*n floats)   → scalar value estimate

Both use orthogonal weight initialisation and Tanh activations, which is
standard practice for PPO-family algorithms.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def _build_mlp(in_dim: int, out_dim: int, hidden: list[int], out_gain: float = 1.0) -> nn.Sequential:
    layers = []
    prev = in_dim
    for h in hidden:
        linear = nn.Linear(prev, h)
        nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        prev = h
    out = nn.Linear(prev, out_dim)
    nn.init.orthogonal_(out.weight, gain=out_gain)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class ActorNet(nn.Module):
    """
    Decentralised actor: local obs (10 floats) → Categorical distribution over 13 actions.
    Identical input/output to the single-agent PPO policy so weights can be transferred.
    """

    def __init__(self, obs_dim: int = 35, action_dim: int = 10, hidden: list[int] = None):
        super().__init__()
        hidden = hidden or [256, 256]
        # Small output gain → near-uniform initial distribution (better exploration)
        self.net = _build_mlp(obs_dim, action_dim, hidden, out_gain=0.01)

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(obs))

    def get_log_prob_entropy(self, obs: torch.Tensor, actions: torch.Tensor):
        dist = self(obs)
        return dist.log_prob(actions), dist.entropy()


class CriticNet(nn.Module):
    """
    Centralised critic: global state (5*n_units floats) → scalar value V(s).
    Only used during training; never deployed at execution time.
    """

    def __init__(self, global_state_dim: int, hidden: list[int] = None):
        super().__init__()
        hidden = hidden or [256, 256]
        self.net = _build_mlp(global_state_dim, 1, hidden, out_gain=1.0)

    def forward(self, global_state: torch.Tensor) -> torch.Tensor:
        return self.net(global_state).squeeze(-1)
