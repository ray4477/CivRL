"""
Rollout buffer with Generalised Advantage Estimation (GAE).

Stores n_steps of (local_obs, global_state, action, log_prob, reward, done, value)
then computes advantages using the MAPPO critic's value estimates on global state.

The key MAPPO difference vs vanilla PPO is entirely here:
    vanilla PPO:  delta_t = r_t + γ V(o_{t+1}) - V(o_t)   ← local obs
    MAPPO:        delta_t = r_t + γ V(s_{t+1}) - V(s_t)   ← global state
"""

import numpy as np
import torch


class RolloutBuffer:
    def __init__(self, n_steps: int, obs_dim: int, global_dim: int, device: torch.device):
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.global_dim = global_dim
        self.device = device
        self._alloc()

    def _alloc(self):
        n = self.n_steps
        self.obs          = np.zeros((n, self.obs_dim),    dtype=np.float32)
        self.global_states= np.zeros((n, self.global_dim), dtype=np.float32)
        self.actions      = np.zeros(n,                    dtype=np.int64)
        self.log_probs    = np.zeros(n,                    dtype=np.float32)
        self.rewards      = np.zeros(n,                    dtype=np.float32)
        self.dones        = np.zeros(n,                    dtype=np.float32)
        self.values       = np.zeros(n,                    dtype=np.float32)
        self.advantages   = np.zeros(n,                    dtype=np.float32)
        self.returns      = np.zeros(n,                    dtype=np.float32)
        self.ptr = 0

    @property
    def full(self) -> bool:
        return self.ptr >= self.n_steps

    def add(self, obs, global_state, action: int, log_prob: float,
            reward: float, done: bool, value: float):
        i = self.ptr
        self.obs[i]           = obs
        self.global_states[i] = global_state
        self.actions[i]       = action
        self.log_probs[i]     = log_prob
        self.rewards[i]       = reward
        self.dones[i]         = float(done)
        self.values[i]        = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, gae_lambda: float):
        """
        Compute GAE advantages and discounted returns in-place.
        last_value: V(s_T) from the critic — bootstrap value for the final step.
        """
        gae = 0.0
        for t in reversed(range(self.n_steps)):
            not_done = 1.0 - self.dones[t]
            next_val = last_value if t == self.n_steps - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * next_val * not_done - self.values[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values

    def reset(self):
        self.ptr = 0

    def get_batches(self, batch_size: int):
        """Yield shuffled minibatches as tensors on self.device."""
        # Normalise advantages across the full buffer (lower variance baselines)
        adv = self.advantages
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        indices = np.random.permutation(self.n_steps)
        for start in range(0, self.n_steps, batch_size):
            idx = indices[start: start + batch_size]
            yield (
                torch.from_numpy(self.obs[idx]).to(self.device),
                torch.from_numpy(self.global_states[idx]).to(self.device),
                torch.from_numpy(self.actions[idx]).to(self.device),
                torch.from_numpy(self.log_probs[idx]).to(self.device),
                torch.from_numpy(adv_norm[idx].astype(np.float32)).to(self.device),
                torch.from_numpy(self.returns[idx]).to(self.device),
            )
