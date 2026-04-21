"""
MAPPO gradient update step.

Given a filled RolloutBuffer, runs n_epochs of minibatch PPO updates.

The ONLY structural difference from single-agent PPO:
  - actor loss uses log_prob(local_obs, action)   ← unchanged
  - critic loss uses V(global_state)               ← global state instead of local obs

Everything else (clipped surrogate, entropy bonus, grad clipping) is identical.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks import ActorNet, CriticNet
from buffer import RolloutBuffer


class MAPPOTrainer:
    def __init__(
        self,
        actor: ActorNet,
        critic: CriticNet,
        lr: float = 3e-4,
        n_epochs: int = 10,
        batch_size: int = 256,
        clip_range: float = 0.2,
        ent_coef: float = 0.02,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: torch.device = torch.device("cpu"),
    ):
        self.actor = actor
        self.critic = critic
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.device = device

        # Separate optimisers let us tune actor/critic lr independently if needed
        self.actor_opt  = torch.optim.Adam(actor.parameters(),  lr=lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)

    def update(self, buffer: RolloutBuffer) -> dict:
        """
        Run n_epochs PPO updates over the buffer. Returns a dict of mean losses.
        """
        actor_losses, critic_losses, entropies = [], [], []

        for _ in range(self.n_epochs):
            for batch in buffer.get_batches(self.batch_size):
                obs, global_states, actions, old_log_probs, advantages, returns = batch

                # ── Actor loss (PPO clipped surrogate) ────────────────────────
                log_probs, entropy = self.actor.get_log_prob_entropy(obs, actions)
                ratio = torch.exp(log_probs - old_log_probs)

                pg_loss = torch.max(
                    -advantages * ratio,
                    -advantages * ratio.clamp(1.0 - self.clip_range, 1.0 + self.clip_range),
                ).mean()

                entropy_loss = -entropy.mean()
                actor_total  = pg_loss + self.ent_coef * entropy_loss

                self.actor_opt.zero_grad()
                actor_total.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                # ── Critic loss (MSE on global-state value vs GAE returns) ────
                values      = self.critic(global_states)
                critic_loss = F.mse_loss(values, returns)

                self.critic_opt.zero_grad()
                (self.vf_coef * critic_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                actor_losses.append(pg_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(-entropy_loss.item())

        return {
            "actor_loss":  sum(actor_losses)  / len(actor_losses),
            "critic_loss": sum(critic_losses) / len(critic_losses),
            "entropy":     sum(entropies)     / len(entropies),
        }

    def save(self, path: str):
        torch.save({
            "actor":  self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)
        print(f"Saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        try:
            self.actor.load_state_dict(ckpt["actor"])
            self.critic.load_state_dict(ckpt["critic"])
            print(f"Loaded ← {path}")
        except RuntimeError as e:
            raise RuntimeError(
                f"Architecture mismatch loading '{path}'.\n"
                f"This usually means obs_dim or action_dim changed since the checkpoint was saved.\n"
                f"Delete the checkpoint and retrain from scratch.\n"
                f"Original error: {e}"
            ) from None
