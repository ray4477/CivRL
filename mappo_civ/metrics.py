"""
Training metrics — accumulated during the training loop and persisted to disk.
"""

import os
import pickle
from dataclasses import dataclass, field


@dataclass
class TrainingMetrics:
    # Per-episode records (one entry per completed episode)
    timesteps:       list[int]   = field(default_factory=list)  # timestep at episode end
    ep_lengths:      list[int]   = field(default_factory=list)
    ep_reward_a:     list[float] = field(default_factory=list)  # team A reward sum
    ep_reward_b:     list[float] = field(default_factory=list)  # team B reward sum
    winners:         list[int]   = field(default_factory=list)  # 0=A, 1=B, -1=draw

    # Per-update records (one entry per PPO update cycle)
    update_timesteps: list[int]   = field(default_factory=list)
    actor_loss_a:     list[float] = field(default_factory=list)
    critic_loss_a:    list[float] = field(default_factory=list)
    entropy_a:        list[float] = field(default_factory=list)
    actor_loss_b:     list[float] = field(default_factory=list)
    critic_loss_b:    list[float] = field(default_factory=list)
    entropy_b:        list[float] = field(default_factory=list)

    def record_episode(self, timestep: int, length: int,
                       reward_a: float, reward_b: float, winner: int):
        self.timesteps.append(timestep)
        self.ep_lengths.append(length)
        self.ep_reward_a.append(reward_a)
        self.ep_reward_b.append(reward_b)
        self.winners.append(winner)

    def record_update(self, timestep: int, losses_a: dict, losses_b: dict):
        self.update_timesteps.append(timestep)
        self.actor_loss_a.append(losses_a["actor_loss"])
        self.critic_loss_a.append(losses_a["critic_loss"])
        self.entropy_a.append(losses_a["entropy"])
        self.actor_loss_b.append(losses_b["actor_loss"])
        self.critic_loss_b.append(losses_b["critic_loss"])
        self.entropy_b.append(losses_b["entropy"])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "TrainingMetrics":
        with open(path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def load_or_new(path: str) -> "TrainingMetrics":
        if os.path.exists(path):
            return TrainingMetrics.load(path)
        return TrainingMetrics()
