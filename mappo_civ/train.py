"""
MAPPO training entry point.

Reads config.yaml, builds the env / networks / buffer, then runs the
collect → GAE → update loop until total_timesteps is reached.

Usage:
    uv run python train.py                   # use config.yaml defaults
    uv run python train.py --config config.yaml
    uv run python train.py --resume          # load latest checkpoint
"""

import argparse
import os
import time

import torch
import yaml

from civ_marl_env import CivMARLEnv
from networks import ActorNet, CriticNet
from buffer import RolloutBuffer
from trainer import MAPPOTrainer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--resume", action="store_true", help="Load latest checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sc  = cfg["scenario"]
    tr  = cfg["training"]
    net = cfg["network"]
    log = cfg["logging"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Environment ───────────────────────────────────────────────────────────
    env = CivMARLEnv(
        team_a=sc["team_a"],
        team_b=sc["team_b"],
        map_size=sc["map_size"],
        max_steps=sc["max_steps"],
        render_mode=None,
    )
    # Derive dims from the env so config changes propagate automatically
    obs_dim    = env.observation_space.shape[0]   # 11 (10 base + unit_type_norm)
    global_dim = env.global_state_dim              # 6*n_units + n_units
    n_units    = env.n_units

    print(f"Scenario: {sc['team_a']} vs {sc['team_b']}  |  "
          f"obs_dim={obs_dim}  global_dim={global_dim}  n_units={n_units}")

    # ── Networks ──────────────────────────────────────────────────────────────
    actor  = ActorNet(obs_dim=obs_dim, action_dim=env.action_space.n, hidden=net["actor_hidden"]).to(device)
    critic = CriticNet(global_state_dim=global_dim, hidden=net["critic_hidden"]).to(device)

    trainer = MAPPOTrainer(
        actor=actor, critic=critic,
        lr=tr["learning_rate"],
        n_epochs=tr["n_epochs"],
        batch_size=tr["batch_size"],
        clip_range=tr["clip_range"],
        ent_coef=tr["ent_coef"],
        vf_coef=tr["vf_coef"],
        max_grad_norm=tr["max_grad_norm"],
        device=device,
    )

    ckpt_dir = os.path.join(HERE, log["model_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")

    if args.resume and os.path.exists(latest_ckpt):
        trainer.load(latest_ckpt)

    # ── Buffer ────────────────────────────────────────────────────────────────
    buffer = RolloutBuffer(
        n_steps=tr["n_steps"],
        obs_dim=obs_dim,
        global_dim=global_dim,
        device=device,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    total_timesteps = tr["total_timesteps"]
    gamma      = tr["gamma"]
    gae_lambda = tr["gae_lambda"]

    timestep = 0
    episode  = 0
    ep_rewards = []
    ep_reward  = 0.0
    last_log_ep   = 0
    last_save_ts  = 0
    t_start = time.time()

    obs, info = env.reset()
    global_state = info["global_state"]

    print(f"\nTraining started — {total_timesteps:,} timesteps\n")

    while timestep < total_timesteps:
        # ── Collect n_steps of experience ────────────────────────────────────
        buffer.reset()

        for _ in range(tr["n_steps"]):
            with torch.no_grad():
                obs_t   = torch.from_numpy(obs).unsqueeze(0).to(device)
                gs_t    = torch.from_numpy(global_state).unsqueeze(0).to(device)
                dist    = actor(obs_t)
                action  = dist.sample()
                log_prob = dist.log_prob(action)
                value   = critic(gs_t)

            next_obs, reward, terminated, truncated, info = env.step(action.item())
            next_gs = info["global_state"]
            done = terminated or truncated

            buffer.add(
                obs, global_state,
                action.item(), log_prob.item(),
                reward, done, value.item(),
            )

            ep_reward += reward
            timestep  += 1

            if done:
                episode += 1
                ep_rewards.append(ep_reward)
                ep_reward = 0.0
                obs, info = env.reset()
                global_state = info["global_state"]
            else:
                obs = next_obs
                global_state = next_gs

        # ── GAE with final bootstrap value ───────────────────────────────────
        with torch.no_grad():
            gs_t = torch.from_numpy(global_state).unsqueeze(0).to(device)
            last_val = critic(gs_t).item()

        buffer.compute_gae(last_val, gamma, gae_lambda)

        # ── PPO update ───────────────────────────────────────────────────────
        losses = trainer.update(buffer)

        # ── Logging ──────────────────────────────────────────────────────────
        if episode - last_log_ep >= log["log_interval"] and ep_rewards:
            recent = ep_rewards[-log["log_interval"]:]
            elapsed = time.time() - t_start
            fps = timestep / elapsed
            print(
                f"[{timestep:>8,}] ep={episode:5d}  "
                f"rew={sum(recent)/len(recent):+6.2f}  "
                f"actor={losses['actor_loss']:.4f}  "
                f"critic={losses['critic_loss']:.4f}  "
                f"entropy={losses['entropy']:.3f}  "
                f"fps={fps:.0f}"
            )
            last_log_ep = episode

        # ── Checkpoint ───────────────────────────────────────────────────────
        if timestep - last_save_ts >= log["save_interval"]:
            trainer.save(latest_ckpt)
            trainer.save(os.path.join(ckpt_dir, f"ckpt_{timestep:08d}.pt"))
            last_save_ts = timestep

    trainer.save(latest_ckpt)
    trainer.save(os.path.join(ckpt_dir, "final.pt"))
    print(f"\nTraining complete. Model saved to {ckpt_dir}/")

    env.close()


if __name__ == "__main__":
    main()
