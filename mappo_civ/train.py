"""
MAPPO training entry point — adversarial two-team setup.

Each team has its own actor + critic + trainer + rollout buffer.
Rewards are already from the acting team's perspective (env convention),
so no sign-flip is needed.  The two teams train independently against
each other via self-play.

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
from metrics import TrainingMetrics

HERE = os.path.dirname(os.path.abspath(__file__))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_ckpt(path: str, trainer_a: MAPPOTrainer, trainer_b: MAPPOTrainer):
    torch.save({
        "actor_a":  trainer_a.actor.state_dict(),
        "critic_a": trainer_a.critic.state_dict(),
        "actor_b":  trainer_b.actor.state_dict(),
        "critic_b": trainer_b.critic.state_dict(),
    }, path)
    print(f"Saved → {path}")


def load_ckpt(path: str, trainer_a: MAPPOTrainer, trainer_b: MAPPOTrainer, device):
    ckpt = torch.load(path, map_location=device)
    trainer_a.actor.load_state_dict(ckpt["actor_a"])
    trainer_a.critic.load_state_dict(ckpt["critic_a"])
    trainer_b.actor.load_state_dict(ckpt["actor_b"])
    trainer_b.critic.load_state_dict(ckpt["critic_b"])
    print(f"Loaded ← {path}")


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
    obs_dim    = env.observation_space.shape[0]
    global_dim = env.global_state_dim
    n_units    = env.n_units
    action_dim = env.action_space.n

    print(f"Scenario: {sc['team_a']} vs {sc['team_b']}  |  "
          f"obs_dim={obs_dim}  global_dim={global_dim}  n_units={n_units}")

    # ── Networks — one set per team ───────────────────────────────────────────
    def make_trainer():
        actor  = ActorNet(obs_dim=obs_dim, action_dim=action_dim, hidden=net["actor_hidden"]).to(device)
        critic = CriticNet(global_state_dim=global_dim, hidden=net["critic_hidden"]).to(device)
        return MAPPOTrainer(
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

    trainer_a = make_trainer()
    trainer_b = make_trainer()

    ckpt_dir   = os.path.join(HERE, log["model_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    latest_ckpt = os.path.join(ckpt_dir, "latest.pt")

    if args.resume and os.path.exists(latest_ckpt):
        load_ckpt(latest_ckpt, trainer_a, trainer_b, device)

    # ── Buffers — one per team ────────────────────────────────────────────────
    def make_buffer():
        return RolloutBuffer(n_steps=tr["n_steps"], obs_dim=obs_dim,
                             global_dim=global_dim, device=device)

    buffer_a = make_buffer()
    buffer_b = make_buffer()

    # ── Training loop ─────────────────────────────────────────────────────────
    total_timesteps = tr["total_timesteps"]
    gamma      = tr["gamma"]
    gae_lambda = tr["gae_lambda"]

    metrics_path = os.path.join(ckpt_dir, "metrics.pkl")
    metrics = TrainingMetrics.load_or_new(metrics_path) if args.resume else TrainingMetrics()

    timestep = 0
    episode  = 0
    ep_reward_a  = 0.0
    ep_reward_b  = 0.0
    ep_len       = 0
    wins         = [0, 0]
    last_log_ep  = 0
    last_save_ts = 0
    t_start = time.time()

    obs, info = env.reset()
    global_state = info["global_state"]

    print(f"\nTraining started — {total_timesteps:,} timesteps\n")

    while timestep < total_timesteps:
        buffer_a.reset()
        buffer_b.reset()

        # Bootstrap global states for GAE (updated as each team's buffer fills)
        last_gs = [global_state, global_state]

        # ── Collect until both buffers are full ───────────────────────────────
        while not (buffer_a.full and buffer_b.full):
            team   = info["acting_team"]
            buf    = buffer_a if team == 0 else buffer_b
            actor  = trainer_a.actor  if team == 0 else trainer_b.actor
            critic = trainer_a.critic if team == 0 else trainer_b.critic

            with torch.no_grad():
                obs_t  = torch.from_numpy(obs).unsqueeze(0).to(device)
                gs_t   = torch.from_numpy(global_state).unsqueeze(0).to(device)
                dist   = actor(obs_t)
                action = dist.sample()
                lp     = dist.log_prob(action)
                value  = critic(gs_t)

            next_obs, reward, terminated, truncated, info = env.step(action.item())
            next_gs = info["global_state"]
            done    = terminated or truncated

            if not buf.full:
                buf.add(obs, global_state, action.item(), lp.item(),
                        reward, done, value.item())
                last_gs[team] = next_gs

            if team == 0:
                ep_reward_a += reward
            else:
                ep_reward_b += reward
            ep_len   += 1
            timestep += 1

            if done:
                episode += 1
                winner = info["winner"] if info["winner"] is not None else -1
                if winner >= 0:
                    wins[winner] += 1
                metrics.record_episode(timestep, ep_len, ep_reward_a, ep_reward_b, winner)
                ep_reward_a = ep_reward_b = 0.0
                ep_len = 0
                obs, info = env.reset()
                global_state = info["global_state"]
            else:
                obs = next_obs
                global_state = next_gs

        # ── GAE ───────────────────────────────────────────────────────────────
        with torch.no_grad():
            lv_a = trainer_a.critic(
                torch.from_numpy(last_gs[0]).unsqueeze(0).to(device)).item()
            lv_b = trainer_b.critic(
                torch.from_numpy(last_gs[1]).unsqueeze(0).to(device)).item()

        buffer_a.compute_gae(lv_a, gamma, gae_lambda)
        buffer_b.compute_gae(lv_b, gamma, gae_lambda)

        # ── PPO update ────────────────────────────────────────────────────────
        losses_a = trainer_a.update(buffer_a)
        losses_b = trainer_b.update(buffer_b)
        metrics.record_update(timestep, losses_a, losses_b)

        # ── Logging ───────────────────────────────────────────────────────────
        if episode - last_log_ep >= log["log_interval"] and metrics.ep_reward_a:
            n = log["log_interval"]
            recent_a = metrics.ep_reward_a[-n:]
            recent_b = metrics.ep_reward_b[-n:]
            elapsed  = time.time() - t_start
            fps      = timestep / elapsed
            total_decided = wins[0] + wins[1]
            win_rate_a = wins[0] / total_decided if total_decided else float("nan")
            print(
                f"[{timestep:>8,}] ep={episode:5d}  "
                f"rewA={sum(recent_a)/len(recent_a):+6.2f}  "
                f"rewB={sum(recent_b)/len(recent_b):+6.2f}  "
                f"winA={win_rate_a:.2f}  "
                f"A: actor={losses_a['actor_loss']:.4f} critic={losses_a['critic_loss']:.4f} ent={losses_a['entropy']:.3f}  "
                f"B: actor={losses_b['actor_loss']:.4f} critic={losses_b['critic_loss']:.4f} ent={losses_b['entropy']:.3f}  "
                f"fps={fps:.0f}"
            )
            last_log_ep = episode

        # ── Checkpoint ────────────────────────────────────────────────────────
        if timestep - last_save_ts >= log["save_interval"]:
            save_ckpt(latest_ckpt, trainer_a, trainer_b)
            save_ckpt(os.path.join(ckpt_dir, f"ckpt_{timestep:08d}.pt"), trainer_a, trainer_b)
            metrics.save(metrics_path)
            last_save_ts = timestep

    save_ckpt(latest_ckpt, trainer_a, trainer_b)
    save_ckpt(os.path.join(ckpt_dir, "final.pt"), trainer_a, trainer_b)
    metrics.save(metrics_path)
    print(f"\nTraining complete. Model saved to {ckpt_dir}/")

    env.close()


if __name__ == "__main__":
    main()
