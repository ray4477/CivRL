"""
Watch a trained MAPPO model play.

Usage:
    uv run python enjoy.py                         # load checkpoints/latest.pt
    uv run python enjoy.py --model checkpoints/final.pt --episodes 10
    uv run python enjoy.py --config config.yaml --delay 0.2
"""

import argparse
import os
import time

import torch
import yaml

from civ_marl_env import CivMARLEnv
from networks import ActorNet, CriticNet
from trainer import MAPPOTrainer

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--model",    default=os.path.join(HERE, "checkpoints", "latest.pt"))
    parser.add_argument("--episodes", type=int,   default=5)
    parser.add_argument("--delay",    type=float, default=0.1)
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sc  = cfg["scenario"]
    net = cfg["network"]

    device = torch.device("cpu")
    n_units    = sc["team_a"] + sc["team_b"]
    global_dim = 5 * n_units

    actor  = ActorNet(obs_dim=10, action_dim=13, hidden=net["actor_hidden"]).to(device)
    critic = CriticNet(global_state_dim=global_dim, hidden=net["critic_hidden"]).to(device)

    trainer = MAPPOTrainer(actor=actor, critic=critic, device=device)
    trainer.load(args.model)
    actor.eval()

    env = CivMARLEnv(
        team_a=sc["team_a"],
        team_b=sc["team_b"],
        map_size=sc["map_size"],
        max_steps=sc["max_steps"],
        render_mode="human",
    )

    wins = [0, 0]
    draws = 0

    for ep in range(args.episodes):
        obs, info = env.reset()
        team_reward = [0.0, 0.0]
        print(f"\n{'='*50}")
        print(f"Episode {ep + 1} / {args.episodes}  ({sc['team_a']}v{sc['team_b']})")
        print(f"{'='*50}")

        for _ in range(sc["max_steps"]):
            cu = env.current_unit
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
                dist  = actor(obs_t)
                action = dist.probs.argmax(dim=-1) if args.deterministic else dist.sample()

            obs, reward, terminated, truncated, info = env.step(action.item())
            team_reward[env._team(cu)] += reward
            time.sleep(args.delay)

            if terminated or truncated:
                if terminated:
                    winning_team = env._team(cu)
                    wins[winning_team] += 1
                    label = "Team A" if winning_team == 0 else "Team B"
                    print(f"Result: {label} wins! "
                          f"(A: {team_reward[0]:.1f}, B: {team_reward[1]:.1f})")
                else:
                    draws += 1
                    a_hp = sum(env.hp[i] for i in range(env.team_a) if env.alive[i])
                    b_hp = sum(env.hp[i] for i in range(env.team_a, env.n_units) if env.alive[i])
                    print(f"Result: Draw — A HP: {int(a_hp)}, B HP: {int(b_hp)}")
                time.sleep(1.5)
                break

    print(f"\n{'='*50}")
    print(f"Final results over {args.episodes} episodes:")
    print(f"  Team A wins: {wins[0]}")
    print(f"  Team B wins: {wins[1]}")
    print(f"  Draws:       {draws}")
    print(f"{'='*50}")

    env.close()


if __name__ == "__main__":
    main()
