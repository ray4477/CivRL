"""
Watch a trained 2v2 model play against itself.

Usage:
    python enjoy_two_v_two.py [--episodes N] [--model PATH] [--delay SECS]
"""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))

from stable_baselines3 import PPO
from two_v_two_env import TwoVTwoCivEnv

HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--model", type=str, default=os.path.join(HERE, "civ_2v2_model"))
parser.add_argument("--delay", type=float, default=0.1)
args = parser.parse_args()

print(f"Loading model: {args.model}")
model = PPO.load(args.model)

env = TwoVTwoCivEnv(render_mode="human", size=5)
wins = [0, 0]
draws = 0

for ep in range(args.episodes):
    obs, _ = env.reset()
    team_reward = [0.0, 0.0]
    print(f"\n{'='*45}")
    print(f"Episode {ep + 1} / {args.episodes}")
    print(f"{'='*45}")

    for _ in range(400):
        cu = env.current_unit
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        team_reward[env._team(cu)] += reward
        time.sleep(args.delay)

        if terminated or truncated:
            if terminated:
                winning_team = env._team(cu)   # acting unit's team won
                wins[winning_team] += 1
                print(f"Result: Team {'A' if winning_team == 0 else 'B'} wins! "
                      f"(A reward: {team_reward[0]:.1f}, B reward: {team_reward[1]:.1f})")
            else:
                draws += 1
                a_hp = sum(env.hp[i] for i in range(2) if env.alive[i])
                b_hp = sum(env.hp[i] for i in range(2, 4) if env.alive[i])
                print(f"Result: Draw — Team A HP: {int(a_hp)}, Team B HP: {int(b_hp)}")
            time.sleep(1.5)
            break

print(f"\n{'='*45}")
print(f"Results over {args.episodes} episodes:")
print(f"  Team A wins: {wins[0]}")
print(f"  Team B wins: {wins[1]}")
print(f"  Draws:       {draws}")
print(f"{'='*45}")

env.close()
