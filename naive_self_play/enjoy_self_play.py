"""
Naive self-play: watch the trained single-agent model play against itself.

Both players use the same pre-trained PPO model. Each step, the current
player's observation (already flipped to their perspective by the env) is
passed to model.predict() to get an action.

Usage:
    python enjoy_self_play.py [--episodes N] [--model PATH]
"""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))

from stable_baselines3 import PPO
from self_play_env import SelfPlayCivEnv

parser = argparse.ArgumentParser(description="Naive self-play: model vs model")
parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to watch")
parser.add_argument("--model", type=str,
                    default=os.path.join(os.path.dirname(__file__),
                                         '..', 'single_agent', 'civ_warrior_model'),
                    help="Path to the trained SB3 model (without .zip)")
parser.add_argument("--delay", type=float, default=0.1,
                    help="Seconds to wait between steps (default 0.1)")
args = parser.parse_args()

# Load the shared model
print(f"Loading model from: {args.model}")
model = PPO.load(args.model)
print("Model loaded.")

env = SelfPlayCivEnv(render_mode="human", size=5)

wins = [0, 0]
draws = 0

for episode in range(args.episodes):
    obs, info = env.reset()
    total_reward = [0.0, 0.0]
    print(f"\n{'='*40}")
    print(f"Episode {episode + 1} / {args.episodes}")
    print(f"{'='*40}")

    for _ in range(200):
        current_player = env.current_player

        # Both players share the same model; obs is already from current
        # player's perspective (relative positions + their own HP first).
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward[current_player] += reward

        time.sleep(args.delay)

        if terminated or truncated:
            if terminated:
                # The player who just acted won (they killed the opponent)
                winner = current_player
                wins[winner] += 1
                print(f"Result: P{winner+1} wins! "
                      f"(P1 reward: {total_reward[0]:.1f}, P2 reward: {total_reward[1]:.1f})")
            else:
                draws += 1
                print(f"Result: Draw (step limit reached). "
                      f"P1 HP: {int(env.hp[0])}, P2 HP: {int(env.hp[1])}")
            time.sleep(1.5)
            break

print(f"\n{'='*40}")
print(f"Final record over {args.episodes} episodes:")
print(f"  P1 wins: {wins[0]}")
print(f"  P2 wins: {wins[1]}")
print(f"  Draws:   {draws}")
print(f"{'='*40}")

env.close()
