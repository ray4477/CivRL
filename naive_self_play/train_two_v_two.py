"""
Shared-parameter 2v2 self-play training.

One PPO model with shared weights controls all four units (both teams).
Each unit's turn produces a standard (obs, action, reward, done) tuple
that feeds into the same model update — no multi-agent framework needed.

Usage:
    # Start fresh
    python train_two_v_two.py --fresh

    # Bootstrap from the single-agent model (recommended first run)
    python train_two_v_two.py --from-single

    # Continue existing 2v2 model
    python train_two_v_two.py

    # Specify timesteps
    python train_two_v_two.py --timesteps 1000000
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from two_v_two_env import TwoVTwoCivEnv

parser = argparse.ArgumentParser(description="Shared-parameter 2v2 self-play training")
parser.add_argument("--fresh", action="store_true", help="Start from scratch")
parser.add_argument("--from-single", action="store_true",
                    help="Bootstrap from single-agent model weights")
parser.add_argument("--timesteps", type=int, default=500_000)
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_2V2 = os.path.join(HERE, "civ_2v2_model")
MODEL_SINGLE = os.path.join(HERE, "..", "single_agent", "civ_warrior_model")

env = TwoVTwoCivEnv(render_mode=None, size=5)
eval_env = TwoVTwoCivEnv(render_mode=None, size=5)


def fresh_model(env):
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        n_steps=4096,
        ent_coef=0.02,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs=dict(net_arch=[256, 256]),
    )


if args.fresh:
    print("Starting fresh 2v2 training...")
    model = fresh_model(env)

elif args.from_single:
    print(f"Bootstrapping from single-agent model: {MODEL_SINGLE}")
    # Observation/action spaces are identical, so weights transfer directly.
    model = PPO.load(MODEL_SINGLE, env=env)
    print("Single-agent weights loaded.")

else:
    try:
        print("Loading existing 2v2 model for continued training...")
        model = PPO.load(MODEL_2V2, env=env)
        print("Loaded!")
    except FileNotFoundError:
        try:
            print("No 2v2 model found. Bootstrapping from single-agent model...")
            model = PPO.load(MODEL_SINGLE, env=env)
            print("Single-agent weights loaded as starting point.")
        except FileNotFoundError:
            print("No existing model found. Starting fresh...")
            model = fresh_model(env)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=os.path.join(HERE, "best_model_2v2"),
    log_path=os.path.join(HERE, "logs_2v2"),
    eval_freq=10_000,
    n_eval_episodes=10,
    deterministic=True,
    render=False,
)

print(f"\nTraining 2v2 for {args.timesteps:,} timesteps...")
model.learn(total_timesteps=args.timesteps, callback=eval_callback)
model.save(MODEL_2V2)
print(f"Model saved → {MODEL_2V2}.zip")

input("\nPress Enter to watch a 2v2 episode...")

env_viz = TwoVTwoCivEnv(render_mode="human", size=5)
obs, _ = env_viz.reset()
for _ in range(400):
    action, _ = model.predict(obs)
    obs, _, done, truncated, _ = env_viz.step(action)
    if done or truncated:
        break
env_viz.close()
