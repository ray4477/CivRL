import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from rl_gym import CivCombatEnv # Import your class

# Parse command line arguments
parser = argparse.ArgumentParser(description='Train RL agent for Civ combat')
parser.add_argument('--fresh', action='store_true', 
                   help='Start training from scratch (ignore existing weights)')
parser.add_argument('--timesteps', type=int, default=100000,
                   help='Number of training timesteps (default: 100000)')
args = parser.parse_args()

# 1. Create the environments
# Use render_mode=None during training to make it 100x faster!
env = CivCombatEnv(render_mode=None, size=5)
eval_env = CivCombatEnv(render_mode=None, size=5)

# 2. Initialize or load the Agent
if args.fresh:
    print("Starting fresh training...")
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1,
        learning_rate=0.0003,      # Slower but more stable learning
        n_steps=4096,              # More data before updating (better for complex env)
        ent_coef=0.02,             # Higher entropy for better exploration
        gamma=0.99,                # Discount factor (care about future rewards)
        gae_lambda=0.95,           # GAE parameter for better advantage estimation
        clip_range=0.2,            # PPO clipping parameter
        policy_kwargs=dict(net_arch=[256, 256]) # Larger network for complex patterns
    )
else:
    try:
        print("Loading existing model for continued training...")
        model = PPO.load("civ_warrior_model", env=env)
        print("Successfully loaded existing model!")
    except FileNotFoundError:
        print("No existing model found, starting fresh...")
        model = PPO(
            "MlpPolicy", 
            env, 
            verbose=1,
            learning_rate=0.0003,
            n_steps=4096,
            ent_coef=0.02,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=dict(net_arch=[256, 256])
        )

# 3. Setup evaluation callback
eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./best_model",
    log_path="./logs/",
    eval_freq=10000,              # Evaluate every 10k steps
    n_eval_episodes=10,          # Test 10 episodes for evaluation
    deterministic=True,          # Use best actions during evaluation
    render=False
)

# 4. Train for specified timesteps
print(f"Training started for {args.timesteps} timesteps...")
model.learn(total_timesteps=args.timesteps, callback=eval_callback)

# 4. Save the "brain"
model.save("civ_warrior_model")

# wait for user input
input("Press Enter to continue...")

# 5. Watch the trained agent play
env = CivCombatEnv(render_mode="human", size=5)
obs, _ = env.reset()
for _ in range(50):
    action, _ = model.predict(obs) # Use the "brain" instead of random
    obs, reward, done, _, _ = env.step(action)
    if done: break