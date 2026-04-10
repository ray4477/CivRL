from stable_baselines3 import PPO
from rl_gym import CivCombatEnv # Import your class

# 1. Create the environment
# Use render_mode=None during training to make it 100x faster!
env = CivCombatEnv(render_mode=None, size=5)

# 2. Initialize the Agent (PPO is great for hex-grid movement)
model = PPO(
    "MlpPolicy", 
    env, 
    verbose=1,
    learning_rate=0.0005,      # Slightly faster learning
    n_steps=2048,              # Collect more data before updating
    ent_coef=0.05,             # HIGHER entropy coefficient forces more random exploration
    policy_kwargs=dict(net_arch=[128, 128]) # More "neurons" to remember the hex grid
)

# 3. Train for 100,000 steps
print("Training started...")
model.learn(total_timesteps=100000)

# 4. Save the "brain"
model.save("civ_warrior_model")

# 5. Watch the trained agent play
env = CivCombatEnv(render_mode="human", size=5)
obs, _ = env.reset()
for _ in range(50):
    action, _ = model.predict(obs) # Use the "brain" instead of random
    obs, reward, done, _, _ = env.step(action)
    if done: break