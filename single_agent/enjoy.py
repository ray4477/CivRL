import gymnasium as gym
import sys
import time
# Keep the compatibility shim
gym.__version__ = "0.29.1"
sys.modules["gym"] = gym

from stable_baselines3 import PPO
from rl_gym import CivCombatEnv

# 1. Initialize the environment in "human" mode
env = CivCombatEnv(render_mode="human", size=5)

# 2. Load the trained brain
model = PPO.load("civ_warrior_model")

# 3. Run multiple games (episodes)
for episode in range(5):
    obs, info = env.reset()
    # done = False
    score = 0
    
    print(f"Starting Episode {episode + 1}")
    
    for _ in range(100):
        # Use the model to predict the best action based on current observation
        # deterministic=True ensures the agent picks the best move, not a random one
        action, _states = model.predict(obs, deterministic=True)
        
        obs, reward, terminated, truncated, info = env.step(action)
        score += reward
        
        # Slow down the simulation so you can actually see the movement
        time.sleep(0.05) 
        
        if terminated or truncated:
            print(f"Episode Finished. Total Reward: {score:.2f}")
            done = True
            time.sleep(1) # Pause before the next game
            break

env.close()