import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
from terrain import MapManager
class CivCombatEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 15}

    def __init__(self, render_mode=None, size=5):
        super().__init__()
        self.size = size
        self.render_mode = render_mode
        
        # Action Space: 0-5 Move, 6-11 Attack, 12 Wait
        self.action_space = spaces.Discrete(13)
        
        # Observation: [Rel_Q, Rel_R, Agent_HP, Enemy_HP, 6 surrounding terrain types]
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32
        )

        # Pygame Setup
        self.screen_size = 600
        self.hex_radius = 30
        self.window = None
        self.clock = None
        
        # Terrain System
        self.terrain = MapManager(size)

    def _get_dist(self, p1, p2):
        return (abs(p1[0] - p2[0]) + 
                abs(p1[0] + p1[1] - p2[0] - p2[1]) + 
                abs(p1[1] - p2[1])) / 2

    def _get_obs(self):
        rel_q = (self.enemy_pos[0] - self.agent_pos[0]) / (self.size * 2)
        rel_r = (self.enemy_pos[1] - self.agent_pos[1]) / (self.size * 2)
        
        # Get terrain for 6 surrounding hexes
        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        terrain_obs = []
        for direction in directions:
            check_pos = self.agent_pos + np.array(direction)
            # Normalize terrain: FLAT=0 -> -0.5, HILL=1 -> 0, MOUNTAIN=2 -> 0.5
            terrain_val = (self.terrain.get_terrain(check_pos) - 1) / 2.0
            # Mark mountains as impassable with extreme value
            if not self.terrain.is_passable(check_pos):
                terrain_val = 1.0
            terrain_obs.append(terrain_val)
        
        return np.array([rel_q, rel_r, self.agent_hp/100.0, self.enemy_hp/100.0] + terrain_obs, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Random spawning logic using the correct generator method
        def get_random_hex():
            while True:
                q = self.np_random.integers(-self.size, self.size + 1)
                r = self.np_random.integers(-self.size, self.size + 1)
                if abs(q + r) <= self.size and self.terrain.is_passable([q, r]):
                    return np.array([q, r])

        self.agent_pos = get_random_hex()
        self.enemy_pos = get_random_hex()
        while np.array_equal(self.agent_pos, self.enemy_pos):
            self.enemy_pos = get_random_hex()

        self.agent_hp = 100.0
        self.enemy_hp = 100.0
        
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        reward = -0.01 
        old_dist = self._get_dist(self.agent_pos, self.enemy_pos)
        
        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        dir_names = ["+Q", "+Q -R", "-R", "-Q", "-Q +R", "+R"]

        # 1. Handle Movement (Actions 0-5)
        if 0 <= action <= 5:
            move = np.array(directions[action])
            new_pos = self.agent_pos + move
            if abs(new_pos[0] + new_pos[1]) <= self.size and max(abs(new_pos)) <= self.size and self.terrain.is_passable(new_pos):
                self.agent_pos = new_pos
                print(f"Turn {self.current_step}: MOVED {dir_names[action]} to {self.agent_pos}")
            else:
                print(f"Turn {self.current_step}: ATTEMPTED INVALID MOVE {dir_names[action]} (blocked by terrain)")
                reward -= 0.3

        # 2. Handle Attack (Actions 6-11)
        elif 6 <= action <= 11:
            target_hex = self.agent_pos + np.array(directions[action-6])
            if np.array_equal(target_hex, self.enemy_pos):
                # Apply terrain defensive bonus
                defense_mult = self.terrain.get_combat_multiplier(self.enemy_pos)
                dmg = 30 * math.exp(0.04 * 0) * self.np_random.uniform(0.8, 1.2) * defense_mult
                self.enemy_hp -= dmg
                reward += (dmg / 5.0)
                terrain_info = f" (defended by terrain)" if defense_mult < 1.0 else ""
                print(f"Turn {self.current_step}: ATTACKED Enemy! Dealt {int(dmg)} damage{terrain_info}. (Enemy HP: {int(self.enemy_hp)})")
            else:
                print(f"Turn {self.current_step}: ATTACKED EMPTY HEX at {target_hex}")
                # penalize attacking empty hex
                reward -= 1.0
        # 3. Handle Wait (Action 12)
        elif action == 12:
            print(f"Turn {self.current_step}: WAITED/FORTIFIED")

        # 3. Distance-based Reward Shaping
        new_dist = self._get_dist(self.agent_pos, self.enemy_pos)
        if new_dist < old_dist:
            reward += 0.1
        elif new_dist > old_dist:
            reward -= 0.1

        # 4. End Conditions
        terminated = self.enemy_hp <= 0
        truncated = self.current_step >= 100
        
        if terminated:
            reward += 10.0

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), float(reward), terminated, truncated, {}

    def _hex_to_pixel(self, q, r):
        x = self.hex_radius * (3/2 * q)
        y = self.hex_radius * (math.sqrt(3)/2 * q + math.sqrt(3) * r)
        return int(x + self.screen_size/2), int(y + self.screen_size/2)

    def render(self):
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.screen_size, self.screen_size))
        canvas.fill((30, 30, 30))

        # Draw Grid & Units
        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    center = self._hex_to_pixel(q, r)
                    # Get terrain color
                    terrain_type = self.terrain.get_terrain([q, r])
                    color = self.terrain.get_color(terrain_type)
                    
                    if np.array_equal([q, r], self.agent_pos): color = (50, 50, 255)
                    if np.array_equal([q, r], self.enemy_pos): color = (255, 50, 50)
                    
                    pts = []
                    for i in range(6):
                        angle = math.pi / 180 * (60 * i)
                        pts.append((center[0] + self.hex_radius * math.cos(angle),
                                    center[1] + self.hex_radius * math.sin(angle)))
                    pygame.draw.polygon(canvas, color, pts)
                    pygame.draw.polygon(canvas, (0, 0, 0), pts, 1)

        # --- Draw Health Bars & Labels ---
                bar_width = 40
                bar_height = 5
                
                for pos, hp, is_agent in [(self.agent_pos, self.agent_hp, True), 
                                        (self.enemy_pos, self.enemy_hp, False)]:
                    
                    center = self._hex_to_pixel(pos[0], pos[1])
                    # Positioning bar above the hex
                    bar_x = center[0] - bar_width // 2
                    bar_y = center[1] - self.hex_radius - 10
                    
                    # 1. Draw Background (Red)
                    pygame.draw.rect(canvas, (200, 0, 0), (bar_x, bar_y, bar_width, bar_height))
                    
                    # 2. Draw Foreground (Green)
                    current_hp_width = int(bar_width * (max(0, hp) / 100))
                    pygame.draw.rect(canvas, (0, 255, 0), (bar_x, bar_y, current_hp_width, bar_height))

                # 3. Draw Summary Text at the Top
                font = pygame.font.SysFont("Arial", 18, bold=True)
                text_surface = font.render(
                    f"Agent HP: {int(self.agent_hp)} | Enemy HP: {int(self.enemy_hp)} | Step: {self.current_step}", 
                    True, (255, 255, 255)
                )
                canvas.blit(text_surface, (10, 10))

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])