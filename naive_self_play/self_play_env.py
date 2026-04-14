import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))
from terrain import MapManager


class SelfPlayCivEnv(gym.Env):
    """
    Two-player turn-based Civ combat environment for naive self-play.

    Both players share the same observation/action space as the single-agent
    CivCombatEnv so a pre-trained model can be used for both sides without
    any modifications.

    Each call to step() processes one player's turn and automatically switches
    to the other player.  The returned observation is always from the *next*
    current player's perspective, so the caller can feed it straight back into
    model.predict().

    Observation (10 floats, normalised to [-1, 1]):
        [rel_q, rel_r, my_hp, opp_hp, 6 surrounding terrain values]
    where rel_q/rel_r are the opponent's position relative to the current player.
    """

    metadata = {"render_modes": ["human"], "render_fps": 6}

    PLAYER_COLORS = [(50, 50, 255), (255, 50, 50)]   # blue, red
    PLAYER_LABELS = ["P1", "P2"]

    def __init__(self, render_mode=None, size=5):
        super().__init__()
        self.size = size
        self.render_mode = render_mode

        # Same spaces as single-agent model so we can reuse its weights
        self.action_space = spaces.Discrete(13)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32
        )

        self.screen_size = 600
        self.hex_radius = 30
        self.window = None
        self.clock = None

        # State (set in reset)
        self.pos = [None, None]
        self.hp = [100.0, 100.0]
        self.current_player = 0
        self.current_step = 0
        self.terrain = MapManager(size)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_dist(self, p1, p2):
        return (abs(p1[0] - p2[0]) +
                abs(p1[0] + p1[1] - p2[0] - p2[1]) +
                abs(p1[1] - p2[1])) / 2

    def _get_obs(self, player_idx):
        """Return observation from the perspective of player_idx."""
        opp = 1 - player_idx
        me_pos = self.pos[player_idx]
        opp_pos = self.pos[opp]

        rel_q = (opp_pos[0] - me_pos[0]) / (self.size * 2)
        rel_r = (opp_pos[1] - me_pos[1]) / (self.size * 2)

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        terrain_obs = []
        for d in directions:
            check_pos = me_pos + np.array(d)
            terrain_val = (self.terrain.get_terrain(check_pos) - 1) / 2.0
            if not self.terrain.is_passable(check_pos):
                terrain_val = 1.0
            terrain_obs.append(terrain_val)

        return np.array(
            [rel_q, rel_r, self.hp[player_idx] / 100.0, self.hp[opp] / 100.0] + terrain_obs,
            dtype=np.float32
        )

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_player = 0
        self.terrain = MapManager(self.size)  # Fresh map each episode

        def get_random_hex():
            while True:
                q = self.np_random.integers(-self.size, self.size + 1)
                r = self.np_random.integers(-self.size, self.size + 1)
                if abs(q + r) <= self.size and self.terrain.is_passable([q, r]):
                    return np.array([q, r])

        self.pos = [get_random_hex(), get_random_hex()]
        while np.array_equal(self.pos[0], self.pos[1]):
            self.pos[1] = get_random_hex()

        self.hp = [100.0, 100.0]

        obs = self._get_obs(self.current_player)
        return obs, {"current_player": self.current_player}

    def step(self, action):
        cp = self.current_player
        opp = 1 - cp

        me_pos = self.pos[cp]
        opp_pos = self.pos[opp]

        self.current_step += 1
        reward = -0.01
        old_dist = self._get_dist(me_pos, opp_pos)

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        dir_names = ["+Q", "+Q-R", "-R", "-Q", "-Q+R", "+R"]

        # Move (actions 0-5)
        if 0 <= action <= 5:
            new_pos = me_pos + np.array(directions[action])
            in_bounds = abs(new_pos[0] + new_pos[1]) <= self.size and max(abs(new_pos)) <= self.size
            passable = self.terrain.is_passable(new_pos)
            not_occupied = not np.array_equal(new_pos, opp_pos)
            if in_bounds and passable and not_occupied:
                self.pos[cp] = new_pos
                print(f"Step {self.current_step} [P{cp+1}]: MOVED {dir_names[action]} to {self.pos[cp]}")
            else:
                print(f"Step {self.current_step} [P{cp+1}]: INVALID MOVE {dir_names[action]}")
                reward -= 0.3

        # Attack (actions 6-11)
        elif 6 <= action <= 11:
            target_hex = me_pos + np.array(directions[action - 6])
            if np.array_equal(target_hex, opp_pos):
                defense_mult = self.terrain.get_combat_multiplier(opp_pos)
                dmg = 30 * self.np_random.uniform(0.8, 1.2) * defense_mult
                self.hp[opp] -= dmg
                reward += dmg / 5.0
                print(f"Step {self.current_step} [P{cp+1}]: ATTACKED P{opp+1} for {int(dmg)} dmg "
                      f"(P{opp+1} HP: {int(self.hp[opp])})")
            else:
                print(f"Step {self.current_step} [P{cp+1}]: ATTACKED EMPTY HEX")
                reward -= 1.0

        # Wait/Fortify (action 12)
        elif action == 12:
            print(f"Step {self.current_step} [P{cp+1}]: WAITED")

        # Distance shaping (from active player's perspective)
        new_dist = self._get_dist(self.pos[cp], self.pos[opp])
        if new_dist < old_dist:
            reward += 0.1
        elif new_dist > old_dist:
            reward -= 0.1

        terminated = self.hp[opp] <= 0
        truncated = self.current_step >= 200

        if terminated:
            reward += 10.0
            print(f"\n*** P{cp+1} WINS! ***")

        if self.render_mode == "human":
            self.render()

        # Switch to other player for next step
        self.current_player = opp
        obs = self._get_obs(self.current_player)

        return obs, float(reward), terminated, truncated, {"current_player": self.current_player}

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _hex_to_pixel(self, q, r):
        x = self.hex_radius * (3 / 2 * q)
        y = self.hex_radius * (math.sqrt(3) / 2 * q + math.sqrt(3) * r)
        return int(x + self.screen_size / 2), int(y + self.screen_size / 2)

    def render(self):
        if self.window is None:
            pygame.init()
            pygame.display.set_caption("Civ Self-Play")
            self.window = pygame.display.set_mode((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.screen_size, self.screen_size))
        canvas.fill((30, 30, 30))

        # Draw hex grid
        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    center = self._hex_to_pixel(q, r)
                    terrain_type = self.terrain.get_terrain([q, r])
                    color = self.terrain.get_color(terrain_type)

                    for i, p in enumerate(self.pos):
                        if np.array_equal([q, r], p):
                            color = self.PLAYER_COLORS[i]

                    pts = []
                    for i in range(6):
                        angle = math.pi / 180 * (60 * i)
                        pts.append((center[0] + self.hex_radius * math.cos(angle),
                                    center[1] + self.hex_radius * math.sin(angle)))
                    pygame.draw.polygon(canvas, color, pts)
                    pygame.draw.polygon(canvas, (0, 0, 0), pts, 1)

        # Draw HP bars and labels for each player
        bar_width, bar_height = 40, 5
        font_small = pygame.font.SysFont("Arial", 13, bold=True)

        for i, (pos, hp) in enumerate(zip(self.pos, self.hp)):
            center = self._hex_to_pixel(pos[0], pos[1])
            bar_x = center[0] - bar_width // 2
            bar_y = center[1] - self.hex_radius - 10
            pygame.draw.rect(canvas, (200, 0, 0), (bar_x, bar_y, bar_width, bar_height))
            fill_w = int(bar_width * max(0, hp) / 100)
            pygame.draw.rect(canvas, (0, 200, 0), (bar_x, bar_y, fill_w, bar_height))

            label = font_small.render(self.PLAYER_LABELS[i], True, (255, 255, 255))
            canvas.blit(label, (bar_x, bar_y - 14))

        # HUD at top
        font = pygame.font.SysFont("Arial", 16, bold=True)
        active = self.current_player  # player who just acted
        hud = (f"P1 HP: {int(self.hp[0])}  |  P2 HP: {int(self.hp[1])}"
               f"  |  Step: {self.current_step}  |  P{active+1}'s turn next")
        canvas.blit(font.render(hud, True, (255, 255, 255)), (8, 8))

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
