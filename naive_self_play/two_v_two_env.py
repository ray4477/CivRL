import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))
from terrain import MapManager


class TwoVTwoCivEnv(gym.Env):
    """
    2v2 turn-based Civ combat for shared-parameter self-play training.

    Team 0: units 0, 1  (blue shades)
    Team 1: units 2, 3  (red shades)

    Turn order: 0 → 1 → 2 → 3 → 0 → …  (dead units are skipped)

    Observation (10 floats, identical format to single-agent CivCombatEnv):
        [rel_q, rel_r, my_hp, nearest_enemy_hp, 6 surrounding terrain values]
    where rel_q/rel_r are the nearest living enemy's position relative to
    the acting unit.  This lets single-agent weights bootstrap 2v2 training.

    A single PPO model with shared parameters controls all four units.
    """

    metadata = {"render_modes": ["human"], "render_fps": 6}

    # two shades per team so units are visually distinct
    TEAM_COLORS = [
        [(30, 30, 200), (80, 130, 255)],   # team 0
        [(200, 30, 30), (255, 100, 80)],   # team 1
    ]
    UNIT_LABELS = ["A1", "A2", "B1", "B2"]

    def __init__(self, render_mode=None, size=5):
        super().__init__()
        self.size = size
        self.render_mode = render_mode

        # Same spaces as single-agent so weights transfer cleanly
        self.action_space = spaces.Discrete(13)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(10,), dtype=np.float32
        )

        self.screen_size = 600
        self.hex_radius = 25
        self.window = None
        self.clock = None

        # State (initialised in reset)
        self.pos = [None] * 4
        self.hp = [100.0] * 4
        self.alive = [True] * 4
        self.current_unit = 0
        self.current_step = 0
        self.terrain = MapManager(size)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _team(self, unit_idx):
        return 0 if unit_idx < 2 else 1

    def _living_enemies(self, unit_idx):
        t = self._team(unit_idx)
        return [i for i in range(4) if self._team(i) != t and self.alive[i]]

    def _get_dist(self, p1, p2):
        return (abs(p1[0] - p2[0]) +
                abs(p1[0] + p1[1] - p2[0] - p2[1]) +
                abs(p1[1] - p2[1])) / 2

    def _nearest_enemy_idx(self, unit_idx):
        enemies = self._living_enemies(unit_idx)
        if not enemies:
            return None
        return min(enemies, key=lambda e: self._get_dist(self.pos[unit_idx], self.pos[e]))

    def _get_obs(self, unit_idx):
        me = self.pos[unit_idx]
        nearest = self._nearest_enemy_idx(unit_idx)

        if nearest is not None:
            enemy_pos = self.pos[nearest]
            enemy_hp = self.hp[nearest]
        else:
            enemy_pos = me  # shouldn't happen mid-episode
            enemy_hp = 0.0

        rel_q = (enemy_pos[0] - me[0]) / (self.size * 2)
        rel_r = (enemy_pos[1] - me[1]) / (self.size * 2)

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        terrain_obs = []
        for d in directions:
            check_pos = me + np.array(d)
            terrain_val = (self.terrain.get_terrain(check_pos) - 1) / 2.0
            if not self.terrain.is_passable(check_pos):
                terrain_val = 1.0
            terrain_obs.append(terrain_val)

        return np.array(
            [rel_q, rel_r, self.hp[unit_idx] / 100.0, enemy_hp / 100.0] + terrain_obs,
            dtype=np.float32,
        )

    def _next_living_unit(self, from_unit):
        for offset in range(1, 5):
            candidate = (from_unit + offset) % 4
            if self.alive[candidate]:
                return candidate
        return None  # all dead — only reachable at episode end

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_unit = 0
        self.hp = [100.0, 100.0, 100.0, 100.0]
        self.alive = [True, True, True, True]
        self.terrain = MapManager(self.size)

        occupied = []

        def get_random_hex():
            while True:
                q = self.np_random.integers(-self.size, self.size + 1)
                r = self.np_random.integers(-self.size, self.size + 1)
                pos = np.array([q, r])
                if (abs(q + r) <= self.size
                        and self.terrain.is_passable([q, r])
                        and not any(np.array_equal(pos, p) for p in occupied)):
                    return pos

        self.pos = []
        for _ in range(4):
            p = get_random_hex()
            occupied.append(p)
            self.pos.append(p)

        obs = self._get_obs(self.current_unit)
        return obs, {"current_unit": self.current_unit}

    def step(self, action):
        cu = self.current_unit
        me = self.pos[cu]

        self.current_step += 1
        reward = -0.01

        nearest_before = self._nearest_enemy_idx(cu)
        old_dist = self._get_dist(me, self.pos[nearest_before]) if nearest_before is not None else 0

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        dir_names = ["+Q", "+Q-R", "-R", "-Q", "-Q+R", "+R"]

        # Move (actions 0-5)
        if 0 <= action <= 5:
            new_pos = me + np.array(directions[action])
            in_bounds = (abs(new_pos[0] + new_pos[1]) <= self.size
                         and max(abs(new_pos)) <= self.size)
            passable = self.terrain.is_passable(new_pos)
            not_occupied = not any(
                np.array_equal(new_pos, self.pos[i])
                for i in range(4) if self.alive[i] and i != cu
            )
            if in_bounds and passable and not_occupied:
                self.pos[cu] = new_pos
                me = new_pos
                print(f"Step {self.current_step} [{self.UNIT_LABELS[cu]}]: MOVED {dir_names[action]} to {me}")
            else:
                reward -= 0.3
                print(f"Step {self.current_step} [{self.UNIT_LABELS[cu]}]: INVALID MOVE {dir_names[action]}")

        # Attack (actions 6-11)
        elif 6 <= action <= 11:
            target_hex = me + np.array(directions[action - 6])
            hit = False
            for enemy_idx in self._living_enemies(cu):
                if np.array_equal(target_hex, self.pos[enemy_idx]):
                    defense_mult = self.terrain.get_combat_multiplier(self.pos[enemy_idx])
                    dmg = 30 * self.np_random.uniform(0.8, 1.2) * defense_mult
                    self.hp[enemy_idx] -= dmg
                    reward += dmg / 5.0
                    print(f"Step {self.current_step} [{self.UNIT_LABELS[cu]}]: "
                          f"HIT {self.UNIT_LABELS[enemy_idx]} for {int(dmg)} "
                          f"(HP: {int(self.hp[enemy_idx])})")
                    if self.hp[enemy_idx] <= 0:
                        self.alive[enemy_idx] = False
                        print(f"  *** {self.UNIT_LABELS[enemy_idx]} eliminated! ***")
                    hit = True
                    break
            if not hit:
                reward -= 1.0
                print(f"Step {self.current_step} [{self.UNIT_LABELS[cu]}]: ATTACKED EMPTY HEX")

        # Wait (action 12)
        elif action == 12:
            print(f"Step {self.current_step} [{self.UNIT_LABELS[cu]}]: WAITED")

        # Distance shaping toward nearest living enemy
        nearest_after = self._nearest_enemy_idx(cu)
        if nearest_after is not None and nearest_before is not None:
            new_dist = self._get_dist(self.pos[cu], self.pos[nearest_after])
            if new_dist < old_dist:
                reward += 0.1
            elif new_dist > old_dist:
                reward -= 0.1

        # Termination: one team fully eliminated
        team0_alive = any(self.alive[i] for i in range(2))
        team1_alive = any(self.alive[i] for i in range(2, 4))
        terminated = not team0_alive or not team1_alive

        if terminated:
            # The acting unit's team just won (can't be killed on your own turn)
            reward += 10.0
            winner = "Team A" if self._team(cu) == 0 else "Team B"
            print(f"\n*** {winner} WINS! (step {self.current_step}) ***")

        truncated = self.current_step >= 400

        if self.render_mode == "human":
            self.render()

        next_unit = self._next_living_unit(cu)
        self.current_unit = next_unit if next_unit is not None else cu
        obs = self._get_obs(self.current_unit)

        return obs, float(reward), terminated, truncated, {"current_unit": self.current_unit}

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
            pygame.display.set_caption("Civ 2v2 Self-Play")
            self.window = pygame.display.set_mode((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.screen_size, self.screen_size))
        canvas.fill((30, 30, 30))

        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    center = self._hex_to_pixel(q, r)
                    terrain_type = self.terrain.get_terrain([q, r])
                    color = self.terrain.get_color(terrain_type)

                    for i, pos in enumerate(self.pos):
                        if self.alive[i] and np.array_equal([q, r], pos):
                            color = self.TEAM_COLORS[self._team(i)][i % 2]

                    pts = [
                        (center[0] + self.hex_radius * math.cos(math.pi / 3 * k),
                         center[1] + self.hex_radius * math.sin(math.pi / 3 * k))
                        for k in range(6)
                    ]
                    pygame.draw.polygon(canvas, color, pts)
                    pygame.draw.polygon(canvas, (0, 0, 0), pts, 1)

        if not pygame.font.get_init():
            pygame.font.init()
        font_small = pygame.font.SysFont("Arial", 13, bold=True)
        bar_w, bar_h = 40, 5

        for i, (pos, hp) in enumerate(zip(self.pos, self.hp)):
            if not self.alive[i]:
                continue
            cx, cy = self._hex_to_pixel(pos[0], pos[1])
            bx, by = cx - bar_w // 2, cy - self.hex_radius - 12
            pygame.draw.rect(canvas, (180, 0, 0), (bx, by, bar_w, bar_h))
            pygame.draw.rect(canvas, (0, 200, 0), (bx, by, int(bar_w * max(0, hp) / 100), bar_h))
            canvas.blit(font_small.render(self.UNIT_LABELS[i], True, (255, 255, 255)), (bx, by - 14))

        font = pygame.font.SysFont("Arial", 14, bold=True)
        hps = "  ".join(
            f"{self.UNIT_LABELS[i]}:{int(self.hp[i]) if self.alive[i] else 'X'}"
            for i in range(4)
        )
        hud = f"{hps}  |  Step:{self.current_step}  Turn:{self.UNIT_LABELS[self.current_unit]}"
        canvas.blit(font.render(hud, True, (255, 255, 255)), (8, 8))

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
