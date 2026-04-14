"""
Generalised NvM hex-combat environment for MAPPO.

Supports any team_a vs team_b configuration. Adds get_global_state() which
the MAPPO critic uses during training; actors still receive the same 10-float
ego-centric observation as the single-agent env so weights can bootstrap.

Global state layout (5 * n_units floats):
    For each unit i in order: [q/size, r/size, hp/100, alive]   (4 floats)
    Then a one-hot over n_units for the currently acting unit    (n_units floats)

Observation (10 floats, same as single-agent):
    [rel_q, rel_r, my_hp, nearest_enemy_hp, terrain×6]
"""
import logging
import sys
import os
import math

import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))
from terrain import MapManager

logging.basicConfig(level=logging.INFO)

class CivMARLEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 6}

    # Two shades per team so individual units are visually distinct
    TEAM_COLORS = [
        [(30,  30, 200), (80, 130, 255)],
        [(200, 30,  30), (255, 100,  80)],
    ]

    def __init__(self, team_a=2, team_b=2, map_size=5, max_steps=400, render_mode=None):
        super().__init__()
        self.team_a = team_a
        self.team_b = team_b
        self.n_units = team_a + team_b
        self.size = map_size
        self.max_steps = max_steps
        self.render_mode = render_mode

        # Labels: A0 A1 … B0 B1 …
        self.unit_labels = (
            [f"A{i}" for i in range(team_a)] +
            [f"B{i}" for i in range(team_b)]
        )

        # Observation: same 10-float ego-centric format as single-agent env
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Discrete(13)

        self.global_state_dim = 5 * self.n_units   # 4 per unit + n_units one-hot

        # Pygame
        self.screen_size = 600
        self.hex_radius = 25
        self.window = None
        self.clock = None

        # Game state (set in reset)
        self.pos = [None] * self.n_units
        self.hp = [100.0] * self.n_units
        self.alive = [True] * self.n_units
        self.current_unit = 0
        self.current_step = 0
        self.terrain = MapManager(self.size)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _team(self, unit_idx):
        return 0 if unit_idx < self.team_a else 1

    def _living_enemies(self, unit_idx):
        t = self._team(unit_idx)
        return [i for i in range(self.n_units) if self._team(i) != t and self.alive[i]]

    def _living_allies(self, unit_idx):
        t = self._team(unit_idx)
        return [i for i in range(self.n_units) if self._team(i) == t and self.alive[i] and i != unit_idx]

    def _hex_dist(self, p1, p2):
        return (abs(p1[0] - p2[0]) +
                abs(p1[0] + p1[1] - p2[0] - p2[1]) +
                abs(p1[1] - p2[1])) / 2

    def _nearest_enemy(self, unit_idx):
        enemies = self._living_enemies(unit_idx)
        if not enemies:
            return None
        return min(enemies, key=lambda e: self._hex_dist(self.pos[unit_idx], self.pos[e]))

    def _next_living_unit(self, from_unit):
        for offset in range(1, self.n_units + 1):
            candidate = (from_unit + offset) % self.n_units
            if self.alive[candidate]:
                return candidate
        return None

    # ── Observations ─────────────────────────────────────────────────────────

    def _get_obs(self, unit_idx):
        """10-float ego-centric obs (identical format to single-agent env)."""
        me = self.pos[unit_idx]
        nearest = self._nearest_enemy(unit_idx)

        if nearest is not None:
            enemy_pos = self.pos[nearest]
            enemy_hp = self.hp[nearest]
        else:
            enemy_pos = me
            enemy_hp = 0.0

        rel_q = (enemy_pos[0] - me[0]) / (self.size * 2)
        rel_r = (enemy_pos[1] - me[1]) / (self.size * 2)

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        terrain_obs = []
        for d in directions:
            check = me + np.array(d)
            tv = (self.terrain.get_terrain(check) - 1) / 2.0
            if not self.terrain.is_passable(check):
                tv = 1.0
            terrain_obs.append(tv)

        return np.array(
            [rel_q, rel_r, self.hp[unit_idx] / 100.0, enemy_hp / 100.0] + terrain_obs,
            dtype=np.float32,
        )

    def get_global_state(self):
        """
        5*n_units floats — used by the MAPPO critic during training only.
        Dead units are zeroed out. Ends with a one-hot for current_unit.
        """
        state = []
        for i in range(self.n_units):
            if self.alive[i]:
                state += [
                    self.pos[i][0] / self.size,
                    self.pos[i][1] / self.size,
                    self.hp[i] / 100.0,
                    1.0,
                ]
            else:
                state += [0.0, 0.0, 0.0, 0.0]
        one_hot = [0.0] * self.n_units
        one_hot[self.current_unit] = 1.0
        state += one_hot
        return np.array(state, dtype=np.float32)

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_unit = 0
        self.hp = [100.0] * self.n_units
        self.alive = [True] * self.n_units
        self.terrain = MapManager(self.size)

        occupied = []

        def spawn():
            while True:
                q = self.np_random.integers(-self.size, self.size + 1)
                r = self.np_random.integers(-self.size, self.size + 1)
                p = np.array([q, r])
                if (abs(q + r) <= self.size
                        and self.terrain.is_passable([q, r])
                        and not any(np.array_equal(p, o) for o in occupied)):
                    return p

        self.pos = []
        for _ in range(self.n_units):
            p = spawn()
            occupied.append(p)
            self.pos.append(p)

        obs = self._get_obs(self.current_unit)
        return obs, {"current_unit": self.current_unit, "global_state": self.get_global_state()}

    def step(self, action):
        cu = self.current_unit
        me = self.pos[cu]

        self.current_step += 1
        reward = -0.01

        nearest_before = self._nearest_enemy(cu)
        old_dist = self._hex_dist(me, self.pos[nearest_before]) if nearest_before is not None else 0

        directions = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]]
        dir_names  = ["+Q", "+Q-R", "-R", "-Q", "-Q+R", "+R"]

        # Move (0-5)
        if 0 <= action <= 5:
            new_pos = me + np.array(directions[action])
            in_bounds   = abs(new_pos[0] + new_pos[1]) <= self.size and max(abs(new_pos)) <= self.size
            passable    = self.terrain.is_passable(new_pos)
            not_blocked = not any(
                np.array_equal(new_pos, self.pos[i])
                for i in range(self.n_units) if self.alive[i] and i != cu
            )
            if in_bounds and passable and not_blocked:
                self.pos[cu] = new_pos
                me = new_pos
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: MOVED {dir_names[action]} to {me}")
            else:
                reward -= 0.3
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: INVALID MOVE {dir_names[action]}")

        # Attack (6-11)
        elif 6 <= action <= 11:
            target = me + np.array(directions[action - 6])
            hit = False
            for ei in self._living_enemies(cu):
                if np.array_equal(target, self.pos[ei]):
                    def_mult = self.terrain.get_combat_multiplier(self.pos[ei])
                    dmg = 30 * self.np_random.uniform(0.8, 1.2) * def_mult
                    self.hp[ei] -= dmg
                    reward += dmg / 5.0
                    logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                          f"HIT {self.unit_labels[ei]} for {int(dmg)} (HP:{int(self.hp[ei])})")
                    if self.hp[ei] <= 0:
                        self.alive[ei] = False
                        logging.info(f"  *** {self.unit_labels[ei]} eliminated! ***")
                    hit = True
                    break
            if not hit:
                reward -= 1.0
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: ATTACKED EMPTY HEX")

        # Wait (12)
        elif action == 12:
            logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: WAITED")
            # Heal
            old_hp = self.hp[cu]
            self.hp[cu] = min(self.hp[cu] + 5.0, 100.0)  # Cap at 100 HP
            actual_heal = self.hp[cu] - old_hp
            logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: HEALED for {actual_heal:.1f} (HP:{int(self.hp[cu])})")
        # Distance shaping toward nearest living enemy
        nearest_after = self._nearest_enemy(cu)
        if nearest_after is not None and nearest_before is not None:
            new_dist = self._hex_dist(self.pos[cu], self.pos[nearest_after])
            if new_dist < old_dist:
                reward += 0.1
            elif new_dist > old_dist:
                reward -= 0.1

        # Termination: one team fully eliminated
        a_alive = any(self.alive[i] for i in range(self.team_a))
        b_alive = any(self.alive[i] for i in range(self.team_a, self.n_units))
        terminated = not a_alive or not b_alive

        if terminated:
            reward += 10.0
            winner = "Team A" if self._team(cu) == 0 else "Team B"
            logging.info(f"\n*** {winner} WINS (step {self.current_step}) ***")

        truncated = self.current_step >= self.max_steps

        if self.render_mode == "human":
            self.render()

        next_unit = self._next_living_unit(cu)
        self.current_unit = next_unit if next_unit is not None else cu

        obs = self._get_obs(self.current_unit)
        info = {"current_unit": self.current_unit, "global_state": self.get_global_state()}
        return obs, float(reward), terminated, truncated, info

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _hex_to_pixel(self, q, r):
        x = self.hex_radius * (3 / 2 * q)
        y = self.hex_radius * (math.sqrt(3) / 2 * q + math.sqrt(3) * r)
        return int(x + self.screen_size / 2), int(y + self.screen_size / 2)

    def render(self):
        if self.window is None:
            pygame.init()
            pygame.display.set_caption(f"Civ {self.team_a}v{self.team_b} MAPPO")
            self.window = pygame.display.set_mode((self.screen_size, self.screen_size))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.screen_size, self.screen_size))
        canvas.fill((30, 30, 30))

        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    cx, cy = self._hex_to_pixel(q, r)
                    color = self.terrain.get_color(self.terrain.get_terrain([q, r]))

                    for i in range(self.n_units):
                        if self.alive[i] and np.array_equal([q, r], self.pos[i]):
                            color = self.TEAM_COLORS[self._team(i)][i % 2]

                    pts = [
                        (cx + self.hex_radius * math.cos(math.pi / 3 * k),
                         cy + self.hex_radius * math.sin(math.pi / 3 * k))
                        for k in range(6)
                    ]
                    pygame.draw.polygon(canvas, color, pts)
                    pygame.draw.polygon(canvas, (0, 0, 0), pts, 1)

        if not pygame.font.get_init():
            pygame.font.init()
        font_sm = pygame.font.SysFont("Arial", 13, bold=True)
        bw, bh = 38, 5

        for i in range(self.n_units):
            if not self.alive[i]:
                continue
            cx, cy = self._hex_to_pixel(self.pos[i][0], self.pos[i][1])
            bx, by = cx - bw // 2, cy - self.hex_radius - 12
            pygame.draw.rect(canvas, (180, 0, 0), (bx, by, bw, bh))
            pygame.draw.rect(canvas, (0, 200, 0), (bx, by, int(bw * max(0, self.hp[i]) / 100), bh))
            canvas.blit(font_sm.render(self.unit_labels[i], True, (255, 255, 255)), (bx, by - 14))

        font = pygame.font.SysFont("Arial", 13, bold=True)
        hps = "  ".join(
            f"{self.unit_labels[i]}:{int(self.hp[i]) if self.alive[i] else 'X'}"
            for i in range(self.n_units)
        )
        hud = f"{hps}  |  Step:{self.current_step}  Turn:{self.unit_labels[self.current_unit]}"
        canvas.blit(font.render(hud, True, (255, 255, 255)), (8, 8))

        self.window.blit(canvas, (0, 0))
        pygame.event.pump()
        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def close(self):
        if self.window is not None:
            pygame.quit()
            self.window = None
