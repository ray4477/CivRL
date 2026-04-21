"""
Generalised NvM hex-combat environment for MAPPO.

RL concerns handled here: observations, rewards, episode flow, action dispatch.
Game mechanics (movement rules, LOS, attack range, damage) live in civ_mechanics.py.

Observation (35 floats):
    [my_hp, my_unit_type,                               # 2
     e0: rel_q, rel_r, hp, unit_type, in_range,         # 5  ← nearest enemy
     e1: rel_q, rel_r, hp, unit_type, in_range,         # 5  ← 2nd nearest (zero if absent)
     e2: rel_q, rel_r, hp, unit_type, in_range,         # 5  ← 3rd nearest
     terrain ring-1 ×6,                                 # 6  ← always visible
     terrain ring-2 ×12]                                # 12 ← LOS-filtered

Action space (10):
    0-5  move in 6 directions
    6    attack enemy slot 0  (nearest)
    7    attack enemy slot 1  (2nd nearest)
    8    attack enemy slot 2  (3rd nearest)
    9    wait

Global state (6*n_units + n_units floats) — MAPPO critic only:
    Per unit: [q/size, r/size, hp/max_hp, alive, unit_type_norm, on_current_team]
    Then: one-hot for the currently acting unit
"""
from __future__ import annotations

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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import civ_mechanics as mech
from civ_mechanics import UnitType, UNIT_STATS, MAX_ENEMIES

logging.basicConfig(level=logging.INFO)

# Observation layout constants
_N_SELF_FEATS   = 2                    # my_hp, my_unit_type
_N_ENEMY_FEATS  = 5                    # rel_q, rel_r, hp, unit_type, in_range
_N_TERRAIN      = 18                   # 6 ring-1 + 12 ring-2
OBS_DIM         = _N_SELF_FEATS + MAX_ENEMIES * _N_ENEMY_FEATS + _N_TERRAIN  # 35
ACTION_DIM      = 10                   # 6 move + 3 attack-slot + 1 wait
GLOBAL_PER_UNIT = 6


class CivMARLEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 6}

    TEAM_COLORS = [
        [(30,  30, 200), (80, 130, 255), (30, 80, 180)],
        [(200, 30,  30), (255, 100,  80), (180, 50, 30)],
    ]
    TYPE_MARKERS = {UnitType.WARRIOR: "W", UnitType.ARCHER: "A"}

    def __init__(
        self,
        team_a: list[str | UnitType],
        team_b: list[str | UnitType],
        map_size:    int = 5,
        max_steps:   int = 400,
        render_mode: str | None = None,
    ):
        super().__init__()

        types_a = [mech.parse_unit_type(u) if isinstance(u, str) else UnitType(u) for u in team_a]
        types_b = [mech.parse_unit_type(u) if isinstance(u, str) else UnitType(u) for u in team_b]

        self.unit_types: list[UnitType] = types_a + types_b
        self.team_a     = len(types_a)
        self.team_b     = len(types_b)
        self.n_units    = self.team_a + self.team_b
        self.size       = map_size
        self.max_steps  = max_steps
        self.render_mode = render_mode

        self.unit_labels = (
            [f"A{i}-{self.TYPE_MARKERS[t]}" for i, t in enumerate(types_a)] +
            [f"B{i}-{self.TYPE_MARKERS[t]}" for i, t in enumerate(types_b)]
        )

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space      = spaces.Discrete(ACTION_DIM)

        self.global_state_dim = GLOBAL_PER_UNIT * self.n_units + self.n_units

        self.screen_size = 600
        self.hex_radius  = 25
        self.window = None
        self.clock  = None

        self.pos          = [None] * self.n_units
        self.hp           = [UNIT_STATS[t].max_hp for t in self.unit_types]
        self.alive        = [True] * self.n_units
        self.current_unit = 0
        self.current_step = 0
        self.terrain      = MapManager(self.size)

    # ── Team / unit helpers ───────────────────────────────────────────────────

    def _team(self, unit_idx: int) -> int:
        return 0 if unit_idx < self.team_a else 1

    def _living_enemies(self, unit_idx: int) -> list[int]:
        t = self._team(unit_idx)
        return [i for i in range(self.n_units) if self._team(i) != t and self.alive[i]]

    def _next_living_unit(self, from_unit: int) -> int | None:
        for offset in range(1, self.n_units + 1):
            cand = (from_unit + offset) % self.n_units
            if self.alive[cand]:
                return cand
        return None

    def _enemy_slots(self, unit_idx: int) -> list[tuple[int, int] | None]:
        """
        Return MAX_ENEMIES slots of (enemy_idx, dist) sorted nearest-first.
        Slots without a living enemy are None (zero-padded in obs).
        """
        me = self.pos[unit_idx]
        enemies = sorted(
            self._living_enemies(unit_idx),
            key=lambda e: mech.hex_distance(me, self.pos[e]),
        )
        slots: list[tuple[int, int] | None] = [
            (e, mech.hex_distance(me, self.pos[e])) for e in enemies[:MAX_ENEMIES]
        ]
        while len(slots) < MAX_ENEMIES:
            slots.append(None)
        return slots

    # ── Observations ──────────────────────────────────────────────────────────

    def _get_obs(self, unit_idx: int) -> np.ndarray:
        me     = self.pos[unit_idx]
        ut     = self.unit_types[unit_idx]
        my_max = UNIT_STATS[ut].max_hp

        # Self features
        self_feats = [self.hp[unit_idx] / my_max, mech.unit_type_norm(ut)]

        # Enemy slots (MAX_ENEMIES × 5 floats, zero-padded)
        max_range = UNIT_STATS[ut].max_range
        enemy_feats: list[float] = []
        for slot in self._enemy_slots(unit_idx):
            if slot is None:
                enemy_feats += [0.0, 0.0, 0.0, 0.0, 0.0]
            else:
                ei, dist = slot
                ep       = self.pos[ei]
                rel_q    = (ep[0] - me[0]) / (self.size * 2)
                rel_r    = (ep[1] - me[1]) / (self.size * 2)
                hp_norm  = self.hp[ei] / UNIT_STATS[self.unit_types[ei]].max_hp
                ut_norm  = mech.unit_type_norm(self.unit_types[ei])
                in_range = float(dist <= max_range)
                enemy_feats += [rel_q, rel_r, hp_norm, ut_norm, in_range]

        # Terrain: 6 ring-1 + 12 ring-2 with LOS (18 floats)
        terrain_feats = mech.compute_terrain_obs(me, self.terrain, self.size)

        return np.array(self_feats + enemy_feats + terrain_feats, dtype=np.float32)

    def get_global_state(self) -> np.ndarray:
        """MAPPO critic input — full game state, never seen by actors."""
        current_team = self._team(self.current_unit)
        state: list[float] = []
        for i in range(self.n_units):
            max_hp = UNIT_STATS[self.unit_types[i]].max_hp
            if self.alive[i]:
                state += [
                    self.pos[i][0] / self.size,
                    self.pos[i][1] / self.size,
                    self.hp[i] / max_hp,
                    1.0,
                    mech.unit_type_norm(self.unit_types[i]),
                    float(self._team(i) == current_team),
                ]
            else:
                state += [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        one_hot = [0.0] * self.n_units
        one_hot[self.current_unit] = 1.0
        state += one_hot
        return np.array(state, dtype=np.float32)

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_unit = 0
        self.hp    = [UNIT_STATS[t].max_hp for t in self.unit_types]
        self.alive = [True] * self.n_units
        self.terrain = MapManager(self.size)

        occupied: list[np.ndarray] = []

        def spawn() -> np.ndarray:
            while True:
                q = self.np_random.integers(-self.size, self.size + 1)
                r = self.np_random.integers(-self.size, self.size + 1)
                p = np.array([q, r])
                if (mech.in_bounds(p, self.size)
                        and self.terrain.is_passable(p)
                        and not any(np.array_equal(p, o) for o in occupied)):
                    return p

        self.pos = []
        for _ in range(self.n_units):
            p = spawn()
            occupied.append(p)
            self.pos.append(p)

        obs = self._get_obs(self.current_unit)
        return obs, {"current_unit": self.current_unit, "acting_team": self._team(self.current_unit), "global_state": self.get_global_state(), "winner": None}

    def step(self, action: int):
        cu = self.current_unit
        ut = self.unit_types[cu]
        me = self.pos[cu]

        self.current_step += 1
        reward = -0.01

        slots          = self._enemy_slots(cu)
        nearest_before = slots[0]
        old_dist       = nearest_before[1] if nearest_before is not None else 0

        # ── Move (0-5) ────────────────────────────────────────────────────────
        if 0 <= action <= 5:
            living_pos = [p if self.alive[i] else None for i, p in enumerate(self.pos)]
            new_pos, reason = mech.try_move(me, action, living_pos, cu, self.terrain, self.size)

            if new_pos is not None:
                self.pos[cu] = new_pos
                me = new_pos
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                             f"MOVED {mech.DIR_NAMES[action]} to {me}")
            else:
                reward -= 0.3
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                             f"INVALID MOVE {mech.DIR_NAMES[action]} ({reason})")

        # ── Attack slot (6-8) ─────────────────────────────────────────────────
        # Action 6 = attack nearest enemy, 7 = 2nd nearest, 8 = 3rd nearest.
        # The unit must be within its max_range; otherwise a penalty applies.
        elif 6 <= action <= 8:
            slot_idx  = action - 6
            slot      = slots[slot_idx]
            max_range = UNIT_STATS[ut].max_range

            if slot is None:
                reward -= 1.0
                logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                             f"ATTACKED EMPTY SLOT {slot_idx}")
            else:
                ei, dist = slot
                if dist > max_range:
                    reward -= 0.5
                    logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                                 f"ATTACK OUT OF RANGE (dist={dist} > {max_range})")
                else:
                    dmg = mech.resolve_attack(ut, self.pos[ei], self.terrain, self.np_random)
                    self.hp[ei] -= dmg
                    reward += dmg / 5.0
                    logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: "
                                 f"HIT {self.unit_labels[ei]} for {int(dmg)} "
                                 f"(HP:{int(self.hp[ei])})")
                    if self.hp[ei] <= 0:
                        self.alive[ei] = False
                        logging.info(f"  *** {self.unit_labels[ei]} eliminated! ***")

        # ── Wait (9) ──────────────────────────────────────────────────────────
        elif action == 9:
            logging.info(f"Step {self.current_step} [{self.unit_labels[cu]}]: WAITED")
            # heal
            self.hp[cu] += 5
            if self.hp[cu] > UNIT_STATS[ut].max_hp:
                self.hp[cu] = UNIT_STATS[ut].max_hp

        # ── Potential-based distance shaping ──────────────────────────────────
        # Φ(s) = -dist/map_size when outside attack range, else 0.
        # reward += γ*Φ(s') - Φ(s) guarantees no change to optimal policy.
        # Shaping goes to zero once the unit is in range so it stops
        # incentivising further closing (prevents circling past optimal range).
        # slots_after   = self._enemy_slots(cu)
        # nearest_after = slots_after[0]
        # if nearest_before is not None and nearest_after is not None:
        #     max_range = UNIT_STATS[ut].max_range
        #     new_dist  = mech.hex_distance(self.pos[cu], self.pos[nearest_after[0]])
        #     phi_before = (-old_dist / self.size) if old_dist > max_range else 0.0
        #     phi_after  = (-new_dist / self.size) if new_dist > max_range else 0.0
        #     reward    += 0.99 * phi_after - phi_before

        # ── Termination ───────────────────────────────────────────────────────
        a_alive = any(self.alive[i] for i in range(self.team_a))
        b_alive = any(self.alive[i] for i in range(self.team_a, self.n_units))
        terminated = not a_alive or not b_alive

        winning_team = None
        if terminated:
            reward += 10.0
            winning_team = self._team(cu)
            logging.info(f"\n*** {'Team A' if winning_team == 0 else 'Team B'} WINS (step {self.current_step}) ***")

        truncated = self.current_step >= self.max_steps

        if self.render_mode == "human":
            self.render()

        next_unit = self._next_living_unit(cu)
        self.current_unit = next_unit if next_unit is not None else cu

        obs  = self._get_obs(self.current_unit)
        info = {
            "current_unit": self.current_unit,
            "acting_team": self._team(cu),
            "global_state": self.get_global_state(),
            "winner": winning_team,
        }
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
            self.clock  = pygame.time.Clock()

        canvas = pygame.Surface((self.screen_size, self.screen_size))
        canvas.fill((30, 30, 30))

        for q in range(-self.size, self.size + 1):
            for r in range(-self.size, self.size + 1):
                if abs(q + r) <= self.size:
                    cx, cy = self._hex_to_pixel(q, r)
                    color = self.terrain.get_color(self.terrain.get_terrain([q, r]))

                    for i in range(self.n_units):
                        if self.alive[i] and np.array_equal([q, r], self.pos[i]):
                            color = self.TEAM_COLORS[self._team(i)][i % 3]

                    pts = [
                        (cx + self.hex_radius * math.cos(math.pi / 3 * k),
                         cy + self.hex_radius * math.sin(math.pi / 3 * k))
                        for k in range(6)
                    ]
                    pygame.draw.polygon(canvas, color, pts)
                    pygame.draw.polygon(canvas, (0, 0, 0), pts, 1)

        if not pygame.font.get_init():
            pygame.font.init()
        font_sm = pygame.font.SysFont("Arial", 12, bold=True)
        bw, bh  = 40, 5

        for i in range(self.n_units):
            if not self.alive[i]:
                continue
            cx, cy = self._hex_to_pixel(self.pos[i][0], self.pos[i][1])

            # ── Unit-type overlay (drawn after all hexes so nothing overdaws it) ──
            if self.unit_types[i] == UnitType.ARCHER:
                # Archers: white circle outline
                pygame.draw.circle(canvas, (255, 255, 255), (cx, cy),
                                   int(self.hex_radius * 0.45), 2)
            else:
                # Warriors: small white square
                sq = int(self.hex_radius * 0.35)
                pygame.draw.rect(canvas, (255, 255, 255),
                                 (cx - sq, cy - sq, sq * 2, sq * 2), 2)

            # ── Active-unit indicator: bright yellow border ────────────────────
            if i == self.current_unit:
                pts = [
                    (cx + self.hex_radius * math.cos(math.pi / 3 * k),
                     cy + self.hex_radius * math.sin(math.pi / 3 * k))
                    for k in range(6)
                ]
                pygame.draw.polygon(canvas, (255, 230, 0), pts, 2)

            # ── HP bar ────────────────────────────────────────────────────────
            bx, by = cx - bw // 2, cy - self.hex_radius - 14
            max_hp = UNIT_STATS[self.unit_types[i]].max_hp
            pygame.draw.rect(canvas, (180, 0, 0), (bx, by, bw, bh))
            pygame.draw.rect(canvas, (0, 200, 0),
                             (bx, by, int(bw * max(0, self.hp[i]) / max_hp), bh))
            canvas.blit(font_sm.render(self.unit_labels[i], True, (255, 255, 255)), (bx, by - 14))

        font = pygame.font.SysFont("Arial", 13, bold=True)
        hps  = "  ".join(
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
