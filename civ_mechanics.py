"""
Civilization game mechanics — completely RL-agnostic.

Covers: unit types, hex geometry, movement validation, attack range, damage
resolution, and terrain observation with line-of-sight.

No rewards, no observations, no gym — just the rules of the game.
Imported by any environment that needs civ game logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np


# ── Unit types ────────────────────────────────────────────────────────────────

class UnitType(IntEnum):
    WARRIOR = 0
    ARCHER  = 1


@dataclass(frozen=True)
class UnitStats:
    base_damage: float   # damage per attack before modifiers
    max_hp:      float   # starting HP
    min_range:   int     # minimum attack distance (hex steps)
    max_range:   int     # maximum attack distance (hex steps)
    move_speed:  int     # hexes moved per action (always 1 for now)


UNIT_STATS: dict[UnitType, UnitStats] = {
    UnitType.WARRIOR: UnitStats(base_damage=30, max_hp=100, min_range=1, max_range=1, move_speed=1),
    # Archer can attack at range 1 or 2 but deals less damage than a warrior.
    # Range advantage: can threaten targets the warrior cannot reach without moving.
    UnitType.ARCHER:  UnitStats(base_damage=20, max_hp=80,  min_range=1, max_range=2, move_speed=1),
}

N_UNIT_TYPES = len(UnitType)

# Fixed number of enemy observation slots (covers up to 3v3).
# Slots beyond the number of living enemies are zero-padded in the observation.
MAX_ENEMIES = 3


def parse_unit_type(name: str) -> UnitType:
    """Convert a config string ('warrior', 'archer') to UnitType."""
    mapping = {u.name.lower(): u for u in UnitType}
    key = name.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unknown unit type '{name}'. Valid: {list(mapping)}")
    return mapping[key]


def unit_type_norm(ut: UnitType) -> float:
    """Normalise unit type index to [0, 1] for use in observations."""
    return float(ut) / (N_UNIT_TYPES - 1) if N_UNIT_TYPES > 1 else 0.0


# ── Hex geometry ──────────────────────────────────────────────────────────────

# Six axial directions: +Q, +Q-R, -R, -Q, -Q+R, +R
DIRECTIONS = np.array(
    [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]], dtype=np.int32
)
DIR_NAMES    = ["+Q", "+Q-R", "-R", "-Q", "-Q+R", "+R"]
N_DIRECTIONS = len(DIRECTIONS)


def hex_distance(p1, p2) -> int:
    """Axial hex distance between two positions."""
    p1, p2 = np.asarray(p1), np.asarray(p2)
    return int((abs(p1[0] - p2[0]) +
                abs(p1[0] + p1[1] - p2[0] - p2[1]) +
                abs(p1[1] - p2[1])) // 2)


def in_bounds(pos, map_size: int) -> bool:
    """True if pos lies within the hex grid of given radius."""
    q, r = int(pos[0]), int(pos[1])
    return abs(q + r) <= map_size and max(abs(q), abs(r)) <= map_size


# ── Terrain observation with line-of-sight ────────────────────────────────────

# Terrain type constants (match MapManager in terrain.py)
_FLAT     = 0
_HILL     = 1
_MOUNTAIN = 2

# Ring-2 hexes and the intermediate hex(es) that lie on the LOS path.
#
# Straight hexes (directly in a cardinal direction, one intermediate):
#   The only path passes through the adjacent hex in that direction.
#
# Diagonal hexes (between two cardinal directions, two possible intermediates):
#   The LOS is clear if EITHER intermediate is not blocking (permissive LOS).
#   This matches classic hex wargame convention.
#
# Layout visualised (flat-top hex, axial coords):
#
#           (-1,2) (0,2) (1,1)
#       (-2,2) (-1,1) (0,1) (1,0) (2,0)
#    (-2,1) (-1,0) [0,0] (1,-1) (2,-1)
#       (-2,0) (-1,-1) (0,-1) (1,-2)
#           (-1,-1)(0,-2) (1,-2)   ← ring-2 bottom row
#
_r = lambda *xy: np.array(xy, dtype=np.int32)  # noqa: E731

RING2_LOS_HEXES: list[tuple[np.ndarray, list[np.ndarray]]] = [
    # ── Straight (one intermediate) ──────────────────────────────────────────
    (_r( 2,  0), [_r( 1,  0)]),
    (_r( 2, -2), [_r( 1, -1)]),
    (_r( 0, -2), [_r( 0, -1)]),
    (_r(-2,  0), [_r(-1,  0)]),
    (_r(-2,  2), [_r(-1,  1)]),
    (_r( 0,  2), [_r( 0,  1)]),
    # ── Diagonal (two possible intermediates, permissive) ────────────────────
    (_r( 2, -1), [_r( 1,  0), _r( 1, -1)]),
    (_r( 1, -2), [_r( 1, -1), _r( 0, -1)]),
    (_r(-1, -1), [_r( 0, -1), _r(-1,  0)]),
    (_r(-2,  1), [_r(-1,  0), _r(-1,  1)]),
    (_r(-1,  2), [_r(-1,  1), _r( 0,  1)]),
    (_r( 1,  1), [_r( 0,  1), _r( 1,  0)]),
]


def _los_clear_through(observer_terrain: int, intermediate_terrain: int) -> bool:
    """
    Can the observer see through a tile of the given terrain type?

    Mountain : never passable for LOS.
    Hill     : blocks unless the observer is also on elevated ground (hill).
               A unit on a hill can see over other hills.
    Flat     : always transparent.
    """
    if intermediate_terrain == _MOUNTAIN:
        return False
    if intermediate_terrain == _HILL:
        return observer_terrain == _HILL
    return True  # flat


def _encode_terrain(terrain_type: int, passable: bool) -> float:
    """Encode a visible terrain tile: flat=-0.5, hill=0.0, mountain/impassable=1.0."""
    if not passable:
        return 1.0
    return (terrain_type - 1) / 2.0   # FLAT=-0.5, HILL=0.0, MOUNTAIN=0.5


def compute_terrain_obs(pos: np.ndarray, terrain, map_size: int) -> list[float]:
    """
    Return 18 floats describing the terrain visible from pos.

    Indices 0-5  : ring-1 (6 adjacent tiles, always visible).
    Indices 6-17 : ring-2 (12 tiles, each subject to LOS check).

    Encoding per tile:
        flat (visible)            → -0.5
        hill (visible)            → +0.0
        mountain / impassable     → +1.0  (also used for out-of-bounds)
        LOS blocked               → +1.0  (unknown treated as dangerous)

    LOS rules:
        - Mountains always block.
        - Hills block unless the observer is also on a hill.
        - For diagonal ring-2 tiles (two possible intermediate paths) the tile
          is visible if EITHER intermediate path is unobstructed.
    """
    observer_terrain = terrain.get_terrain(pos)
    obs: list[float] = []

    # Ring 1 — no intermediate tile, always visible
    for d in DIRECTIONS:
        check = pos + d
        tt = terrain.get_terrain(check)
        obs.append(_encode_terrain(tt, terrain.is_passable(check)))

    # Ring 2 — apply LOS
    for ring2_off, intermediates in RING2_LOS_HEXES:
        target = pos + ring2_off

        if not in_bounds(target, map_size):
            obs.append(1.0)
            continue

        # Visible if any intermediate path is clear
        visible = any(
            _los_clear_through(observer_terrain, terrain.get_terrain(pos + inter))
            for inter in intermediates
        )

        if not visible:
            obs.append(1.0)  # LOS blocked → treat as impassable/unknown
        else:
            tt = terrain.get_terrain(target)
            obs.append(_encode_terrain(tt, terrain.is_passable(target)))

    return obs  # 18 floats


# ── Movement ──────────────────────────────────────────────────────────────────

def try_move(
    unit_pos:         np.ndarray,
    direction_idx:    int,
    living_positions: list[Optional[np.ndarray]],  # None for dead units
    unit_idx:         int,
    terrain,
    map_size:         int,
) -> tuple[Optional[np.ndarray], str]:
    """
    Attempt to move unit in the given direction.

    Returns (new_pos, "ok") or (None, reason_string).
    """
    new_pos = unit_pos + DIRECTIONS[direction_idx]

    if not in_bounds(new_pos, map_size):
        return None, "out_of_bounds"
    if not terrain.is_passable(new_pos):
        return None, "impassable"
    for i, p in enumerate(living_positions):
        if i != unit_idx and p is not None and np.array_equal(new_pos, p):
            return None, "occupied"

    return new_pos.copy(), "ok"


# ── Combat ────────────────────────────────────────────────────────────────────

def resolve_attack(
    attacker_type: UnitType,
    target_pos:    np.ndarray,
    terrain,
    rng,           # numpy Generator (env.np_random)
) -> float:
    """
    Roll damage for one attack.

    Damage = base_damage × U(0.8, 1.2) × terrain_defense_multiplier.
    Hills give the defender a 0.5× reduction (see terrain.py).
    """
    stats = UNIT_STATS[attacker_type]
    defense_mult = terrain.get_combat_multiplier(target_pos)
    return float(stats.base_damage * rng.uniform(0.8, 1.2) * defense_mult)
