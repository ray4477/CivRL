"""
Generate a static presentation screenshot of the hex map with units.

Saves a PNG — no window required.

Usage:
    uv run python display.py                     # saves map.png
    uv run python display.py --out slide.png
    uv run python display.py --seed 7            # different terrain
    uv run python display.py --show              # open window instead
"""

import argparse
import math
import os
import sys

import numpy as np
import pygame

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'single_agent'))
from terrain import MapManager

HERE = os.path.dirname(os.path.abspath(__file__))

# ── Scene definition ──────────────────────────────────────────────────────────
MAP_SIZE    = 3          # size=3 → 19 tiles
SCREEN_SIZE = 700
HEX_RADIUS  = 55

# (q, r, team, unit_type, label, hp_frac)
UNITS = [
    (0,  0, 0, "archer", "A0-W", 1.0),
    # (-1, -2, 0, "warrior",  "A1-A", 1.0),
    ( 2, -1, 1, "warrior", "B0-W", 1.0),
    ( 1,  1, 1, "warrior", "B1-W", 1.0),
]
ACTIVE_UNIT = 0   # yellow border on this unit index

# ── Colors ────────────────────────────────────────────────────────────────────
BG_COLOR      = (18, 18, 28)
HEX_BORDER    = (0, 0, 0)
TEAM_COLORS   = [
    [(30,  30, 200), (80, 130, 255), (30, 80, 180)],
    [(200, 30,  30), (255, 100,  80), (180, 50, 30)],
]
ACTIVE_COLOR  = (255, 220, 0)
HP_BG         = (160, 0,   0)
HP_FG         = (0,   200, 0)
LABEL_COLOR   = (255, 255, 255)
LEGEND_BG     = (0, 0, 0, 180)


def hex_to_pixel(q, r, cx, cy, radius):
    x = radius * (3 / 2 * q)
    y = radius * (math.sqrt(3) / 2 * q + math.sqrt(3) * r)
    return int(x + cx), int(y + cy)


def hex_corners(cx, cy, radius):
    return [
        (cx + radius * math.cos(math.pi / 3 * k),
         cy + radius * math.sin(math.pi / 3 * k))
        for k in range(6)
    ]


def draw_map(surface, terrain, units, active_idx, center):
    cx, cy = center
    pygame.font.init()
    font_label = pygame.font.SysFont("Arial", 15, bold=True)
    font_type  = pygame.font.SysFont("Arial", 20, bold=True)

    # ── Hexes ────────────────────────────────────────────────────────────────
    unit_positions = {(u[0], u[1]): i for i, u in enumerate(units)}

    for q in range(-MAP_SIZE, MAP_SIZE + 1):
        for r in range(-MAP_SIZE, MAP_SIZE + 1):
            if abs(q + r) > MAP_SIZE:
                continue
            px, py = hex_to_pixel(q, r, cx, cy, HEX_RADIUS)
            t = terrain.get_terrain([q, r])
            color = terrain.get_color(t)

            # Tint hex if a unit occupies it
            if (q, r) in unit_positions:
                idx  = unit_positions[(q, r)]
                team = units[idx][2]
                color = TEAM_COLORS[team][idx % 3]

            pts = hex_corners(px, py, HEX_RADIUS - 1)
            pygame.draw.polygon(surface, color, pts)
            pygame.draw.polygon(surface, HEX_BORDER, pts, 1)

            # Terrain label on empty tiles
            if (q, r) not in unit_positions:
                if t == MapManager.MOUNTAIN:
                    lbl = font_label.render("▲", True, (180, 180, 180))
                    surface.blit(lbl, lbl.get_rect(center=(px, py)))
                elif t == MapManager.HILL:
                    lbl = font_label.render("◆", True, (180, 130, 80))
                    surface.blit(lbl, lbl.get_rect(center=(px, py)))

    # ── Units (drawn on top so nothing overdaws markers) ─────────────────────
    BAR_W, BAR_H = 48, 6

    for i, (q, r, team, utype, label, hp_frac) in enumerate(units):
        px, py = hex_to_pixel(q, r, cx, cy, HEX_RADIUS)

        # Active unit: bright hex border
        if i == active_idx:
            pts = hex_corners(px, py, HEX_RADIUS - 1)
            pygame.draw.polygon(surface, ACTIVE_COLOR, pts, 3)

        # Unit-type shape
        if utype == "archer":
            pygame.draw.circle(surface, (255, 255, 255), (px, py),
                               int(HEX_RADIUS * 0.40), 3)
        else:
            sq = int(HEX_RADIUS * 0.32)
            pygame.draw.rect(surface, (255, 255, 255),
                             (px - sq, py - sq, sq * 2, sq * 2), 3)

        # HP bar
        bx = px - BAR_W // 2
        by = py - HEX_RADIUS - 16
        pygame.draw.rect(surface, HP_BG, (bx, by, BAR_W, BAR_H))
        pygame.draw.rect(surface, HP_FG, (bx, by, int(BAR_W * hp_frac), BAR_H))

        # Unit label
        lbl_surf = font_label.render(label, True, LABEL_COLOR)
        surface.blit(lbl_surf, lbl_surf.get_rect(center=(px, by - 10)))

    # ── Legend ────────────────────────────────────────────────────────────────
    font_lg = pygame.font.SysFont("Arial", 14, bold=True)
    legend_items = [
        ((30, 30, 200),   "Team A"),
        ((200, 30, 30),   "Team B"),
        (terrain.get_color(MapManager.FLAT),     "Flat"),
        (terrain.get_color(MapManager.HILL),     "Hill"),
        (terrain.get_color(MapManager.MOUNTAIN), "Mountain (impassable)"),
    ]
    lx, ly = 12, SCREEN_SIZE - 12 - len(legend_items) * 22 - 8
    pad = 8
    legend_h = len(legend_items) * 22 + pad * 2
    legend_w = 210

    legend_surf = pygame.Surface((legend_w, legend_h), pygame.SRCALPHA)
    legend_surf.fill((0, 0, 0, 160))
    surface.blit(legend_surf, (lx, ly))

    for j, (color, text) in enumerate(legend_items):
        ey = ly + pad + j * 22 + 5
        pygame.draw.rect(surface, color, (lx + pad, ey, 16, 14))
        txt = font_lg.render(text, True, (230, 230, 230))
        surface.blit(txt, (lx + pad + 22, ey))

    # ── Title ─────────────────────────────────────────────────────────────────
    font_title = pygame.font.SysFont("Arial", 18, bold=True)
    title = font_title.render(
        "CivRL — Hex Combat",
        True, (210, 210, 210))
    surface.blit(title, (12, 10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",  default=os.path.join(HERE, "map.png"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", action="store_true", help="Open a window instead of saving")
    args = parser.parse_args()

    np.random.seed(args.seed)
    terrain = MapManager(MAP_SIZE)

    if not args.show:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    if args.show:
        screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))
        pygame.display.set_caption("CivRL Map Preview")
    else:
        pygame.display.set_mode((1, 1), pygame.NOFRAME)

    surface = pygame.Surface((SCREEN_SIZE, SCREEN_SIZE))
    surface.fill(BG_COLOR)

    center = (SCREEN_SIZE // 2, SCREEN_SIZE // 2)
    draw_map(surface, terrain, UNITS, ACTIVE_UNIT, center)

    if args.show:
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type in (pygame.QUIT,) or (
                        event.type == pygame.KEYDOWN and
                        event.key in (pygame.K_q, pygame.K_ESCAPE)):
                    running = False
    else:
        pygame.image.save(surface, args.out)
        print(f"Saved → {args.out}")

    pygame.quit()


if __name__ == "__main__":
    main()
