"""
Pit two checkpoints against each other to evaluate training progress.

Usage:
    uv run python training_comp_enjoy.py --model-b checkpoints/ckpt_00100000.pt

    Team A loads actor_a from --model-a (default: latest.pt)
    Team B loads actor_b from --model-b (default: same as --model-a)

Auto-play mode (default):
    uv run python training_comp_enjoy.py --model-b checkpoints/ckpt_00100000.pt --delay 0.3

Step-by-step mode:
    uv run python training_comp_enjoy.py --model-b checkpoints/ckpt_00100000.pt --step

Controls (step mode):
    Space / →   advance one step
    R           skip to next episode
    Q / Esc     quit
"""

import argparse
import os
import time

import pygame
import torch
import yaml

from civ_marl_env import CivMARLEnv
from networks import ActorNet

HERE = os.path.dirname(os.path.abspath(__file__))

ACTION_NAMES = {
    0: "MOVE +Q",  1: "MOVE +Q-R", 2: "MOVE -R",
    3: "MOVE -Q",  4: "MOVE -Q+R", 5: "MOVE +R",
    6: "ATK slot-0 (nearest)",
    7: "ATK slot-1 (2nd)",
    8: "ATK slot-2 (3rd)",
    9: "WAIT",
}


def wait_for_key(env) -> str:
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_SPACE, pygame.K_RIGHT):
                    return "step"
                if event.key == pygame.K_r:
                    return "skip"
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    return "quit"


def draw_hud_overlay(env, step_info: str, label_a: str, label_b: str):
    if env.window is None:
        return
    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.SysFont("Arial", 13, bold=True)

    lines = [
        f"A: {label_a}  vs  B: {label_b}",
        step_info,
        "Space/→ next step   R skip episode   Q/Esc quit",
    ]

    panel_h = len(lines) * 20 + 10
    panel   = pygame.Surface((env.screen_size, panel_h), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 160))

    for idx, line in enumerate(lines):
        surf = font.render(line, True, (255, 255, 180))
        panel.blit(surf, (8, 5 + idx * 20))

    env.window.blit(panel, (0, env.screen_size - panel_h))
    pygame.display.update()


def load_actor(path: str, key: str, obs_dim: int, action_dim: int,
               hidden: list, device: torch.device) -> ActorNet:
    net = ActorNet(obs_dim=obs_dim, action_dim=action_dim, hidden=hidden).to(device)
    ckpt = torch.load(path, map_location=device)
    net.load_state_dict(ckpt[key])
    net.eval()
    return net


def main():
    latest = os.path.join(HERE, "checkpoints", "latest.pt")

    parser = argparse.ArgumentParser()
    parser.add_argument("--config",        default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--model-a",       default=latest,
                        help="Checkpoint for Team A (loads actor_a key)")
    parser.add_argument("--model-b",       default=None,
                        help="Checkpoint for Team B (loads actor_b key). "
                             "Defaults to --model-a.")
    parser.add_argument("--episodes",      type=int,   default=5)
    parser.add_argument("--delay",         type=float, default=0.30)
    parser.add_argument("--step",          action="store_true")
    parser.add_argument("--no-render",     action="store_true",
                        help="Disable rendering for fast headless evaluation")
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    model_a = args.model_a
    model_b = args.model_b or model_a

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sc  = cfg["scenario"]
    net = cfg["network"]

    device = torch.device("cpu")

    render_mode = None if args.no_render else "human"
    env = CivMARLEnv(
        team_a=sc["team_a"],
        team_b=sc["team_b"],
        map_size=sc["map_size"],
        max_steps=sc["max_steps"],
        render_mode=render_mode,
    )
    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.n

    actor_a = load_actor(model_a, "actor_a", obs_dim, action_dim, net["actor_hidden"], device)
    actor_b = load_actor(model_b, "actor_b", obs_dim, action_dim, net["actor_hidden"], device)

    label_a = os.path.basename(model_a)
    label_b = os.path.basename(model_b)
    print(f"\nTeam A ({label_a}) vs Team B ({label_b})\n")

    wins  = [0, 0]
    draws = 0
    quit_early = False

    for ep in range(args.episodes):
        if quit_early:
            break

        obs, info = env.reset()
        team_reward = [0.0, 0.0]
        print(f"\n{'='*55}")
        print(f"Episode {ep + 1}/{args.episodes}")
        print(f"{'='*55}")

        skip_episode = False

        for step_num in range(sc["max_steps"]):
            if skip_episode or quit_early:
                break

            cu    = env.current_unit
            actor = actor_a if env._team(cu) == 0 else actor_b

            mask   = env.action_masks()
            mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
            with torch.no_grad():
                obs_t  = torch.from_numpy(obs).unsqueeze(0).to(device)
                dist   = actor(obs_t, mask_t)
                action = dist.probs.argmax(dim=-1) if args.deterministic else dist.sample()

            unit_label  = env.unit_labels[cu]
            action_name = ACTION_NAMES.get(action.item(), str(action.item()))
            step_info   = f"Step {step_num + 1}  [{unit_label}]  →  {action_name}"

            obs, reward, terminated, truncated, _ = env.step(action.item())
            team_reward[env._team(cu)] += reward

            if not args.no_render:
                print(step_info)

            if args.no_render:
                pass
            elif args.step:
                draw_hud_overlay(env, step_info, label_a, label_b)
                key = wait_for_key(env)
                if key == "quit":
                    quit_early = True
                elif key == "skip":
                    skip_episode = True
            else:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_early = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            quit_early = True
                        elif event.key == pygame.K_r:
                            skip_episode = True
                if args.delay > 0:
                    time.sleep(args.delay)

            if terminated or truncated:
                if terminated:
                    winning_team = env._team(cu)
                    wins[winning_team] += 1
                    winner_label = label_a if winning_team == 0 else label_b
                    result = (f"Result: {'Team A' if winning_team == 0 else 'Team B'} wins! "
                              f"({winner_label})  "
                              f"(A: {team_reward[0]:.1f}, B: {team_reward[1]:.1f})")
                else:
                    draws += 1
                    a_hp = sum(env.hp[i] for i in range(env.team_a) if env.alive[i])
                    b_hp = sum(env.hp[i] for i in range(env.team_a, env.n_units) if env.alive[i])
                    result = f"Result: Draw — A HP: {int(a_hp)}, B HP: {int(b_hp)}"

                print(result)

                if args.step:
                    draw_hud_overlay(env, result + "   (Space for next episode)", label_a, label_b)
                    key = wait_for_key(env)
                    if key == "quit":
                        quit_early = True
                else:
                    time.sleep(1.5)
                break

    print(f"\n{'='*55}")
    print(f"Results over {args.episodes} episodes:")
    print(f"  Team A ({label_a}) wins : {wins[0]}")
    print(f"  Team B ({label_b}) wins : {wins[1]}")
    print(f"  Draws                   : {draws}")
    print(f"{'='*55}")

    env.close()


if __name__ == "__main__":
    main()
