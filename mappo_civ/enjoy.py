"""
Watch a trained MAPPO model play.

Auto-play mode (default):
    uv run python enjoy.py --delay 0.3

Step-by-step mode:
    uv run python enjoy.py --step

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
    """
    Block until the user presses a recognised key.
    Pumps pygame events so the window stays responsive.
    Returns 'step', 'skip', or 'quit'.
    """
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


def draw_hud_overlay(env, step_info: str):
    """
    Render a semi-transparent info panel at the bottom of the screen
    showing what just happened and the key bindings.
    """
    if env.window is None:
        return

    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.SysFont("Arial", 13, bold=True)

    lines = [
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default=os.path.join(HERE, "config.yaml"))
    parser.add_argument("--model",        default=os.path.join(HERE, "checkpoints", "latest.pt"))
    parser.add_argument("--episodes",     type=int,   default=1)
    parser.add_argument("--delay",        type=float, default=0.30,
                        help="Seconds between steps in auto-play mode")
    parser.add_argument("--step",         action="store_true",
                        help="Step-by-step mode: press Space/→ to advance")
    parser.add_argument("--deterministic", action="store_true", default=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sc  = cfg["scenario"]
    net = cfg["network"]

    device = torch.device("cpu")

    env = CivMARLEnv(
        team_a=sc["team_a"],
        team_b=sc["team_b"],
        map_size=sc["map_size"],
        max_steps=sc["max_steps"],
        render_mode="human",
    )
    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.n

    def load_actor(key: str) -> ActorNet:
        net_obj = ActorNet(obs_dim=obs_dim, action_dim=action_dim, hidden=net["actor_hidden"]).to(device)
        ckpt = torch.load(args.model, map_location=device)
        net_obj.load_state_dict(ckpt[key])
        net_obj.eval()
        return net_obj

    actor_a = load_actor("actor_a")
    actor_b = load_actor("actor_b")

    wins  = [0, 0]
    draws = 0
    quit_early = False



    for ep in range(args.episodes):
        if quit_early:
            break

        obs, _ = env.reset()
        team_reward = [0.0, 0.0]
        print(f"\n{'='*55}")
        print(f"Episode {ep + 1}/{args.episodes}  "
              f"({'v'.join(str(len(t)) for t in [sc['team_a'], sc['team_b']])})")
        print(f"{'='*55}")

        skip_episode = False

        for step_num in range(sc["max_steps"]):
            if skip_episode or quit_early:
                break

            cu    = env.current_unit
            actor = actor_a if env._team(cu) == 0 else actor_b

            # ── Pick action ──────────────────────────────────────────────────
            with torch.no_grad():
                obs_t  = torch.from_numpy(obs).unsqueeze(0).to(device)
                dist   = actor(obs_t)
                action = dist.probs.argmax(dim=-1) if args.deterministic else dist.sample()

            # Build info string before step (unit label is from current state)
            unit_label  = env.unit_labels[cu]
            action_name = ACTION_NAMES.get(action.item(), str(action.item()))
            step_info   = f"Step {step_num + 1}  [{unit_label}]  →  {action_name}"

            obs, reward, terminated, truncated, _ = env.step(action.item())
            team_reward[env._team(cu)] += reward

            print(step_info)
            #temporrary press enter to continue
            if step_num == 0:
                input("Press Enter to continue...")

            # ── Pause / advance ───────────────────────────────────────────────
            if args.step:
                draw_hud_overlay(env, step_info)
                key = wait_for_key(env)
                if key == "quit":
                    quit_early = True
                elif key == "skip":
                    skip_episode = True
            else:
                # Auto-play: pump events so window doesn't freeze
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        quit_early = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            quit_early = True
                        elif event.key == pygame.K_r:
                            skip_episode = True
                time.sleep(args.delay)

            if terminated or truncated:
                if terminated:
                    winning_team = env._team(cu)
                    wins[winning_team] += 1
                    label = "Team A" if winning_team == 0 else "Team B"
                    result = (f"Result: {label} wins!  "
                              f"(A: {team_reward[0]:.1f}, B: {team_reward[1]:.1f})")
                else:
                    draws += 1
                    a_hp = sum(env.hp[i] for i in range(env.team_a) if env.alive[i])
                    b_hp = sum(env.hp[i] for i in range(env.team_a, env.n_units) if env.alive[i])
                    result = f"Result: Draw — A HP: {int(a_hp)}, B HP: {int(b_hp)}"

                print(result)

                if args.step:
                    draw_hud_overlay(env, result + "   (Space for next episode)")
                    key = wait_for_key(env)
                    if key == "quit":
                        quit_early = True
                else:
                    time.sleep(1.5)
                break

    input("Press Enter to continue...")

    print(f"\n{'='*55}")
    print(f"Results over {args.episodes} episodes:")
    print(f"  Team A wins : {wins[0]}")
    print(f"  Team B wins : {wins[1]}")
    print(f"  Draws       : {draws}")
    print(f"{'='*55}")

    env.close()



if __name__ == "__main__":
    main()
