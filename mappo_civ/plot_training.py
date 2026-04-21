"""
Plot training metrics from a saved pickle file.

Usage:
    uv run python plot_training.py
    uv run python plot_training.py --metrics checkpoints/metrics.pkl
    uv run python plot_training.py --save training_curves.png
"""

import argparse
import os
import pickle

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

HERE = os.path.dirname(os.path.abspath(__file__))


def smooth(values: list, window: int = 20) -> np.ndarray:
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad = np.pad(arr, (window // 2, window - window // 2 - 1), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def rolling_win_rate(winners: list, window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(winners)
    decided = arr[arr != -1]
    if len(decided) == 0:
        return np.array([]), np.array([])
    rate = np.array([
        (decided[max(0, i - window):i + 1] == 0).mean()
        for i in range(len(decided))
    ])
    return np.arange(len(rate)), rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default=os.path.join(HERE, "checkpoints", "metrics.pkl"))
    parser.add_argument("--save",    default=None, help="Save figure to this path instead of showing")
    parser.add_argument("--smooth",  type=int, default=20, help="Smoothing window")
    args = parser.parse_args()

    from metrics import TrainingMetrics
    m = TrainingMetrics.load(args.metrics)

    ts    = np.array(m.timesteps)
    ts_up = np.array(m.update_timesteps)

    fig = plt.figure(figsize=(16, 10), tight_layout=True)
    fig.suptitle("MAPPO Training Curves", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(3, 3, figure=fig)

    # ── 1. Episode reward per team ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(ts, smooth(m.ep_reward_a, args.smooth), color="steelblue",  label="Team A (smooth)")
    ax.plot(ts, smooth(m.ep_reward_b, args.smooth), color="tomato",     label="Team B (smooth)")
    ax.plot(ts, m.ep_reward_a, alpha=0.2, color="steelblue")
    ax.plot(ts, m.ep_reward_b, alpha=0.2, color="tomato")
    ax.axhline(0, color="gray", lw=0.5, ls="--")
    ax.set_title("Episode Reward per Team")
    ax.set_xlabel("Timestep")
    ax.legend()

    # ── 2. Win rate (rolling) ─────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ep_idx, wr = rolling_win_rate(m.winners, window=50)
    if len(wr):
        ax2.plot(ep_idx, wr, color="steelblue")
        ax2.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax2.fill_between(ep_idx, 0.5, wr, where=wr >= 0.5,
                         alpha=0.2, color="steelblue", label="A ahead")
        ax2.fill_between(ep_idx, wr, 0.5, where=wr < 0.5,
                         alpha=0.2, color="tomato",    label="B ahead")
    ax2.set_ylim(0, 1)
    ax2.set_title("Team A Win Rate (rolling 50)")
    ax2.set_xlabel("Episode")
    ax2.legend(fontsize=8)

    # ── 3. Episode length ─────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(ts, smooth(m.ep_lengths, args.smooth), color="orchid")
    ax3.plot(ts, m.ep_lengths, alpha=0.15, color="orchid")
    ax3.set_title("Episode Length")
    ax3.set_xlabel("Timestep")

    # ── 4. Actor loss ─────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(ts_up, smooth(m.actor_loss_a, args.smooth), color="steelblue", label="A")
    ax4.plot(ts_up, smooth(m.actor_loss_b, args.smooth), color="tomato",    label="B")
    ax4.set_title("Actor Loss (PPO surrogate)")
    ax4.set_xlabel("Timestep")
    ax4.legend()

    # ── 5. Critic loss ────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(ts_up, smooth(m.critic_loss_a, args.smooth), color="steelblue", label="A")
    ax5.plot(ts_up, smooth(m.critic_loss_b, args.smooth), color="tomato",    label="B")
    ax5.set_title("Critic Loss (MSE vs returns)")
    ax5.set_xlabel("Timestep")
    ax5.legend()

    # ── 6. Entropy ────────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.plot(ts_up, smooth(m.entropy_a, args.smooth), color="steelblue", label="A")
    ax6.plot(ts_up, smooth(m.entropy_b, args.smooth), color="tomato",    label="B")
    ax6.set_title("Policy Entropy")
    ax6.set_xlabel("Timestep")
    ax6.legend()

    # ── 7. Reward A vs B scatter (who won each episode?) ─────────────────────
    ax7 = fig.add_subplot(gs[2, 1:])
    colors = ["steelblue" if w == 0 else "tomato" if w == 1 else "gray"
              for w in m.winners]
    ax7.scatter(m.ep_reward_a, m.ep_reward_b, c=colors, alpha=0.3, s=10)
    ax7.axline((0, 0), slope=1, color="gray", lw=0.8, ls="--")
    ax7.set_xlabel("Team A episode reward")
    ax7.set_ylabel("Team B episode reward")
    ax7.set_title("Reward Scatter (blue=A wins, red=B wins)")

    if args.save:
        plt.savefig(args.save, dpi=150)
        print(f"Saved → {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
