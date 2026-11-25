#!/usr/bin/env python3
"""Desenha mundos do BARN vistos de cima, como carregados pelo simulador, para o relatorio."""

import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from rl_nav.tasks.nav.barn_loader import (
    BARN_CYLINDER_RADIUS,
    BARN_GOAL_XY,
    BARN_START_XY,
    load_barn_dataset_tensors,
)
from rl_nav.tasks.nav.mdp.clearance import JACKAL_HALF_LENGTH_M, JACKAL_HALF_WIDTH_M

# Paredes de contencao de barn_env_cfg.py: (centro_x, centro_y, largura, altura).
WALLS = [(0.0, -6.425, 4.50, 0.15), (-2.175, -1.70, 0.15, 9.60), (2.175, -1.70, 0.15, 9.60)]


def draw_world(ax, dataset, world: int) -> None:
    count = int(dataset.cylinder_counts[world])
    for x, y in dataset.cylinder_positions_local[world, :count, :2].tolist():
        ax.add_patch(Circle((x, y), BARN_CYLINDER_RADIUS, color="#b22222"))
    for cx, cy, w, h in WALLS:
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, color="#1f4e9c"))
    path = dataset.reference_paths_local[world].numpy()
    ax.plot(path[:, 0], path[:, 1], color="#e0a800", lw=1.2)
    # O Jackal parte voltado para +y, entao o comprimento fica no eixo y.
    ax.add_patch(
        Rectangle(
            (BARN_START_XY[0] - JACKAL_HALF_WIDTH_M, BARN_START_XY[1] - JACKAL_HALF_LENGTH_M),
            2 * JACKAL_HALF_WIDTH_M,
            2 * JACKAL_HALF_LENGTH_M,
            color="black",
        )
    )
    ax.plot(*BARN_GOAL_XY, marker="*", color="#2e8b57", ms=12)
    ax.set_title(f"Mundo {world}")
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-4.2, 7.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, nargs="+", default=[0, 99, 199, 299])
    parser.add_argument("--output", default="media/barn_mundos.pdf")
    args = parser.parse_args()

    dataset = load_barn_dataset_tensors(device="cpu")
    fig, axes = plt.subplots(1, len(args.worlds), figsize=(2.2 * len(args.worlds), 4.6), sharey=True)
    for ax, world in zip(axes, args.worlds):
        draw_world(ax, dataset, world)
    axes[0].set_ylabel("y (m)")
    handles = [
        Patch(color="#b22222", label="cilindros (r = 0,075 m)"),
        Patch(color="#1f4e9c", label="paredes"),
        Line2D([], [], color="#e0a800", label="caminho de referência do dataset"),
        Patch(color="black", label="Jackal na partida (em escala)"),
        Line2D([], [], marker="*", color="#2e8b57", ls="", ms=10, label="alvo"),
    ]
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(args.output, bbox_inches="tight")
    print(f"[INFO] Figura salva em {args.output}")


if __name__ == "__main__":
    main()
