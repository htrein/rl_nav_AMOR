#!/usr/bin/env python3
"""Fronteira de Pareto da LLP no simplex, no estilo da Fig. 4 do AMOR (Alegre et al., SIGGRAPH 2025).

Eixos com maior = melhor: episodios sem colisao (seguranca) e sem tempo esgotado (progresso). Le os
barn_summary.json do eval_barn.py em <raiz>/final_s<seed>/<pasta> e plota a media entre seeds.
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from rl_nav.utils.barn_analysis import non_dominated

LLP_DIRS = ["llp_velocidade", "llp_seguranca", "llp_suavidade", "llp_balanceado", "llp_w_*"]
AXES = ["sem_colisao", "sem_timeout"]
UNIFORM = (0.33, 0.33, 0.33)
VERTEX_LABELS = {
    (1.0, 0.0, 0.0): ("velocidade", (-7, 0), "right"),
    (0.0, 1.0, 0.0): ("segurança", (-7, 0), "right"),
    (0.0, 0.0, 1.0): ("suavidade", (7, -3), "left"),
}
COLOR_MOPPO, COLOR_PPO, COLOR_HLP, EDGE = "#2a6fdb", "#e07b00", "#3d3d3d", "#1a1a1a"


def load(root: str, pattern: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(root, "final_s*", pattern, "barn_summary.json")):
        with open(path) as f:
            summary = json.load(f)
        rows.append({
            "preferencia": tuple(round(x, 2) for x in summary["preference"]) if summary.get("preference") else None,
            "sem_colisao": 100 * (1 - summary["avg_collision_rate"]),
            "sem_timeout": 100 * (1 - summary["avg_timeout_rate"]),
        })
    if not rows:
        raise SystemExit(f"Nenhuma avaliacao em {root}/final_s*/{pattern}")
    return pd.DataFrame(rows)


def mean_over_seeds(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(runs["preferencia"], dropna=False)
    return grouped[AXES].mean().join(grouped["preferencia"].first())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="logs/barn_eval")
    parser.add_argument("--output", default="media/pareto_barn.pdf")
    args = parser.parse_args()

    llp = mean_over_seeds(pd.concat([load(args.root, d) for d in LLP_DIRS], ignore_index=True))
    # non_dominated minimiza; os dois eixos aqui sao maximizados.
    on_front = non_dominated(-llp[AXES], AXES)
    front = llp[on_front].sort_values("sem_colisao")
    print(llp.assign(fronteira=on_front).round(1).to_string())

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.scatter(llp.loc[~on_front, "sem_colisao"], llp.loc[~on_front, "sem_timeout"], s=30, color=COLOR_MOPPO,
               alpha=0.3, lw=0, label="MOPPO, $\\mathbf{w}$ dominado")
    ax.plot(front["sem_colisao"], front["sem_timeout"], color=COLOR_MOPPO, lw=1, alpha=0.5, zorder=1)
    ax.scatter(front["sem_colisao"], front["sem_timeout"], s=45, color=COLOR_MOPPO, edgecolor=EDGE, lw=0.7,
               zorder=2, label="MOPPO, fronteira de Pareto")
    uniform = llp[llp["preferencia"] == UNIFORM].iloc[0]
    ax.scatter(uniform["sem_colisao"], uniform["sem_timeout"], marker="X", s=70, color=COLOR_MOPPO, edgecolor=EDGE,
               lw=0.7, zorder=3, label="MOPPO, $\\mathbf{w}$ uniforme")
    for _, row in llp.iterrows():
        if row["preferencia"] in VERTEX_LABELS:
            text, offset, align = VERTEX_LABELS[row["preferencia"]]
            ax.annotate(text, (row["sem_colisao"], row["sem_timeout"]), xytext=offset, textcoords="offset points",
                        fontsize=8, ha=align, va="center")
    for pattern, label, color, marker in (("ppo", "PPO", COLOR_PPO, "s"), ("hlp", "AMOR-Nav (HLP + LLP)", COLOR_HLP, "^")):
        ref = mean_over_seeds(load(args.root, pattern)).iloc[0]
        ax.scatter(ref["sem_colisao"], ref["sem_timeout"], marker=marker, s=50, color=color, edgecolor=EDGE,
                   lw=0.7, zorder=3, label=label)
    ax.set_xlabel("Segurança: episódios sem colisão (%)")
    ax.set_ylabel("Progresso: episódios\nsem tempo esgotado (%)")
    ax.grid(color="#e5e5e5", lw=0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output)
    print(f"[INFO] Figura salva em {args.output}")


if __name__ == "__main__":
    main()
