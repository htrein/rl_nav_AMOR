#!/usr/bin/env python3
"""Agrega avaliacoes do eval_barn.py (uma pasta por seed) numa tabela unica de resultados.

Agrupa as pastas por configuracao (tarefa, DWA, preferencia, atrito) e reporta media e
desvio padrao entre seeds. Os numeros da documentacao devem vir apenas desta tabela.
"""

import argparse
import glob
import json
import os

import pandas as pd

from rl_nav.utils.barn_analysis import (
    preference_by_clearance,
    safety_clearance_correlation,
    success_by_difficulty,
    successful_steps,
)

SUMMARY_METRICS = {
    "avg_success_rate": "sucesso",
    "avg_collision_rate": "colisao",
    "avg_timeout_rate": "timeout",
    "avg_applr_time_s": "T_APPLR_s",
    "avg_barn_nav_metric": "S_BARN",
    "avg_rms_jerk_lin": "jerk_lin",
    "avg_rms_jerk_ang": "jerk_ang",
    "avg_low_clearance_frac": "folga_baixa",
}


def load_run(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "barn_summary.json")) as f:
        summary = json.load(f)
    row = {
        "tarefa": summary["task"].removesuffix("-v0").removeprefix("RLNav-Jackal-BARN").lstrip("-") or "PPO",
        "dwa": summary["enable_dwa"],
        "preferencia": tuple(round(x, 2) for x in summary["preference"]) if summary.get("preference") else None,
        "atrito": summary.get("wheel_friction"),
        "split": summary["split"],
        "pasta": run_dir,
    }
    row.update({name: summary[key] for key, name in SUMMARY_METRICS.items()})

    trials = pd.read_csv(os.path.join(run_dir, "barn_trials.csv"))
    for label, rate in success_by_difficulty(trials).items():
        row[f"sucesso_{label}"] = rate

    steps_csv = os.path.join(run_dir, "barn_steps.csv")
    if os.path.exists(steps_csv):
        steps = successful_steps(pd.read_csv(steps_csv), trials)
        if "w1" in steps:
            row["rho_w1_folga"], row["p_w1_folga"] = safety_clearance_correlation(steps)
            for zone, weights in preference_by_clearance(steps).iterrows():
                row.update({f"{col}_{zone}": value for col, value in weights.items()})
    return row


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", help="Pastas de saida do eval_barn.py (aceita glob)")
    parser.add_argument("--output", default="logs/barn_results", help="Prefixo dos arquivos .csv e .md gerados")
    args = parser.parse_args()

    run_dirs = sorted({d for pattern in args.run_dirs for d in glob.glob(pattern)})
    if not run_dirs:
        raise SystemExit("Nenhuma pasta de avaliacao encontrada.")
    runs = pd.DataFrame([load_run(d) for d in run_dirs])

    group_cols = ["tarefa", "dwa", "preferencia", "atrito", "split"]
    metric_cols = [c for c in runs.columns if c not in group_cols + ["pasta"]]
    grouped = runs.fillna({"preferencia": "-"}).groupby(group_cols, dropna=False)[metric_cols]
    table = grouped.mean().join(grouped.std().add_suffix("_std")).join(grouped.size().rename("seeds"))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    runs.to_csv(f"{args.output}_por_seed.csv", index=False)
    table.to_csv(f"{args.output}.csv")
    with open(f"{args.output}.md", "w") as f:
        f.write(to_markdown(table.round(3).reset_index()))
    print(table.round(3).to_string())
    print(f"[INFO] Tabelas salvas em {args.output}.csv, {args.output}.md e {args.output}_por_seed.csv")


if __name__ == "__main__":
    main()
