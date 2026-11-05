#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Varredura da Fronteira de Pareto no benchmark BARN (300 mundos em GPU) para a
# politica multiobjetivo MOPPO (Jackal) sob discretizacao regular do simplex Delta^2.
#
# Referencias Oficiais:
# - Alegre, L. N. et al., "AMOR: Adapting Multi-Objective Reinforcement Learning
#   for Character Animation and Locomotion", ACM TOG / SIGGRAPH 2025 (Fig. 4).
# - Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", IEEE RA-L / ICRA 2021.
# - Perille, D. et al., "BARN: A Benchmark for Autonomous Robot Navigation",
#   IEEE SSRR 2020.
# ==============================================================================

import argparse
import csv
import glob
import json
import math
import os

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Varredura de preferencias no simplex Delta^2 para a politica MOPPO Jackal no benchmark BARN."
)
parser.add_argument(
    "--task",
    type=str,
    default="RLNav-Jackal-BARN-MOPPO-v0",
    help="ID da tarefa Gym (padrao: RLNav-Jackal-BARN-MOPPO-v0)",
)
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho para o checkpoint .pt ou 'latest'")
parser.add_argument("--num_envs", type=int, default=50, help="Numero de ambientes paralelos em GPU")
parser.add_argument(
    "--split",
    type=str,
    choices=["test", "train", "all"],
    default="test",
    help="Divisao APPLR: 'test' (mundos 250..299), 'train' (0..249) ou 'all' (0..299)",
)
parser.add_argument("--world_start", type=int, default=None, help="Indice inicial do mundo BARN (sobrescreve split)")
parser.add_argument("--world_end", type=int, default=None, help="Indice final exclusivo do mundo BARN")
parser.add_argument(
    "--grid_step",
    type=float,
    default=0.1,
    help="Passo de discretizacao do simplex Delta^2 (padrao: 0.1 -> 66 preferencias)",
)
parser.add_argument(
    "--preferences",
    type=str,
    nargs="*",
    default=None,
    help="Lista explicita de preferencias 'w0,w1,w2' (sobrescreve grid_step)",
)
parser.add_argument(
    "--max_preferences",
    type=int,
    default=None,
    help="Limite maximo de preferencias a avaliar (util para smoke tests)",
)
parser.add_argument(
    "--collision_threshold",
    type=float,
    default=0.00,
    help="Limiar de folga minima do chassi em metros para colisao (0.00 = contato fisico)",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="logs/pareto_sweep_barn",
    help="Diretorio para salvar relatorios CSV e JSON",
)
parser.add_argument(
    "--compute_morl_metrics",
    action="store_true",
    default=True,
    help="Calcula metricas formais de MORL (Expected Utility e Maximum Utility Loss)",
)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

import rl_nav.tasks.nav.config.jackal  # noqa: F401
from rl_nav.tasks.nav.barn_loader import (
    BARN_TEST_WORLDS,
    BARN_TRAIN_WORLDS,
    NUM_BARN_WORLDS,
    compute_applr_traversal_time,
    compute_barn_navigation_metric,
    load_barn_dataset_tensors,
)
from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalBarnMOPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg, JackalBarnMOPPOEnvCfg


def resolve_checkpoint(checkpoint_arg: str) -> str:
    if checkpoint_arg != "latest" and os.path.exists(checkpoint_arg):
        return os.path.abspath(checkpoint_arg)

    exp_dirs = ["jackal_barn_moppo", "jackal_nav_moppo"]
    models = []
    for exp_dir in exp_dirs:
        models.extend(glob.glob(os.path.abspath(f"logs/rsl_rl/{exp_dir}/*/model_*.pt")))
    models = sorted(models, key=os.path.getmtime)
    if not models:
        raise FileNotFoundError(
            f"Nenhum checkpoint encontrado em logs/rsl_rl/{exp_dirs[0]}. Treine o modelo primeiro."
        )
    return models[-1]


def generate_simplex_grid(step: float = 0.1) -> list[tuple[float, float, float]]:
    n = int(round(1.0 / step))
    points = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            w0 = round(i * step, 4)
            w1 = round(j * step, 4)
            w2 = round(1.0 - w0 - w1, 4)
            points.append((w0, w1, w2))
    return points


def parse_preference_list(raw_prefs: list[str]) -> list[tuple[float, float, float]]:
    parsed = []
    for s in raw_prefs:
        parts = [float(x.strip()) for x in s.split(",")]
        if len(parts) != 3:
            raise ValueError(f"Preferencia invalida: {s}. Esperado formato 'w0,w1,w2'.")
        total = sum(parts)
        if total <= 0:
            raise ValueError(f"Soma da preferencia deve ser positiva: {s}")
        norm = tuple(round(p / total, 4) for p in parts)
        parsed.append(norm)
    return parsed


def main() -> None:
    resume_path = resolve_checkpoint(args_cli.checkpoint)
    print(f"[INFO] Checkpoint resolvido: {resume_path}")

    if args_cli.split == "test":
        default_start, default_end = BARN_TEST_WORLDS[0], BARN_TEST_WORLDS[1] + 1
    elif args_cli.split == "train":
        default_start, default_end = BARN_TRAIN_WORLDS[0], BARN_TRAIN_WORLDS[1] + 1
    else:
        default_start, default_end = 0, NUM_BARN_WORLDS

    raw_start = args_cli.world_start if args_cli.world_start is not None else default_start
    raw_end = args_cli.world_end if args_cli.world_end is not None else default_end
    world_start = max(0, min(NUM_BARN_WORLDS - 1, raw_start))
    world_end = max(world_start + 1, min(NUM_BARN_WORLDS, raw_end))
    trial_worlds = list(range(world_start, world_end))

    if args_cli.preferences is not None:
        preferences = parse_preference_list(args_cli.preferences)
    else:
        preferences = generate_simplex_grid(args_cli.grid_step)

    if args_cli.max_preferences is not None and args_cli.max_preferences > 0:
        preferences = preferences[: args_cli.max_preferences]

    num_envs = min(args_cli.num_envs, len(trial_worlds))
    os.makedirs(args_cli.output_dir, exist_ok=True)
    dataset = load_barn_dataset_tensors(device=args_cli.device)

    env_cfg = JackalBarnMOPPOEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.terminations.collision.params["collision_threshold"] = args_cli.collision_threshold

    env = ManagerBasedRLEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    agent_cfg = JackalBarnMOPPORunnerCfg()
    installed_version = check_rsl_rl_version()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    runner = create_rsl_rl_runner(vec_env, agent_cfg)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=args_cli.device)

    step_dt = env.step_dt
    max_steps = env.max_episode_length
    num_batches = math.ceil(len(trial_worlds) / num_envs)

    trials_csv = os.path.join(args_cli.output_dir, "pareto_sweep_trials.csv")
    summary_csv = os.path.join(args_cli.output_dir, "pareto_sweep_summary.csv")
    summary_json = os.path.join(args_cli.output_dir, "pareto_sweep_summary.json")

    trial_fieldnames = [
        "pref_idx",
        "w0",
        "w1",
        "w2",
        "world_idx",
        "success",
        "collided",
        "timeout",
        "actual_time_s",
        "applr_time_s",
        "optimal_path_m",
        "nav_metric",
    ]
    summary_fieldnames = [
        "pref_idx",
        "w0",
        "w1",
        "w2",
        "trials",
        "success_rate",
        "collision_rate",
        "timeout_rate",
        "avg_time_s",
        "avg_applr_time_s",
        "avg_nav_metric",
    ]

    with open(trials_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=trial_fieldnames).writeheader()
    with open(summary_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=summary_fieldnames).writeheader()

    all_summaries = []

    print(
        f"[INFO] Iniciando varredura de Pareto: {len(preferences)} preferencias x "
        f"{len(trial_worlds)} mundos (total: {len(preferences) * len(trial_worlds)} episodios)."
    )

    for pref_idx, pref in enumerate(preferences):
        pref_arr = np.asarray(pref, dtype=np.float32)
        pref_tensor = torch.tensor(pref_arr, device=args_cli.device, dtype=torch.float32)
        env.fixed_preference_vector = pref_tensor

        pref_records = []

        for batch_idx in range(num_batches):
            batch_slice = trial_worlds[batch_idx * num_envs : (batch_idx + 1) * num_envs]
            valid_count = len(batch_slice)
            padded_worlds = list(batch_slice) + [batch_slice[-1]] * (num_envs - valid_count)

            env.fixed_barn_world_ids = torch.tensor(padded_worlds, device=args_cli.device, dtype=torch.long)
            env.reset()
            obs = vec_env.get_observations()

            completed = torch.zeros(num_envs, device=args_cli.device, dtype=torch.bool)
            ep_steps = torch.zeros(num_envs, device=args_cli.device, dtype=torch.long)
            ep_success = torch.zeros(num_envs, device=args_cli.device, dtype=torch.bool)
            ep_collided = torch.zeros(num_envs, device=args_cli.device, dtype=torch.bool)

            for _ in range(max_steps):
                if torch.all(completed[:valid_count]):
                    break

                with torch.inference_mode():
                    actions = policy(obs)

                obs, _, dones, _ = vec_env.step(actions)
                active = ~completed
                ep_steps[active] += 1

                newly_done = (dones > 0) & active
                if torch.any(newly_done):
                    tm = env.termination_manager
                    succ = tm.get_term("target_reached")
                    coll = tm.get_term("collision") | tm.get_term("impact") | tm.get_term("root_height")
                    ep_success[newly_done] = succ[newly_done]
                    ep_collided[newly_done] = coll[newly_done]
                    completed[newly_done] = True

            for i in range(valid_count):
                w_idx = batch_slice[i]
                succ_flag = bool(ep_success[i].item())
                coll_flag = bool(ep_collided[i].item())
                timeout_flag = not (succ_flag or coll_flag)
                actual_time_s = float(ep_steps[i].item()) * step_dt
                applr_time_s = compute_applr_traversal_time(
                    success=succ_flag,
                    actual_time_s=actual_time_s,
                    max_time_s=50.0,
                    penalty_s=20.0,
                )
                opt_len_m = float(dataset.optimal_path_lengths[w_idx].item())
                nav_score = compute_barn_navigation_metric(
                    success=succ_flag,
                    actual_time_s=actual_time_s,
                    optimal_path_length_m=opt_len_m,
                )
                pref_records.append({
                    "pref_idx": pref_idx,
                    "w0": pref[0],
                    "w1": pref[1],
                    "w2": pref[2],
                    "world_idx": w_idx,
                    "success": int(succ_flag),
                    "collided": int(coll_flag),
                    "timeout": int(timeout_flag),
                    "actual_time_s": round(actual_time_s, 4),
                    "applr_time_s": round(applr_time_s, 4),
                    "optimal_path_m": round(opt_len_m, 4),
                    "nav_metric": round(nav_score, 4),
                })

        with open(trials_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=trial_fieldnames).writerows(pref_records)

        summary_row = {
            "pref_idx": pref_idx,
            "w0": pref[0],
            "w1": pref[1],
            "w2": pref[2],
            "trials": len(pref_records),
            "success_rate": round(float(np.mean([r["success"] for r in pref_records])), 4),
            "collision_rate": round(float(np.mean([r["collided"] for r in pref_records])), 4),
            "timeout_rate": round(float(np.mean([r["timeout"] for r in pref_records])), 4),
            "avg_time_s": round(float(np.mean([r["actual_time_s"] for r in pref_records])), 4),
            "avg_applr_time_s": round(float(np.mean([r["applr_time_s"] for r in pref_records])), 4),
            "avg_nav_metric": round(float(np.mean([r["nav_metric"] for r in pref_records])), 4),
        }
        all_summaries.append(summary_row)

        with open(summary_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=summary_fieldnames).writerow(summary_row)

        print(
            f"[{pref_idx + 1:2d}/{len(preferences)}] w=[{pref[0]:.2f}, {pref[1]:.2f}, {pref[2]:.2f}] | "
            f"Succ: {summary_row['success_rate'] * 100:5.1f}% | "
            f"Coll: {summary_row['collision_rate'] * 100:5.1f}% | "
            f"Time: {summary_row['avg_time_s']:5.2f}s | "
            f"APPLR: {summary_row['avg_applr_time_s']:5.2f}s | "
            f"Metric: {summary_row['avg_nav_metric']:.4f}"
        )

    best_by_metric = max(all_summaries, key=lambda s: s["avg_nav_metric"])
    best_by_success = max(all_summaries, key=lambda s: s["success_rate"])
    best_by_applr = min(all_summaries, key=lambda s: s["avg_applr_time_s"])

    morl_metrics_dict = {}
    if args_cli.compute_morl_metrics and len(all_summaries) > 0:
        from rl_nav.utils.morl_metrics import expected_utility, maximum_utility_loss

        # Vetor multiobjetivo BARN: [J0: Metrica Nav (S_BARN), J1: Seguranca (1 - Colisao), J2: Sucesso]
        returns_t = torch.tensor(
            [[s["avg_nav_metric"], 1.0 - s["collision_rate"], s["success_rate"]] for s in all_summaries],
            dtype=torch.float32,
        )
        grid_t = torch.tensor([[s["w0"], s["w1"], s["w2"]] for s in all_summaries], dtype=torch.float32)
        eu_val = expected_utility(returns_t, grid_t)
        mul_val = maximum_utility_loss(returns_t, returns_t, grid_t)
        morl_metrics_dict = {"expected_utility": eu_val, "maximum_utility_loss": mul_val}

    final_report = {
        "task": args_cli.task,
        "checkpoint": resume_path,
        "split": args_cli.split,
        "worlds": f"{world_start}..{world_end - 1}",
        "num_preferences": len(preferences),
        "total_trials": len(preferences) * len(trial_worlds),
        "morl_metrics": morl_metrics_dict,
        "best_by_metric": best_by_metric,
        "best_by_success": best_by_success,
        "best_by_applr_time": best_by_applr,
        "summaries": all_summaries,
    }

    with open(summary_json, "w") as f:
        json.dump(final_report, f, indent=2)

    print("\n" + "=" * 80)
    print(f"[RESUMO DA VARREDURA PARETO BARN - {len(preferences)} PREFERENCIAS]")
    if morl_metrics_dict:
        print(f"Metricas MORL (Alegre et al., 2026): Expected Utility={morl_metrics_dict['expected_utility']:.4f} | MUL={morl_metrics_dict['maximum_utility_loss']:.4f}")
    print(f"Melhor por Metrica BARN: w=[{best_by_metric['w0']}, {best_by_metric['w1']}, {best_by_metric['w2']}] -> Metric={best_by_metric['avg_nav_metric']:.4f}, Succ={best_by_metric['success_rate']*100:.1f}%, APPLR={best_by_metric['avg_applr_time_s']:.2f}s")
    print(f"Melhor por Sucesso:     w=[{best_by_success['w0']}, {best_by_success['w1']}, {best_by_success['w2']}] -> Succ={best_by_success['success_rate']*100:.1f}%, Coll={best_by_success['collision_rate']*100:.1f}%, Metric={best_by_success['avg_nav_metric']:.4f}")
    print(f"Melhor por Tempo APPLR:  w=[{best_by_applr['w0']}, {best_by_applr['w1']}, {best_by_applr['w2']}] -> APPLR={best_by_applr['avg_applr_time_s']:.2f}s, Succ={best_by_applr['success_rate']*100:.1f}%")
    print(f"[INFO] Relatorios salvos em:\n  - {trials_csv}\n  - {summary_csv}\n  - {summary_json}")
    print("=" * 80)

    simulation_app.close()


if __name__ == "__main__":
    main()
