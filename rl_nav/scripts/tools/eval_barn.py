#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Avaliador em lote paralelizado em GPU para os 300 mundos do benchmark BARN
# (Benchmark for Autonomous Robot Navigation - UT Austin) no NVIDIA Isaac Lab.
#
# Referencias Oficiais:
# - Perille, D., Truong, A., Xiao, X., & Stone, P., "Benchmarking Metric Ground
#   Navigation", IEEE SSRR 2020.
# - Xiao, X. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", IEEE RA-L / ICRA 2021.
# - Protocolo de avaliacao oficial: https://github.com/Daffan/the-barn-challenge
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

parser = argparse.ArgumentParser(description="Avalia politicas de navegacao do Jackal nos 300 mundos do benchmark BARN em GPU.")
parser.add_argument("--task", type=str, default="RLNav-Jackal-BARN-MOPPO-v0", help="ID da tarefa Gym (RLNav-Jackal-BARN-MOPPO-v0 ou RLNav-Jackal-BARN-v0)")
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho para o checkpoint .pt, 'latest' ou 'none'")
parser.add_argument("--num_envs", type=int, default=30, help="Numero de mundos BARN avaliados simultaneamente em GPU")
parser.add_argument(
    "--split",
    type=str,
    choices=["test", "train", "all"],
    default="test",
    help="Divisao de mundos do APPLR: 'test' (50 mundos: 250..299), 'train' (250 mundos: 0..249) ou 'all' (300 mundos: 0..299)",
)
parser.add_argument("--world_start", type=int, default=None, help="Sobrescreve o indice inicial do mundo BARN (0..299)")
parser.add_argument("--world_end", type=int, default=None, help="Sobrescreve o indice final do mundo BARN (exclusivo, 1..300)")
parser.add_argument("--runs_per_world", type=int, default=1, help="Quantidade de episodios avaliados por mundo BARN")
parser.add_argument("--preference", type=float, nargs=3, default=[0.3333, 0.3333, 0.3334], help="Vetor de preferencias w = [w0, w1, w2] para MOPPO")
parser.add_argument("--collision_threshold", type=float, default=0.00, help="Limiar de folga minima do chassi em metros para considerar colisao (0.00 = contato fisico real)")
parser.add_argument("--disable_dwa", action="store_true", help="Desativa a camada analitica de velocidades admissiveis (DWA).")
parser.add_argument("--output_dir", type=str, default="logs/barn_eval", help="Diretorio para salvar relatorios CSV e JSON")
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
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
from rl_nav.tasks.nav.barn_hlp_env import JackalBarnHLPEnv
from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalBarnMOPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.agents.rsl_rl_ppo_cfg import JackalBarnPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg, JackalBarnEnvCfg, JackalBarnMOPPOEnvCfg
from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg


def resolve_checkpoint(checkpoint_arg: str, is_moppo: bool, is_hlp: bool = False) -> str | None:
    if checkpoint_arg.lower() == "none":
        return None
    if checkpoint_arg != "latest" and os.path.exists(checkpoint_arg):
        return os.path.abspath(checkpoint_arg)

    if is_hlp:
        exp_dirs = ["jackal_barn_hlp"]
    elif is_moppo:
        exp_dirs = ["jackal_barn_moppo", "jackal_nav_moppo"]
    else:
        exp_dirs = ["jackal_barn_ppo", "jackal_nav"]

    models = []
    for exp_dir in exp_dirs:
        models.extend(glob.glob(os.path.abspath(f"logs/rsl_rl/{exp_dir}/*/model_*.pt")))
        models.extend(glob.glob(os.path.abspath(f"rl_nav/logs/rsl_rl/{exp_dir}/*/model_*.pt")))
    models = sorted(models, key=os.path.getmtime)
    if not models:
        raise FileNotFoundError(
            f"Nenhum checkpoint encontrado em logs/rsl_rl/{exp_dirs[0]}. Treine o modelo ou passe --checkpoint none."
        )
    return models[-1]


def main() -> None:
    is_hlp = "HLP" in args_cli.task
    is_moppo = "MOPPO" in args_cli.task
    resume_path = resolve_checkpoint(args_cli.checkpoint, is_moppo=is_moppo, is_hlp=is_hlp)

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
    trial_worlds = [w for w in range(world_start, world_end) for _ in range(max(1, args_cli.runs_per_world))]
    num_envs = min(args_cli.num_envs, len(trial_worlds))

    os.makedirs(args_cli.output_dir, exist_ok=True)
    dataset = load_barn_dataset_tensors(device=args_cli.device)

    if is_hlp:
        env_cfg = JackalBarnHLPEnvCfg()
    elif is_moppo:
        env_cfg = JackalBarnMOPPOEnvCfg()
    else:
        env_cfg = JackalBarnEnvCfg()

    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.terminations.collision.params["collision_threshold"] = args_cli.collision_threshold

    if args_cli.disable_dwa:
        if hasattr(env_cfg.actions, "diff_drive"):
            env_cfg.actions.diff_drive.enable_dwa_filter = False
        if hasattr(env_cfg, "diff_drive_cfg"):
            env_cfg.diff_drive_cfg.enable_dwa_filter = False

    if is_hlp:
        env = JackalBarnHLPEnv(cfg=env_cfg)
    else:
        env = ManagerBasedRLEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    if is_hlp:
        agent_cfg = JackalBarnHLPPPORunnerCfg()
    elif is_moppo:
        agent_cfg = JackalBarnMOPPORunnerCfg()
    else:
        agent_cfg = JackalBarnPPORunnerCfg()
    installed_version = check_rsl_rl_version()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    runner = create_rsl_rl_runner(vec_env, agent_cfg)

    if resume_path is not None:
        print(f"[INFO] Carregando checkpoint: {resume_path}")
        runner.load(resume_path)
    else:
        print("[INFO] Executando com pesos nao treinados (--checkpoint none).")

    policy = runner.get_inference_policy(device=args_cli.device)

    if is_moppo:
        pref = np.asarray(args_cli.preference, dtype=np.float32)
        pref = pref / max(float(np.sum(pref)), 1e-6)
        pref_tensor = torch.tensor(pref, device=args_cli.device, dtype=torch.float32)
        env.fixed_preference_vector = pref_tensor

    step_dt = env.step_dt * getattr(env, "macro_decimation", 1)
    max_steps = env.max_episode_length

    num_batches = math.ceil(len(trial_worlds) / num_envs)
    records = []

    print(
        f"[INFO] Avaliando {len(trial_worlds)} episodios BARN "
        f"(mundos {world_start}..{world_end - 1}) em {num_batches} lotes de {num_envs} ambientes..."
    )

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
                if is_hlp and hasattr(env, "last_macro_success"):
                    ep_success[newly_done] = env.last_macro_success[newly_done]
                    ep_collided[newly_done] = env.last_macro_collision[newly_done]
                else:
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
            records.append({
                "world_idx": w_idx,
                "success": int(succ_flag),
                "collided": int(coll_flag),
                "timeout": int(timeout_flag),
                "actual_time_s": round(actual_time_s, 4),
                "applr_time_s": round(applr_time_s, 4),
                "optimal_path_m": round(opt_len_m, 4),
                "nav_metric": round(nav_score, 4),
            })

        print(f"  -> Lote [{batch_idx + 1}/{num_batches}] concluido ({len(records)}/{len(trial_worlds)} episodios).")

    trials_csv = os.path.join(args_cli.output_dir, "barn_trials.csv")
    with open(trials_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "task": args_cli.task,
        "checkpoint": resume_path,
        "split": args_cli.split,
        "worlds_evaluated": f"{world_start}..{world_end - 1}",
        "total_trials": len(records),
        "avg_success_rate": round(float(np.mean([r["success"] for r in records])), 4),
        "avg_collision_rate": round(float(np.mean([r["collided"] for r in records])), 4),
        "avg_timeout_rate": round(float(np.mean([r["timeout"] for r in records])), 4),
        "avg_time_s": round(float(np.mean([r["actual_time_s"] for r in records])), 4),
        "avg_applr_time_s": round(float(np.mean([r["applr_time_s"] for r in records])), 4),
        "avg_barn_nav_metric": round(float(np.mean([r["nav_metric"] for r in records])), 4),
    }

    summary_json = os.path.join(args_cli.output_dir, "barn_summary.json")
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[RESUMO BARN] APPLR Traversal Time: {summary['avg_applr_time_s']:.2f}s | "
        f"Avg Time: {summary['avg_time_s']:.2f}s | "
        f"Avg Metric: {summary['avg_barn_nav_metric']:.4f} | "
        f"Avg Success: {summary['avg_success_rate'] * 100:.1f}% | "
        f"Avg Collision: {summary['avg_collision_rate'] * 100:.1f}% | "
        f"Avg Timeout: {summary['avg_timeout_rate'] * 100:.1f}%"
    )
    print(f"[INFO] Resultados salvos em: {trials_csv} e {summary_json}")

    simulation_app.close()


if __name__ == "__main__":
    main()
