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
# - Xu, Z. et al., "APPLR: Adaptive Planner Parameter Learning from
#   Reinforcement", IEEE ICRA 2021.
# - Protocolo de avaliacao oficial: https://github.com/Daffan/the-barn-challenge
# ==============================================================================

import argparse
import csv
import glob
import json
import math
import os
import subprocess
from datetime import datetime

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Avalia politicas de navegacao do Jackal nos 300 mundos do benchmark BARN em GPU.")
parser.add_argument("--task", type=str, default="RLNav-Jackal-BARN-MOPPO-v0", help="ID da tarefa Gym (RLNav-Jackal-BARN-MOPPO-v0 ou RLNav-Jackal-BARN-v0)")
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho para o checkpoint .pt, 'latest' ou 'none'")
parser.add_argument("--llp_checkpoint", type=str, default="", help="Checkpoint da LLP congelada (obrigatorio para a tarefa HLP)")
parser.add_argument("--num_envs", type=int, default=30, help="Numero de mundos BARN avaliados simultaneamente em GPU")
parser.add_argument(
    "--split",
    type=str,
    choices=["test", "train", "all"],
    default="test",
    help="Divisao de mundos do APPLR: 'test' (50 mundos sorteados), 'train' (os outros 250) ou 'all' (300)",
)
parser.add_argument("--world_start", type=int, default=None, help="Sobrescreve o indice inicial do mundo BARN (0..299)")
parser.add_argument("--world_end", type=int, default=None, help="Sobrescreve o indice final do mundo BARN (exclusivo, 1..300)")
parser.add_argument("--runs_per_world", type=int, default=40, help="Episodios por mundo BARN (40, como no APPLR)")
parser.add_argument("--preference", type=float, nargs=3, default=[0.3333, 0.3333, 0.3334], help="Vetor de preferencias w = [w0, w1, w2] para MOPPO")
parser.add_argument("--collision_threshold", type=float, default=0.00, help="Limiar de folga minima do chassi em metros para considerar colisao (0.00 = contato fisico real)")
parser.add_argument(
    "--enable_dwa",
    action="store_true",
    help="Ablacao hibrida: ativa o filtro DWA e a recuperacao sobre os comandos da politica (desligados por padrao).",
)
parser.add_argument("--seed", type=int, default=42, help="Semente do ambiente e do torch")
parser.add_argument(
    "--friction",
    type=float,
    default=None,
    help="Fixa o atrito das rodas (e zera a carga extra); por padrao usa a mesma randomizacao do treino",
)
parser.add_argument("--step_log", action="store_true", help="Salva um CSV por passo de controle (velocidades, folga e w_t)")
parser.add_argument(
    "--macro_decimation", type=int, default=None, help="Passos da LLP por decisao da HLP; use o mesmo valor do treino"
)
parser.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help="Diretorio de saida; por padrao logs/barn_eval/<tarefa>_<checkpoint>_<timestamp>",
)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.utils.math as math_utils
from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

import rl_nav.tasks.nav.config.jackal  # noqa: F401
from rl_nav.tasks.nav.barn_loader import (
    select_barn_worlds,
    compute_applr_traversal_time,
    compute_barn_navigation_metric,
    load_barn_dataset_tensors,
)
from rl_nav.tasks.nav.barn_hlp_env import JackalBarnHLPEnv
from rl_nav.tasks.nav.mdp.terminations import FAILURE_TERMS, episode_outcome
from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.agents.moppo_cfg import JackalBarnMOPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.agents.rsl_rl_ppo_cfg import JackalBarnPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg, JackalBarnMOPPOEnvCfg, JackalBarnPPOEnvCfg
from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg
from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint
from rl_nav.utils.motion_metrics import MotionStats
from rl_nav.tasks.nav.mdp.actions import diff_drive_term


def git_revision() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"]) != 0
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"
    return f"{commit}{'-dirty' if dirty else ''}"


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
    if is_hlp and not args_cli.llp_checkpoint:
        raise SystemExit("--llp_checkpoint e obrigatorio para a tarefa HLP (a HLP so e valida sobre a LLP em que foi treinada).")
    torch.manual_seed(args_cli.seed)

    worlds = select_barn_worlds(args_cli.split, args_cli.world_start, args_cli.world_end)
    trial_worlds = [w for w in worlds for _ in range(max(1, args_cli.runs_per_world))]
    num_envs = min(args_cli.num_envs, len(trial_worlds))

    world_range_overridden = args_cli.world_start is not None or args_cli.world_end is not None
    split_label = "custom" if world_range_overridden else args_cli.split
    output_dir = args_cli.output_dir or os.path.join(
        "logs",
        "barn_eval",
        f"{args_cli.task}_{os.path.splitext(os.path.basename(resume_path or 'none'))[0]}_"
        f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
    )
    os.makedirs(output_dir, exist_ok=True)
    dataset = load_barn_dataset_tensors(device=args_cli.device)

    if is_hlp:
        env_cfg = JackalBarnHLPEnvCfg()
    elif is_moppo:
        env_cfg = JackalBarnMOPPOEnvCfg()
    else:
        env_cfg = JackalBarnPPOEnvCfg()

    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.terminations.collision.params["collision_threshold"] = args_cli.collision_threshold

    drive_cfg = env_cfg.diff_drive_cfg if is_hlp else env_cfg.actions.diff_drive
    drive_cfg.enable_dwa_filter = args_cli.enable_dwa
    drive_cfg.enable_recovery = args_cli.enable_dwa
    if is_hlp:
        env_cfg.llp_checkpoint_path = os.path.abspath(args_cli.llp_checkpoint)
        if args_cli.macro_decimation is not None:
            env_cfg.macro_decimation = args_cli.macro_decimation
    if args_cli.friction is not None:
        friction_params = env_cfg.events.wheel_friction.params
        friction_params["static_friction_range"] = (args_cli.friction, args_cli.friction)
        friction_params["dynamic_friction_range"] = (args_cli.friction, args_cli.friction)
        env_cfg.events.payload_mass.params["mass_distribution_params"] = (0.0, 0.0)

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
    robot = env.scene["robot"]
    lidar = env.scene.sensors["lidar"]
    max_steps = env.max_episode_length

    num_batches = math.ceil(len(trial_worlds) / num_envs)
    records = []

    print(
        f"[INFO] Avaliando {len(trial_worlds)} episodios BARN "
        f"({len(worlds)} mundos) em {num_batches} lotes de {num_envs} ambientes..."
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
        ep_failure_term = [""] * num_envs
        ep_time_s = torch.zeros(num_envs, device=args_cli.device)
        # Suavidade sobre o comando aplicado, que e o que a politica controla; a velocidade medida da base
        # carrega a vibracao do contato roda-chao do skid-steer e fica como metrica secundaria.
        motion = MotionStats(num_envs, dt_s=env.step_dt, device=args_cli.device)
        measured_motion = MotionStats(num_envs, dt_s=env.step_dt, device=args_cli.device)
        pref_sum = torch.zeros(num_envs, 3, device=args_cli.device)
        running = torch.ones(num_envs, device=args_cli.device, dtype=torch.bool)
        step_rows = []

        def sample_motion(mask: torch.Tensor) -> None:
            vel = torch.stack([robot.data.root_lin_vel_b.torch[:, 0], robot.data.root_ang_vel_b.torch[:, 2]], dim=-1)
            command = diff_drive_term(env).processed_actions[:, :2]
            # Sem obstaculo ao alcance a folga e indefinida; vale o alcance maximo do LiDAR.
            max_range = lidar.cfg.max_distance
            clearance = torch.nan_to_num(compute_lidar_clearance_to_footprint(lidar, robot), nan=max_range).clamp(max=max_range)
            motion.update(command, clearance, mask)
            measured_motion.update(vel, clearance, mask)
            w_t = env.preference_action.processed_actions if is_hlp else None
            if w_t is not None:
                pref_sum[mask] += w_t[mask]
            if args_cli.step_log:
                local_xy = robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
                yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w.torch)[2]
                local_goal = env._barn_cached_local_goal
                for i in mask[:valid_count].nonzero().flatten().tolist():
                    row = {
                        "world_idx": batch_slice[i],
                        "trial": batch_idx * num_envs + i,
                        "t_s": round(float(motion.steps[i].item()) * env.step_dt, 3),
                        "v_mps": round(float(vel[i, 0]), 4),
                        "omega_radps": round(float(vel[i, 1]), 4),
                        "clearance_m": round(float(clearance[i]), 4),
                        "x_m": round(float(local_xy[i, 0]), 3),
                        "y_m": round(float(local_xy[i, 1]), 3),
                        "yaw_rad": round(float(yaw[i]), 4),
                        "cmd_v": round(float(command[i, 0]), 4),
                        "cmd_w": round(float(command[i, 1]), 4),
                        "goal_lx": round(float(local_goal[i, 0]), 3),
                        "goal_ly": round(float(local_goal[i, 1]), 3),
                    }
                    if w_t is not None:
                        row.update({f"w{k}": round(float(w_t[i, k]), 4) for k in range(3)})
                    step_rows.append(row)

        if is_hlp:
            # Amostra a cada micro-passo de 0.04 s, antes do reset, e para no fim do episodio.
            def micro_step_callback(_action, succ, coll, time_out):
                ended = succ | coll | time_out
                running.copy_(running & ~completed)
                sample_motion(running & ~ended)
                running.copy_(running & ~ended)

            env.micro_step_callback = micro_step_callback

        for _ in range(max_steps):
            if torch.all(completed[:valid_count]):
                break

            with torch.inference_mode():
                actions = policy(obs)

            obs, _, dones, _ = vec_env.step(actions)
            active = ~completed
            ep_steps[active] += 1

            newly_done = (dones > 0) & active
            if not is_hlp:
                sample_motion(active & ~newly_done)
            if torch.any(newly_done):
                if is_hlp:
                    ep_success[newly_done] = env.last_macro_success[newly_done]
                    ep_collided[newly_done] = env.last_macro_collision[newly_done]
                    ep_time_s[newly_done] = env.last_episode_time_s[newly_done]
                else:
                    succ, coll = episode_outcome(env.termination_manager)
                    ep_success[newly_done] = succ[newly_done]
                    ep_collided[newly_done] = coll[newly_done]
                    for name in FAILURE_TERMS:
                        if name in env.termination_manager.active_terms:
                            hit = env.termination_manager.get_term(name) & newly_done & coll
                            for i in hit.nonzero().flatten().tolist():
                                ep_failure_term[i] = ep_failure_term[i] or name
                    ep_time_s[newly_done] = ep_steps[newly_done].float() * step_dt
                completed[newly_done] = True


        for i in range(valid_count):
            w_idx = batch_slice[i]
            succ_flag = bool(ep_success[i].item())
            coll_flag = bool(ep_collided[i].item())
            timeout_flag = not (succ_flag or coll_flag)
            actual_time_s = float(ep_time_s[i].item())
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
                "failure_term": ep_failure_term[i],
                "actual_time_s": round(actual_time_s, 4),
                "applr_time_s": round(applr_time_s, 4),
                "optimal_path_m": round(opt_len_m, 4),
                "nav_metric": round(nav_score, 4),
                "rms_jerk_lin": round(float(motion.rms_jerk()[i, 0]), 4),
                "rms_jerk_ang": round(float(motion.rms_jerk()[i, 1]), 4),
                "rms_jerk_lin_medido": round(float(measured_motion.rms_jerk()[i, 0]), 4),
                "rms_jerk_ang_medido": round(float(measured_motion.rms_jerk()[i, 1]), 4),
                "low_clearance_frac": round(float(motion.low_clearance_fraction()[i]), 4),
            })
            if is_hlp:
                mean_w = pref_sum[i] / motion.steps[i].clamp(min=1.0)
                records[-1].update({f"mean_w{k}": round(float(mean_w[k]), 4) for k in range(3)})

        if args_cli.step_log and step_rows:
            steps_csv = os.path.join(output_dir, "barn_steps.csv")
            write_header = not os.path.exists(steps_csv)
            with open(steps_csv, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
                if write_header:
                    writer.writeheader()
                writer.writerows(step_rows)

        print(f"  -> Lote [{batch_idx + 1}/{num_batches}] concluido ({len(records)}/{len(trial_worlds)} episodios).")

    trials_csv = os.path.join(output_dir, "barn_trials.csv")
    with open(trials_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    def mean_of(key: str) -> float:
        # A velocidade medida da base pode vir NaN do simulador em tentativas isoladas; elas ficam de fora.
        return round(float(np.nanmean([r[key] for r in records])), 4)

    summary = {
        "task": args_cli.task,
        "checkpoint": resume_path,
        "llp_checkpoint": os.path.abspath(args_cli.llp_checkpoint) if is_hlp else None,
        "preference": [float(x) for x in pref] if is_moppo else None,
        "enable_dwa": args_cli.enable_dwa,
        "wheel_friction": args_cli.friction if args_cli.friction is not None else "randomizado (treino)",
        "seed": args_cli.seed,
        "git_revision": git_revision(),
        "split": split_label,
        "worlds_evaluated": worlds,
        "runs_per_world": max(1, args_cli.runs_per_world),
        "total_trials": len(records),
        "avg_success_rate": round(float(np.mean([r["success"] for r in records])), 4),
        "avg_collision_rate": round(float(np.mean([r["collided"] for r in records])), 4),
        "avg_timeout_rate": round(float(np.mean([r["timeout"] for r in records])), 4),
        "avg_time_s": round(float(np.mean([r["actual_time_s"] for r in records])), 4),
        "avg_applr_time_s": round(float(np.mean([r["applr_time_s"] for r in records])), 4),
        "avg_barn_nav_metric": mean_of("nav_metric"),
        "avg_rms_jerk_lin": mean_of("rms_jerk_lin"),
        "avg_rms_jerk_ang": mean_of("rms_jerk_ang"),
        "avg_rms_jerk_lin_medido": mean_of("rms_jerk_lin_medido"),
        "avg_rms_jerk_ang_medido": mean_of("rms_jerk_ang_medido"),
        "avg_low_clearance_frac": mean_of("low_clearance_frac"),
    }

    summary_json = os.path.join(output_dir, "barn_summary.json")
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
