#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E FORMULACAO TEORICA (FIGURA 4 - AMOR, ACM SIGGRAPH 2025):
# Avaliacao rigorosa da Fronteira de Pareto (Pareto Front - PF) para a politica
# multiobjetivo MOPPO condicionada a preferencias w in Delta^K.
#
# Metodologia alinhada a Alegre et al. (SIGGRAPH 2025) e Yang et al. (NeurIPS 2019):
# 1. Retorno vetorial descontado de Bellman: J(w) = E[ sum_{t=0}^T gamma^t r_t ] (gamma = 0.99)
#    eliminando qualquer distorcao de horizonte/duracao do episodio.
# 2. Metricas fisicas e normalizadas no intervalo [0, 1] no padrao AMOR:
#    - Navigation Tracking: projecao de velocidade linear e avanco ao alvo.
#    - Safety Clearance: distancia normalizada aos obstaculos (1.0 = livre, 0.0 = colidindo).
#    - Smoothness: exp(- ||Delta a||_2^2) (suavidade analitica exponencial de acao).
# 3. Identificacao da Fronteira de Pareto 2D em cada plano de trade-off via dominancia
#    de Pareto, tracando a envolvente convexa sobre a nuvem de densidade dos rollouts.
# 4. Marcador 'X' para a configuracao de pesos uniformes w = [1/K, ..., 1/K].
# ==============================================================================

import argparse
import csv
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Avalia e plota a Fronteira de Pareto no padrao do artigo AMOR (SIGGRAPH 2025).")
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho para o checkpoint .pt ou 'latest'")
parser.add_argument("--num_envs", type=int, default=32, help="Numero de ambientes paralelos para avaliacao")
parser.add_argument("--episodes_per_pref", type=int, default=12, help="Minimo de episodios por vetor de preferencia")
parser.add_argument("--grid_step", type=float, default=0.2, help="Passo de discretizacao do simplex Delta^2 (ex.: 0.2 gera 21 combinacoes)")
parser.add_argument("--max_steps_per_pref", type=int, default=650, help="Passos maximos por preferencia antes de timeout")
parser.add_argument("--gamma", type=float, default=0.99, help="Fator de desconto de Bellman para retornos acumulados")
parser.add_argument("--output_dir", type=str, default="docs/media/pareto", help="Diretorio para salvar graficos e dados")
parser.add_argument("--compute_morl_metrics", action="store_true", default=True, help="Calcula metricas formais de MORL (Expected Utility e Maximum Utility Loss)")
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs.manager_based_rl_env import ManagerBasedRLEnv
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

import rl_nav.tasks.nav.config.husky
from rl_nav.tasks.nav.config.husky.agents.moppo_cfg import HuskyMOPPORunnerCfg
from rl_nav.tasks.nav.config.husky.env_cfg import HuskyNavMOPPOEnvCfg


def resolve_checkpoint(checkpoint_arg: str) -> str:
    """Localiza o checkpoint mais recente de treino MOPPO caso 'latest' seja informado."""
    if checkpoint_arg != "latest" and os.path.exists(checkpoint_arg):
        return os.path.abspath(checkpoint_arg)

    pattern = os.path.abspath("logs/rsl_rl/husky_nav_moppo/*/model_*.pt")
    models = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not models:
        raise FileNotFoundError(f"Nenhum modelo encontrado no padrao: {pattern}")
    return models[-1]


def generate_simplex_grid(step: float = 0.2) -> list[tuple[float, float, float]]:
    """Gera grade regular de vetores w = (w0, w1, w2) sobre o 2-simplex Delta^2."""
    grid = []
    n_steps = int(round(1.0 / step))
    for i in range(n_steps + 1):
        w0 = round(i * step, 4)
        for j in range(n_steps + 1 - i):
            w1 = round(j * step, 4)
            w2 = round(1.0 - w0 - w1, 4)
            if w2 >= -1e-6:
                grid.append((w0, w1, max(0.0, w2)))

    # Garante inclusao explicita do ponto uniforme w = (1/3, 1/3, 1/3)
    uniform_pref = (round(1.0 / 3.0, 4), round(1.0 / 3.0, 4), round(1.0 / 3.0, 4))
    if uniform_pref not in grid:
        grid.append(uniform_pref)

    return grid


def extract_2d_pareto_front(x_vals: np.ndarray, y_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extrai os pontos nao-dominados no plano 2D (maximizacao de X e Y).

    Retorna arrays ordenados por X crescente (onde Y sera estritamente decrescente),
    formando a curva continua da Fronteira de Pareto.
    """
    pts = np.column_stack((x_vals, y_vals))
    is_pareto = np.ones(len(pts), dtype=bool)

    for i in range(len(pts)):
        for j in range(len(pts)):
            if i != j and is_pareto[j]:
                # j domina i se j_x >= i_x e j_y >= i_y com pelo menos uma desigualdade estrita
                if (pts[j, 0] >= pts[i, 0] and pts[j, 1] >= pts[i, 1]) and (pts[j, 0] > pts[i, 0] or pts[j, 1] > pts[i, 1]):
                    is_pareto[i] = False
                    break

    pareto_pts = pts[is_pareto]
    if len(pareto_pts) == 0:
        return np.array([]), np.array([])

    # Ordena por X crescente
    order = np.argsort(pareto_pts[:, 0])
    return pareto_pts[order, 0], pareto_pts[order, 1]


def main():
    resume_path = resolve_checkpoint(args_cli.checkpoint)
    print(f"[INFO] Avaliando politica MOPPO: {resume_path}")
    print(f"[INFO] Ambientes: {args_cli.num_envs} | Desconto gamma: {args_cli.gamma}")

    os.makedirs(args_cli.output_dir, exist_ok=True)

    # 1. Inicializacao do ambiente vetorizado
    env_cfg = HuskyNavMOPPOEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # 2. Carregamento do modelo MOPPO
    agent_cfg = HuskyMOPPORunnerCfg()
    installed_version = check_rsl_rl_version()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=args_cli.device)

    # 3. Mapeamento dos termos de recompensa para os 3 objetivos
    obj_terms = {
        0: ["progress", "forward_vel", "target_reached", "alive"],
        1: [
            "safety_penalty",
            "speed_near_obstacle_penalty",
            "collision_penalty",
            "heading_penalty",
            "spin_penalty",
            "heading_alignment_penalty",
            "angular_velocity_penalty",
        ],
        2: ["action_rate", "action_rate_l2"],
    }

    preference_grid = generate_simplex_grid(args_cli.grid_step)
    print(f"[INFO] Avaliando {len(preference_grid)} preferencias no simplex...")

    # Estruturas para agregacao dos dados
    all_rollouts_bellman = []     # (J0, J1, J2) por rollout
    all_rollouts_amor = []        # (Nav, Safety, Smooth) por rollout
    all_rollouts_pref = []        # (w0, w1, w2)
    uniform_rollouts_bellman = []
    uniform_rollouts_amor = []

    pref_summary_records = []
    last_actions = torch.zeros(args_cli.num_envs, env.num_actions, device=args_cli.device)

    for idx, pref in enumerate(preference_grid):
        w0, w1, w2 = pref
        is_uniform = np.isclose(w0, 1.0 / 3.0, atol=0.01) and np.isclose(w1, 1.0 / 3.0, atol=0.01)
        tag = "[UNIFORM]" if is_uniform else ""
        print(f"[{idx+1:02d}/{len(preference_grid):02d}] Avaliando w = [{w0:.2f}, {w1:.2f}, {w2:.2f}] {tag}...")

        pref_tensor = torch.tensor([w0, w1, w2], device=args_cli.device, dtype=torch.float32)
        env.unwrapped.fixed_preference_vector = pref_tensor
        env.unwrapped.preference_vector = pref_tensor.unsqueeze(0).repeat(args_cli.num_envs, 1)

        obs = env.get_observations()
        last_actions.zero_()

        # Buffers vetorizados por ambiente
        step_in_ep = torch.zeros(args_cli.num_envs, device=args_cli.device, dtype=torch.float32)
        ep_gamma_returns = torch.zeros(args_cli.num_envs, 3, device=args_cli.device)
        ep_amor_metrics = torch.zeros(args_cli.num_envs, 3, device=args_cli.device)

        pref_collected_bellman = []
        pref_collected_amor = []
        pref_collected_success = []
        pref_collected_collision = []

        step_count = 0
        min_episodes = args_cli.episodes_per_pref

        while len(pref_collected_bellman) < min_episodes and step_count < args_cli.max_steps_per_pref:
            with torch.inference_mode():
                actions = policy(obs)

            # Calcula suavidade diferencial estilo AMOR: exp(- ||action - last_action||_2^2)
            action_diff = actions - last_actions
            smoothness_step = torch.exp(-torch.sum(torch.square(action_diff), dim=-1))
            last_actions.copy_(actions)

            obs, _, dones, extras = env.step(actions)
            step_count += 1

            # 1. Retorno de Bellman dos objetivos
            rm = env.unwrapped.reward_manager
            step_rewards = rm._step_reward
            term_names = rm._term_names

            step_obj = torch.zeros(args_cli.num_envs, 3, device=args_cli.device)
            for k, terms in obj_terms.items():
                for t in terms:
                    if t in term_names:
                        step_obj[:, k] += step_rewards[:, term_names.index(t)]

            discount = (args_cli.gamma ** step_in_ep).unsqueeze(-1)
            ep_gamma_returns += discount * step_obj

            # 2. Metricas normalizadas estilo AMOR
            # - Tracking Nav: velocidade frontal orientada normalizada em [0, 1]
            robot = env.unwrapped.scene["robot"]
            target = env.unwrapped.scene["target"]
            pos_diff_w = target.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
            dist = torch.norm(pos_diff_w, dim=-1, keepdim=True) + 1e-6
            unit_to_target = pos_diff_w / dist
            lin_vel_w = robot.data.root_lin_vel_w.torch[:, :2]
            v_progress = torch.clamp(torch.sum(lin_vel_w * unit_to_target, dim=-1), min=0.0, max=1.0)

            # - Safety Clearance: distancia minima no LiDAR normalizada em [0, 1] (1.0 = totalmente livre)
            lidar = env.unwrapped.scene.sensors["lidar"]
            diff = lidar.data.ray_hits_w.torch - lidar.data.pos_w.torch.unsqueeze(1)
            ray_dists = torch.norm(diff, dim=-1)
            min_lidar_d, _ = torch.min(ray_dists, dim=-1)
            safety_clearance = torch.clamp(min_lidar_d / 1.0, min=0.0, max=1.0)

            ep_amor_metrics[:, 0] += v_progress
            ep_amor_metrics[:, 1] += safety_clearance
            ep_amor_metrics[:, 2] += smoothness_step

            step_in_ep += 1.0

            done_indices = torch.nonzero(dones).squeeze(-1)
            if len(done_indices) > 0:
                for d_idx in done_indices.tolist():
                    ep_len = step_in_ep[d_idx].item()
                    if ep_len > 0:
                        b_ret = ep_gamma_returns[d_idx].cpu().numpy().tolist()
                        a_met = (ep_amor_metrics[d_idx] / ep_len).cpu().numpy().tolist()

                        pref_collected_bellman.append(b_ret)
                        pref_collected_amor.append(a_met)

                        all_rollouts_bellman.append(b_ret)
                        all_rollouts_amor.append(a_met)
                        all_rollouts_pref.append([w0, w1, w2])

                        if is_uniform:
                            uniform_rollouts_bellman.append(b_ret)
                            uniform_rollouts_amor.append(a_met)

                        # Terminacoes
                        tm = env.unwrapped.termination_manager
                        is_success = bool(tm.get_term("target_reached")[d_idx].item()) if "target_reached" in tm._term_names else False
                        is_collision = bool(tm.get_term("collision")[d_idx].item() or tm.get_term("impact")[d_idx].item()) if ("collision" in tm._term_names and "impact" in tm._term_names) else False

                        pref_collected_success.append(1.0 if is_success else 0.0)
                        pref_collected_collision.append(1.0 if is_collision else 0.0)

                    ep_gamma_returns[d_idx].zero_()
                    ep_amor_metrics[d_idx].zero_()
                    step_in_ep[d_idx] = 0.0

        if len(pref_collected_bellman) == 0:
            pref_collected_bellman = [[0.0, 0.0, 0.0]]
            pref_collected_amor = [[0.0, 0.0, 0.0]]
            pref_collected_success = [0.0]
            pref_collected_collision = [1.0]

        b_arr = np.array(pref_collected_bellman)
        a_arr = np.array(pref_collected_amor)

        pref_summary_records.append({
            "w0": w0,
            "w1": w1,
            "w2": w2,
            "is_uniform": bool(is_uniform),
            "J0_bellman": float(np.mean(b_arr[:, 0])),
            "J1_bellman": float(np.mean(b_arr[:, 1])),
            "J2_bellman": float(np.mean(b_arr[:, 2])),
            "tracking_nav": float(np.mean(a_arr[:, 0])),
            "safety_clearance": float(np.mean(a_arr[:, 1])),
            "smoothness": float(np.mean(a_arr[:, 2])),
            "success_rate": float(np.mean(pref_collected_success)) * 100.0,
            "collision_rate": float(np.mean(pref_collected_collision)) * 100.0,
            "episodes": len(pref_collected_bellman),
        })

    # 4. Metricas Formais de MORL (Alegre et al., JAAMAS 2026, Secao 5)
    if args_cli.compute_morl_metrics and len(pref_summary_records) > 0:
        from rl_nav.utils.morl_metrics import expected_utility, maximum_utility_loss

        returns_tensor = torch.tensor([[r["J0_bellman"], r["J1_bellman"], r["J2_bellman"]] for r in pref_summary_records], dtype=torch.float32)
        grid_tensor = torch.tensor(preference_grid, dtype=torch.float32)
        eu_val = expected_utility(returns_tensor, grid_tensor)
        mul_val = maximum_utility_loss(returns_tensor, returns_tensor, grid_tensor)

        print("----------------------------------------------------------------------")
        print(f"[MORL METRICS (Alegre et al., 2026)]")
        print(f"  -> Expected Utility (EU):         {eu_val:.4f}")
        print(f"  -> Maximum Utility Loss (MUL):    {mul_val:.4f}")
        print("----------------------------------------------------------------------")

        metrics_summary = {
            "expected_utility": eu_val,
            "maximum_utility_loss": mul_val,
            "num_preferences_evaluated": len(pref_summary_records),
        }
        with open(os.path.join(args_cli.output_dir, "morl_metrics_summary.json"), "w") as f:
            json.dump(metrics_summary, f, indent=2)

    # 5. Salva dados brutos completos
    csv_path = os.path.join(args_cli.output_dir, "pareto_results.csv")
    json_path = os.path.join(args_cli.output_dir, "pareto_results.json")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pref_summary_records[0].keys()))
        writer.writeheader()
        writer.writerows(pref_summary_records)

    with open(json_path, "w") as f:
        json.dump(pref_summary_records, f, indent=2)

    print(f"[INFO] Dados tabulares salvos em: {csv_path}")

    # ==============================================================================
    # 5. GERACAO DOS GRAFICOS IDENTICOS AO ARTIGO AMOR (FIGURA 4 - SIGGRAPH 2025)
    # ==============================================================================
    print("[INFO] Renderizando graficos no formato canônico da literatura (AMOR)...")

    rollouts_amor_np = np.array(all_rollouts_amor)
    rollouts_bellman_np = np.array(all_rollouts_bellman)

    nav_vals = rollouts_amor_np[:, 0]
    safety_vals = rollouts_amor_np[:, 1]
    smooth_vals = rollouts_amor_np[:, 2]

    # Medias da configuracao uniforme
    unif_amor_np = np.array(uniform_rollouts_amor) if len(uniform_rollouts_amor) > 0 else np.mean(rollouts_amor_np, axis=0, keepdims=True)
    unif_nav = float(np.mean(unif_amor_np[:, 0]))
    unif_safety = float(np.mean(unif_amor_np[:, 1]))
    unif_smooth = float(np.mean(unif_amor_np[:, 2]))

    # Estilo de paleta e plot da Figura 4 do artigo do Lucas Alegre
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), facecolor="white")
    plt.subplots_adjust(wspace=0.28, hspace=0.32)

    plot_configs = [
        {
            "ax": axes[0, 0],
            "x": nav_vals,
            "y": safety_vals,
            "xlabel": "Tracking Navigation (v_proj)",
            "ylabel": "Safety Clearance (d_min)",
            "title": "Safety vs. Navigation",
            "unif_x": unif_nav,
            "unif_y": unif_safety,
            "color": "#E66101",   # Tom laranja caloroso (estilo AMOR)
            "label_pf": "PF - Navigation",
            "label_unif": "Uniform - [1/3, 1/3, 1/3]",
        },
        {
            "ax": axes[0, 1],
            "x": nav_vals,
            "y": smooth_vals,
            "xlabel": "Tracking Navigation (v_proj)",
            "ylabel": "Smoothness (exp(-||Δa||²))",
            "title": "Smoothness vs. Navigation",
            "unif_x": unif_nav,
            "unif_y": unif_smooth,
            "color": "#5E3C99",   # Tom violeta
            "label_pf": "PF - Smoothness",
            "label_unif": "Uniform - [1/3, 1/3, 1/3]",
        },
        {
            "ax": axes[1, 0],
            "x": safety_vals,
            "y": smooth_vals,
            "xlabel": "Safety Clearance (d_min)",
            "ylabel": "Smoothness (exp(-||Δa||²))",
            "title": "Smoothness vs. Safety",
            "unif_x": unif_safety,
            "unif_y": unif_smooth,
            "color": "#2B83BA",   # Tom azul cientifico
            "label_pf": "PF - Clearance",
            "label_unif": "Uniform - [1/3, 1/3, 1/3]",
        },
        {
            "ax": axes[1, 1],
            "x": [r["collision_rate"] for r in pref_summary_records],
            "y": [r["success_rate"] for r in pref_summary_records],
            "xlabel": "Collision Rate (%)",
            "ylabel": "Success Rate (%)",
            "title": "Success vs. Collision Trade-off",
            "unif_x": float(np.mean([r["collision_rate"] for r in pref_summary_records if r["is_uniform"]])),
            "unif_y": float(np.mean([r["success_rate"] for r in pref_summary_records if r["is_uniform"]])),
            "color": "#018571",   # Verde esmeralda
            "label_pf": "Policy Envelope",
            "label_unif": "Uniform Policy",
            "is_rates": True,
        },
    ]

    for p in plot_configs:
        ax = p["ax"]
        ax.set_facecolor("#FAFAFA")
        ax.grid(True, linestyle="-", color="#E0E0E0", linewidth=0.8, alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#333333")
        ax.spines["bottom"].set_color("#333333")

        x_data = np.array(p["x"])
        y_data = np.array(p["y"])

        if p.get("is_rates", False):
            # Nuvem de pontos agregados por preferencia
            ax.scatter(x_data, y_data, color=p["color"], s=70, alpha=0.85, edgecolors="white", linewidths=1.0)
            ax.scatter(p["unif_x"], p["unif_y"], marker="X", s=160, color=p["color"], edgecolors="black", linewidths=1.5, label=p["label_unif"], zorder=5)
        else:
            # 1. Nuvem de densidade dos rollouts individuais (faint circles com alpha baixo, exatamente como AMOR Fig. 4)
            ax.scatter(x_data, y_data, color=p["color"], s=30, alpha=0.12, edgecolors="none")

            # 2. Fronteira de Pareto 2D (pontos nao-dominados que delimitam a casca exterior)
            p_x, p_y = extract_2d_pareto_front(x_data, y_data)
            if len(p_x) > 0:
                ax.plot(p_x, p_y, color=p["color"], linewidth=1.5, alpha=0.85)
                ax.scatter(p_x, p_y, color=p["color"], s=65, edgecolors="black", linewidths=0.8, label=p["label_pf"], zorder=4)

            # 3. Marcador 'X' da politica com pesos uniformes
            ax.scatter(p["unif_x"], p["unif_y"], marker="X", s=160, color=p["color"], edgecolors="black", linewidths=1.5, label=p["label_unif"], zorder=5)

        ax.set_title(p["title"], fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel(p["xlabel"], fontsize=10)
        ax.set_ylabel(p["ylabel"], fontsize=10)
        ax.legend(loc="best", framealpha=0.9, fontsize=8.5)

    fig.suptitle("Figura 4: Pareto Fronts (PFs) — Husky MOPPO (AMOR-Nav)", fontsize=13, fontweight="bold", y=0.98)
    fig_amor_path = os.path.join(args_cli.output_dir, "pareto_fronts_amor_fig4.png")
    plt.savefig(fig_amor_path, dpi=250, bbox_inches="tight")
    plt.close()

    # ==============================================================================
    # 6. GRAFICO DOS RETORNOS DESCONTADOS DE BELLMAN (J0, J1, J2)
    # ==============================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), facecolor="white")
    plt.subplots_adjust(wspace=0.25)

    b_nav = rollouts_bellman_np[:, 0]
    b_safety = rollouts_bellman_np[:, 1]
    b_smooth = rollouts_bellman_np[:, 2]

    unif_b_np = np.array(uniform_rollouts_bellman) if len(uniform_rollouts_bellman) > 0 else np.mean(rollouts_bellman_np, axis=0, keepdims=True)
    unif_b_nav = float(np.mean(unif_b_np[:, 0]))
    unif_b_safety = float(np.mean(unif_b_np[:, 1]))
    unif_b_smooth = float(np.mean(unif_b_np[:, 2]))

    bellman_plots = [
        (axes[0], b_nav, b_safety, unif_b_nav, unif_b_safety, "J0 (Progress)", "J1 (Safety)", "Trade-off: J1 vs. J0", "#D95F02"),
        (axes[1], b_nav, b_smooth, unif_b_nav, unif_b_smooth, "J0 (Progress)", "J2 (Smoothness)", "Trade-off: J2 vs. J0", "#7570B3"),
        (axes[2], b_safety, b_smooth, unif_b_safety, unif_b_smooth, "J1 (Safety)", "J2 (Smoothness)", "Trade-off: J2 vs. J1", "#1B9E77"),
    ]

    for ax, x_d, y_d, ux, uy, xl, yl, tit, col in bellman_plots:
        ax.set_facecolor("#FAFAFA")
        ax.grid(True, linestyle="--", color="#E0E0E0", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Nuvem de rollouts
        ax.scatter(x_d, y_d, color=col, s=25, alpha=0.15, edgecolors="none")

        # Fronteira 2D
        px, py = extract_2d_pareto_front(x_d, y_d)
        if len(px) > 0:
            ax.plot(px, py, color=col, linewidth=1.5, alpha=0.85)
            ax.scatter(px, py, color=col, s=60, edgecolors="black", linewidths=0.7, label="Pareto Front", zorder=4)

        ax.scatter(ux, uy, marker="X", s=140, color=col, edgecolors="black", linewidths=1.5, label="Uniform w=[1/3, 1/3, 1/3]", zorder=5)

        ax.set_title(tit, fontsize=11, fontweight="bold")
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.legend(loc="best", fontsize=8.5)

    fig_bellman_path = os.path.join(args_cli.output_dir, "pareto_bellman_returns.png")
    plt.savefig(fig_bellman_path, dpi=250, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Graficos concluidos com sucesso!")
    print(f"       -> Estilo AMOR (Figura 4): {fig_amor_path}")
    print(f"       -> Retornos de Bellman:    {fig_bellman_path}")

    simulation_app.close()


if __name__ == "__main__":
    main()
