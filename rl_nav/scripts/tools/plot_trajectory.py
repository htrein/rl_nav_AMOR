#!/usr/bin/env python3
"""Utilitário para carregar uma política treinada do Husky e gerar um GIF da trajetória 2D.

Uso:
    uv run python scripts/tools/plot_trajectory.py
    uv run python scripts/tools/plot_trajectory.py --checkpoint logs/rsl_rl/husky_nav/.../model_299.pt
"""

import argparse
import glob
import os
import sys

import gymnasium as gym
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Gera animação 2D da trajetória da política Husky.")
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho para o checkpoint .pt ou 'latest'")
parser.add_argument("--steps", type=int, default=250, help="Quantidade de passos de simulação a registrar")
parser.add_argument("--output", type=str, default="docs/media/trajectory.gif", help="Caminho do GIF de saída")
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
from rl_nav.tasks.nav.config.husky.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from rl_nav.tasks.nav.config.husky.env_cfg import HuskyNavEnvCfg


def resolve_checkpoint(checkpoint_arg: str) -> str:
    if checkpoint_arg != "latest" and os.path.exists(checkpoint_arg):
        return os.path.abspath(checkpoint_arg)

    pattern = os.path.abspath("logs/rsl_rl/husky_nav/*/model_*.pt")
    models = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not models:
        raise FileNotFoundError(f"Nenhum modelo encontrado no padrão: {pattern}")
    return models[-1]


def main():
    resume_path = resolve_checkpoint(args_cli.checkpoint)
    print(f"[INFO] Carregando política de: {resume_path}")

    env_cfg = HuskyNavEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = "cuda:0"
    env_cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    agent_cfg = PPORunnerCfg()
    installed_version = check_rsl_rl_version()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device="cuda:0")

    obs = env.get_observations()
    trajectories = []
    yaws = []
    targets = []

    print(f"[INFO] Simulando {args_cli.steps} passos...")
    for _ in range(args_cli.steps):
        with torch.no_grad():
            actions = policy(obs).detach()
        obs, _, _, _ = env.step(actions)

        robot_pos = env.unwrapped.scene["robot"].data.root_pos_w[0, :2].cpu().numpy()
        robot_quat = env.unwrapped.scene["robot"].data.root_quat_w[0].cpu().numpy()
        # Converte quaternion (w, x, y, z) para ângulo yaw no plano 2D
        w, x, y, z = robot_quat[0], robot_quat[1], robot_quat[2], robot_quat[3]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        target_pos = env.unwrapped.scene["target"].data.root_pos_w[0, :2].cpu().numpy()

        trajectories.append(robot_pos.copy())
        yaws.append(yaw)
        targets.append(target_pos.copy())

    trajectories = np.array(trajectories)
    yaws = np.array(yaws)
    targets = np.array(targets)

    # Renderiza gráfico animado
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Husky Navigation Trajectory (RL Policy)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True, linestyle="--", alpha=0.6)

    (line,) = ax.plot([], [], "b-", linewidth=2, label="Trajetória")
    (robot_dot,) = ax.plot([], [], "bo", markersize=8, label="Husky")
    (heading_line,) = ax.plot([], [], "y-", linewidth=3, label="Frente (Heading)")
    (target_dot,) = ax.plot([], [], "rx", markersize=10, markeredgewidth=3, label="Alvo")
    ax.legend(loc="upper right")

    def init():
        line.set_data([], [])
        robot_dot.set_data([], [])
        heading_line.set_data([], [])
        target_dot.set_data([], [])
        return line, robot_dot, heading_line, target_dot

    def animate(i):
        line.set_data(trajectories[:i, 0], trajectories[:i, 1])
        rx, ry = trajectories[i, 0], trajectories[i, 1]
        robot_dot.set_data([rx], [ry])

        # Vetor apontando para a frente física do robô (comprimento = 0.5m)
        heading_len = 0.5
        hx = rx + heading_len * np.cos(yaws[i])
        hy = ry + heading_len * np.sin(yaws[i])
        heading_line.set_data([rx, hx], [ry, hy])

        target_dot.set_data([targets[i, 0]], [targets[i, 1]])
        margin = 4.0
        ax.set_xlim(targets[i, 0] - margin, targets[i, 0] + margin)
        ax.set_ylim(targets[i, 1] - margin, targets[i, 1] + margin)
        return line, robot_dot, heading_line, target_dot

    ani = animation.FuncAnimation(fig, animate, frames=len(trajectories), init_func=init, blit=True, interval=50)

    output_path = os.path.abspath(args_cli.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ani.save(output_path, writer="pillow", fps=20)
    print(f"[INFO] Trajetória salva em: {output_path}")

    simulation_app.close()


if __name__ == "__main__":
    main()
