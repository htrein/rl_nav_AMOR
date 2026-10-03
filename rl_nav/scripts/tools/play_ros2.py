#!/usr/bin/env python3
"""Script de Playback do Husky com Publicação em Tópicos ROS 2.

Este script executa a política treinada de RL no Isaac Sim e publica em tempo real
os seguintes tópicos ROS 2 através de um relay nativo:
    - /husky/cmd_vel     (geometry_msgs/msg/Twist): Comandos de velocidade linear e angular
    - /husky/odom        (nav_msgs/msg/Odometry): Posição e velocidade odimétrica
    - /husky/scan        (sensor_msgs/msg/LaserScan): Feixes do LiDAR 2D em 360 graus
    - /clock             (rosgraph_msgs/msg/Clock): Tempo da simulação
    - /tf                (tf2_msgs/msg/TFMessage): Transform odom -> base_link

Arquitetura:
    - Simulação / Inferência RL: Executada em Python 3.12 (Isaac Lab + PyTorch CUDA).
    - Publicação ROS 2: Gerenciada por subprocesso nativo em Python 3.10 (/opt/ros/humble),
      eliminando qualquer conflito de ABI (PyUnicode_IS_READY).

Uso:
    cd ~/Desktop/rl/rl_nav
    uv run python scripts/tools/play_ros2.py --viz kit
"""

import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Executa o Husky com publicação de tópicos ROS 2.")
parser.add_argument("--checkpoint", type=str, default="latest", help="Caminho do checkpoint .pt ou 'latest'")
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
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
    print(f"\n=======================================================")
    print(f"[INFO] Inicializando Husky Playback com Ponte ROS 2...")
    print(f"[INFO] Modelo: {resume_path}")
    print(f"=======================================================\n")

    # 1. Inicia o relay ROS 2 nativo (/usr/bin/python3 com ROS 2 Humble)
    relay_script = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "ros2_relay.py")
    )
    relay_proc = subprocess.Popen(
        ["/usr/bin/python3", relay_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # Imprime saída inicial do relay
    time.sleep(0.5)

    # Socket UDP cliente para envio de telemetria
    client_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    relay_addr = ("127.0.0.1", 9876)

    # 2. Configura o ambiente Isaac Lab (1 robô para visualização)
    env_cfg = HuskyNavEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = "cuda:0"
    env_cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # 3. Carrega a política neural treinada
    agent_cfg = PPORunnerCfg()
    installed_version = check_rsl_rl_version()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device="cuda:0")

    obs = env.get_observations()
    sim_time = 0.0
    dt = env_cfg.sim.dt * env_cfg.decimation

    print("[INFO] Simulação iniciada. Para monitorar os tópicos:")
    print("       source /opt/ros/humble/setup.bash")
    print("       ros2 topic list")
    print("       ros2 topic echo /husky/odom\n")

    try:
        while simulation_app.is_running():
            with torch.no_grad():
                actions = policy(obs).detach()
            obs, _, _, _ = env.step(actions)

            sim_time += dt

            # Robô na cena
            robot = env.unwrapped.scene["robot"]
            pos = robot.data.root_pos_w.torch[0, :3].cpu().numpy().tolist()
            quat = robot.data.root_quat_w.torch[0].cpu().numpy().tolist()  # (w, x, y, z)
            lin_vel = robot.data.root_lin_vel_w.torch[0, :3].cpu().numpy().tolist()
            ang_vel = robot.data.root_ang_vel_w.torch[0, :3].cpu().numpy().tolist()

            # Ação comandada pela rede RL
            raw_act = actions[0].cpu().numpy()
            v_cmd = float(np.clip(raw_act[0], -1.0, 1.0) * 1.0)
            w_cmd = float(np.clip(raw_act[1], -1.0, 1.0) * 2.0)

            # Leituras do LiDAR 2D
            scan_ranges = []
            lidar_sensor = env.unwrapped.scene.sensors.get("lidar")
            if lidar_sensor is not None:
                diff = lidar_sensor.data.ray_hits_w.torch - lidar_sensor.data.pos_w.torch.unsqueeze(1)
                dist_rays = torch.norm(diff, dim=-1)[0]
                dist_rays = torch.nan_to_num(dist_rays, nan=4.0, posinf=4.0)
                dist_rays = torch.clamp(dist_rays, min=0.05, max=4.0)
                scan_ranges = dist_rays.cpu().numpy().tolist()

            # Pacote de telemetria
            payload = {
                "time": sim_time,
                "cmd_vel": [v_cmd, w_cmd],
                "odom": {
                    "pos": pos,
                    "quat": quat,
                    "lin_vel": lin_vel,
                    "ang_vel": ang_vel,
                },
                "scan": scan_ranges,
            }

            try:
                client_sock.sendto(json.dumps(payload).encode("utf-8"), relay_addr)
            except Exception:
                pass

    except KeyboardInterrupt:
        print("\n[INFO] Encerrando visualização e ponte ROS 2...")
    finally:
        client_sock.close()
        relay_proc.terminate()
        relay_proc.wait(timeout=2.0)
        simulation_app.close()


if __name__ == "__main__":
    main()
