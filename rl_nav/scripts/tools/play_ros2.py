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
parser.add_argument(
    "--preference",
    type=float,
    nargs=3,
    default=[0.6, 0.4, 0.0],
    help="Vetor de preferencias de Pareto [w_vel, w_seg, w_suav] (soma 1.0)",
)
parser.add_argument(
    "--real-time",
    action="store_true",
    default=True,
    help="Sincroniza o passo de simulação com o relógio real (25 Hz).",
)
parser.add_argument(
    "--cycle-interval",
    type=float,
    default=0.0,
    help="Alterna ciclicamente entre [1,0,0], [0,1,0] e [0,0,1] a cada N segundos (0 desativa).",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer="kit")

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

    patterns = [
        os.path.abspath("logs/rsl_rl/husky_nav_moppo/*/model_*.pt"),
        os.path.abspath("logs/rsl_rl/husky_nav/*/model_*.pt"),
    ]
    models = []
    for pattern in patterns:
        models.extend(glob.glob(pattern))
    if not models:
        raise FileNotFoundError(f"Nenhum modelo encontrado nos padrões: {patterns}")
    models.sort(key=os.path.getmtime)
    return models[-1]


def main():
    resume_path = resolve_checkpoint(args_cli.checkpoint)
    print(f"\n=======================================================")
    print(f"[INFO] Inicializando Husky Playback com Ponte ROS 2...")
    print(f"[INFO] Modelo: {resume_path}")
    print(f"=======================================================\n")

    # Inspeciona dimensão dos pesos do ator para selecionar ambiente correto (MOPPO ou mono)
    ckpt_meta = torch.load(resume_path, map_location="cpu", weights_only=False)
    mean_param = ckpt_meta.get("actor_state_dict", {}).get("obs_normalizer._mean")
    obs_dim = mean_param.shape[-1] if mean_param is not None else 46
    is_moppo = (obs_dim == 49) or ("moppo" in resume_path.lower())

    if is_moppo:
        from rl_nav.tasks.nav.config.husky.agents.moppo_cfg import HuskyMOPPORunnerCfg
        from rl_nav.tasks.nav.config.husky.env_cfg import HuskyNavMOPPOEnvCfg
        env_cfg = HuskyNavMOPPOEnvCfg()
        agent_cfg = HuskyMOPPORunnerCfg()
    else:
        env_cfg = HuskyNavEnvCfg()
        agent_cfg = PPORunnerCfg()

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

    time.sleep(0.5)

    client_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    relay_addr = ("127.0.0.1", 9876)

    # 2. Configura o ambiente Isaac Lab (1 robô para visualização)
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = "cuda:0"
    env_cfg.sim.physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            cone="pyramidal",
            impratio=5,
            integrator="implicitfast",
            iterations=100,
            ls_iterations=50,
        )
    )

    env = ManagerBasedRLEnv(cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    pref_vec = [1.0, 0.0, 0.0]
    if is_moppo:
        pref = np.array(args_cli.preference, dtype=np.float32)
        if pref.sum() > 0:
            pref = pref / pref.sum()
        pref_vec = pref.tolist()
        pref_tensor = torch.tensor(pref_vec, device=env.unwrapped.device, dtype=torch.float32).unsqueeze(0)
        env.unwrapped.fixed_preference_vector = pref_tensor
        print(f"[INFO] Modo MOPPO Ativo com Preferencia w: {pref_vec}")

    # 3. Carrega a política neural treinada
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

    pref_schedule = [
        [1.0, 0.0, 0.0],  # Objetivo 0: Velocidade maxima
        [0.0, 1.0, 0.0],  # Objetivo 1: Seguranca maxima
        [0.0, 0.0, 1.0],  # Objetivo 2: Suavidade maxima
    ]

    try:
        while simulation_app.is_running():
            step_start = time.time()

            if is_moppo and args_cli.cycle_interval > 0.0:
                sched_idx = int(sim_time // args_cli.cycle_interval) % len(pref_schedule)
                target_pref = pref_schedule[sched_idx]
                if target_pref != pref_vec:
                    pref_vec = target_pref
                    pref_tensor = torch.tensor(pref_vec, device=env.unwrapped.device, dtype=torch.float32).unsqueeze(0)
                    env.unwrapped.fixed_preference_vector = pref_tensor
                    if hasattr(env.unwrapped, "preference_vector"):
                        env.unwrapped.preference_vector[:] = pref_tensor
                    print(f"[INFO] Comutando preferencia de Pareto (t={sim_time:.1f}s): w={pref_vec}")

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

            # Ação comandada pela rede RL (extraída dos termos processados do MDP)
            diff_drive = env.unwrapped.action_manager.get_term("diff_drive")
            v_cmd = float(diff_drive.processed_actions[0, 0].item())
            w_cmd = float(diff_drive.processed_actions[0, 1].item())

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
                "preference": pref_vec,
            }

            try:
                client_sock.sendto(json.dumps(payload).encode("utf-8"), relay_addr)
            except Exception:
                pass

            if args_cli.real_time:
                elapsed = time.time() - step_start
                if dt > elapsed:
                    time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\n[INFO] Encerrando visualização e ponte ROS 2...")
    finally:
        client_sock.close()
        relay_proc.terminate()
        relay_proc.wait(timeout=2.0)
        simulation_app.close()


if __name__ == "__main__":
    main()
