#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import inspect
import json
import os
import shutil
import signal
import socket
import subprocess
import time

import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Visualizacao interativa do Clearpath Jackal no benchmark BARN.")
parser.add_argument("--world", type=int, default=250, help="Indice do mundo BARN (0..299). Padrao: 250.")
parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint .pt da HLP.")
parser.add_argument("--llp_checkpoint", type=str, required=True, help="Checkpoint da LLP sobre a qual a HLP foi treinada.")
parser.add_argument("--real-time", action="store_true", default=True, help="Sincroniza a simulacao com o tempo real (25 Hz).")
parser.add_argument("--ros2", action="store_true", default=False, help="Habilita publicacao de topicos nativos via ROS 2 Relay.")
parser.add_argument("--record-bag", type=str, default=None, metavar="BAG_PATH", help="Caminho para gravacao automatica do ROS 2 bag (ativa --ros2).")
parser.add_argument("--record-video", type=str, default=None, metavar="VIDEO_PATH", help="Caminho para gravacao de video MP4 da simulacao 3D.")
parser.add_argument("--max-episodes", type=int, default=None, help="Numero maximo de episodios (padrao: 1 se --record-bag ou --record-video, senao continuo).")
parser.add_argument("--pose-jitter", action="store_true", default=False, help="Aplica variacao na pose inicial nos episodios subsequentes (ep >= 1).")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer="kit")

args_cli = parser.parse_args()
if args_cli.record_bag is not None:
    args_cli.ros2 = True
if args_cli.record_video is not None:
    args_cli.enable_cameras = True
if (args_cli.record_bag is not None or args_cli.record_video is not None) and args_cli.max_episodes is None:
    args_cli.max_episodes = 1

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

import rl_nav.tasks.nav.config.jackal  # noqa: F401
from rl_nav.tasks.nav.barn_hlp_env import JackalBarnHLPEnv
from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg
from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg
from rl_nav.tasks.nav.mdp.clearance import compute_directional_clearances, compute_lidar_clearance_to_footprint
from rl_nav.tasks.nav.mdp.observations import online_local_goal_in_robot_frame
from rl_nav.tasks.nav.planner import inflate


def main():
    checkpoint_path = os.path.abspath(args_cli.checkpoint)
    print(f"[INFO] Carregando checkpoint HLP: {checkpoint_path}")
    print(f"[INFO] Carregando Mundo BARN {args_cli.world}...")

    relay_proc = None
    bag_proc = None
    client_sock = None
    relay_addr = ("127.0.0.1", 9877)
    bag_path = None

    if args_cli.ros2:
        relay_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "barn_ros2_relay.py"))
        print(f"[INFO] Iniciando Relay ROS 2 nativo: {relay_script}")
        relay_proc = subprocess.Popen(
            ["/usr/bin/python3", relay_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        time.sleep(0.5)
        client_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        if args_cli.record_bag:
            bag_path = os.path.abspath(args_cli.record_bag)
            if os.path.exists(bag_path):
                print(f"[AVISO] Removendo bag existente em: {bag_path}")
                shutil.rmtree(bag_path)
            os.makedirs(os.path.dirname(bag_path), exist_ok=True)
            bag_cmd = (
                "source /opt/ros/humble/setup.bash && exec ros2 bag record "
                f"-o {bag_path} "
                "/clock /tf /tf_static /jackal/cmd_vel /jackal/raw_cmd_vel /jackal/odom /jackal/scan "
                "/jackal/hlp_preference /jackal/reference_path /jackal/path "
                "/jackal/target /jackal/local_goal /jackal/clearance /jackal/clearance_dir "
                "/jackal/costmap /jackal/online_costmap /jackal/status /jackal/marker"
            )
            print(f"[INFO] Iniciando gravador ros2 bag em: {bag_path}")
            bag_proc = subprocess.Popen(["bash", "-c", bag_cmd])
            time.sleep(1.0)

    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors

    barn_dataset = load_barn_dataset_tensors(device=args_cli.device)
    ref_path_pts = barn_dataset.reference_paths_local[args_cli.world].cpu().numpy().tolist()
    n_cyl = int(barn_dataset.cylinder_counts[args_cli.world].item())
    cyl_xy = barn_dataset.cylinder_positions_local[args_cli.world, :n_cyl, :2].cpu().numpy().tolist()

    env_cfg = JackalBarnHLPEnvCfg()
    env_cfg.llp_checkpoint_path = os.path.abspath(args_cli.llp_checkpoint)
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.viewer.eye = (-2.5, -3.5, 4.5)
    env_cfg.viewer.lookat = (3.5, 0.0, 0.5)
    env_cfg.viewer.origin_type = "env"

    env = JackalBarnHLPEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    agent_cfg = JackalBarnHLPPPORunnerCfg()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(vec_env, agent_cfg)
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device=args_cli.device)

    robot = env.scene["robot"]
    lidar = env.scene.sensors["lidar"]
    target_asset = env.scene["target"]

    env.fixed_barn_world_ids = torch.tensor([args_cli.world], device=args_cli.device, dtype=torch.long)
    env.reset()
    if args_cli.pose_jitter:
        reset_term_cfg = env.event_manager.get_term_cfg("reset_robot")
        reset_term_cfg.params["pose_range"] = {
            "x": (-0.25, 0.25),
            "y": (-0.15, 0.25),
            "yaw": (-0.20, 0.20),
        }
    obs = vec_env.get_observations()

    step_dt = env.step_dt * env.macro_decimation
    print(f"[INFO] Simulacao iniciada no Mundo {args_cli.world}. Pressione Ctrl+C para encerrar.")

    current_status = ["NAVIGATING"]
    episodes_completed = 0
    last_micro_time = time.time()
    sent_static_map = [False]

    video_writer = None
    video_path = None
    telemetry_path = None
    telemetry_data = {
        "times": [],
        "weights": [],
        "clearances": [],
        "clearances_ahead": [],
        "clearances_side": [],
        "poses": [],
        "vels": [],
        "status": [],
    }
    viz = env.sim.visualizers[0] if getattr(env.sim, "visualizers", None) else None
    # O termo de observacao usa os valores padrao da funcao; le-los daqui evita duplicar a geometria da grade.
    costmap_params = {k: v.default for k, v in inspect.signature(online_local_goal_in_robot_frame).parameters.items()}
    micro_steps = 0

    if args_cli.record_video:
        import imageio
        import numpy as np

        video_path = os.path.abspath(args_cli.record_video)
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        telemetry_path = os.path.splitext(video_path)[0] + "_telemetry.npz"
        print(f"[INFO] Gravacao de video 3D habilitada em: {video_path}")

    def micro_step_callback(llp_action, succ=None, coll=None, time_out=None):
        nonlocal last_micro_time, video_writer, micro_steps
        t_now = time.time()
        sim_time = env._elapsed_time_s[0].item()
        pos = (robot.data.root_pos_w.torch[0, :3] - env.scene.env_origins[0, :3]).cpu().numpy().tolist()
        quat = robot.data.root_quat_w.torch[0].cpu().numpy().tolist()
        lin_vel_b = robot.data.root_lin_vel_b.torch[0].cpu().numpy().tolist()
        ang_vel_b = robot.data.root_ang_vel_b.torch[0].cpu().numpy().tolist()

        cmd_v = env.diff_drive.processed_actions[0, 0].item()
        cmd_w = env.diff_drive.processed_actions[0, 1].item()
        raw_u = env.diff_drive.raw_actions[0]
        raw_v = float(env.diff_drive.v_min + (raw_u[0].clamp(-1.0, 1.0).item() + 1.0) * 0.5 * (env.diff_drive.v_max - env.diff_drive.v_min))
        raw_w = float(raw_u[1].clamp(-1.0, 1.0).item() * env.diff_drive.w_max)

        clearance = compute_lidar_clearance_to_footprint(lidar, robot)[0].item()
        d_ahead, d_side = compute_directional_clearances(lidar, robot)
        d_ahead_val = d_ahead[0].item()
        d_side_val = d_side[0].item()

        ray_hits = lidar.data.ray_hits_w.torch
        pos_lidar = lidar.data.pos_w.torch
        dist = torch.norm(ray_hits - pos_lidar.unsqueeze(1), dim=-1)[0]
        scan_ranges = torch.clamp(torch.nan_to_num(dist, nan=4.0, posinf=4.0), min=0.0, max=4.0).cpu().numpy().tolist()

        hlp_pref = env.preference_action.processed_actions[0].cpu().numpy().tolist()
        target_pos = (target_asset.data.root_pos_w.torch[0, :3] - env.scene.env_origins[0, :3]).cpu().numpy().tolist()

        local_goal_w = getattr(env, "_barn_cached_local_goal_w", None)
        if isinstance(local_goal_w, torch.Tensor):
            lg_w = local_goal_w[0].cpu().numpy().tolist()
        else:
            lg_w = [target_pos[0], target_pos[1]]

        step_status = current_status[0]
        if succ is not None and succ[0].item():
            step_status = "SUCESSO"
        elif coll is not None and coll[0].item():
            step_status = "COLISAO"
        elif time_out is not None and time_out[0].item():
            step_status = "TIMEOUT"

        payload = {
            "time": sim_time,
            "episode": episodes_completed,
            "cmd_vel": [cmd_v, cmd_w],
            "raw_cmd_vel": [raw_v, raw_w],
            "hlp_preference": hlp_pref,
            "odom": {"pos": pos, "quat": quat, "lin_vel": lin_vel_b, "ang_vel": ang_vel_b},
            "scan": scan_ranges,
            "scan_max_range": 4.0,
            "clearance": clearance,
            "clearance_dir": [clearance, d_ahead_val, d_side_val],
            "target": target_pos,
            "local_goal": lg_w,
            "reference_path": ref_path_pts,
            "status": step_status,
        }
        if client_sock is not None:
            if not sent_static_map[0]:
                payload["cylinders"] = cyl_xy
                sent_static_map[0] = True
            if micro_steps % costmap_params["replan_period_steps"] == 0:
                occupied = env._barn_costmap_occupancy[:1]
                resolution_m = costmap_params["resolution_m"]
                inflated = inflate(occupied, costmap_params["inflation_radius_m"], resolution_m)[0]
                # Codigos do costmap_2d em OccupancyGrid: 100 = obstaculo, 99 = raio inscrito, 0 = livre.
                costs = (inflated.int() * 99).masked_fill(occupied[0], 100)
                payload["online_costmap"] = {
                    "origin": costmap_params["origin_xy"],
                    "resolution": resolution_m,
                    "width": costs.shape[1],
                    "height": costs.shape[0],
                    "data": costs.flatten().tolist(),
                }
            micro_steps += 1
            try:
                client_sock.sendto(json.dumps(payload).encode("utf-8"), relay_addr)
            except OSError:
                pass

        if args_cli.record_video and viz is not None:
            frame = viz.render_rgb_array()
            if frame is not None:
                if video_writer is None:
                    video_writer = imageio.get_writer(video_path, fps=25)
                video_writer.append_data(frame)
                telemetry_data["times"].append(sim_time)
                telemetry_data["weights"].append(hlp_pref)
                telemetry_data["clearances"].append(clearance)
                telemetry_data["clearances_ahead"].append(d_ahead_val)
                telemetry_data["clearances_side"].append(d_side_val)
                telemetry_data["poses"].append(pos[:2])
                telemetry_data["vels"].append([lin_vel_b[0], ang_vel_b[2]])
                telemetry_data["status"].append(step_status)

        if args_cli.real_time:
            dt_micro = env.step_dt
            elapsed = t_now - last_micro_time
            if dt_micro > elapsed:
                time.sleep(dt_micro - elapsed)
            last_micro_time = time.time()

    if args_cli.ros2 or args_cli.record_video:
        env.micro_step_callback = micro_step_callback

    macro_step = 0
    try:
        while simulation_app.is_running():
            t_start = time.time()

            with torch.inference_mode():
                actions = policy(obs)

            pref = env.preference_action.processed_actions[0].cpu().numpy()
            pos = (robot.data.root_pos_w.torch[0, :2] - env.scene.env_origins[0, :2]).cpu().numpy()
            clearance = compute_lidar_clearance_to_footprint(lidar, robot)[0].item()

            current_status[0] = f"EP_{episodes_completed}:NAVIGATING"
            obs, rews, dones, infos = vec_env.step(actions)
            vel = robot.data.root_lin_vel_b.torch[0, 0].item()

            if macro_step % 2 == 0:
                p_bar = int(round(pref[0] * 10))
                s_bar = int(round(pref[1] * 10))
                m_bar = int(round(pref[2] * 10))
                bar_str = (
                    f"Prog:[{'=' * p_bar}{' ' * (10 - p_bar)}] {pref[0]:.2f} | "
                    f"Safe:[{'=' * s_bar}{' ' * (10 - s_bar)}] {pref[1]:.2f} | "
                    f"Suav:[{'=' * m_bar}{' ' * (10 - m_bar)}] {pref[2]:.2f}"
                )
                gw = env._barn_cached_local_goal_w[0].cpu().numpy() if hasattr(env, "_barn_cached_local_goal_w") and env._barn_cached_local_goal_w is not None else [0.0, 0.0]
                print(
                    f"[t={macro_step * step_dt:5.2f}s | Pos:({pos[0]:5.2f}, {pos[1]:5.2f}) | Goal:({gw[0]:5.2f}, {gw[1]:5.2f}) | "
                    f"v={vel:4.2f}m/s | Folga={clearance:4.2f}m]  {bar_str}"
                )

            macro_step += 1

            if dones[0]:
                succ = env.last_macro_success[0].item()
                coll = env.last_macro_collision[0].item()
                status = "SUCESSO" if succ else ("COLISAO" if coll else "TIMEOUT")
                print(f"\n[FIM DE EPISODIO {episodes_completed}] Mundo {args_cli.world}: {status} em {macro_step * step_dt:.2f}s\n")

                episodes_completed += 1
                if args_cli.max_episodes is not None and episodes_completed >= args_cli.max_episodes:
                    print(f"[INFO] Limite de {args_cli.max_episodes} episodio(s) alcancado.")
                    break

                macro_step = 0
                sent_static_map[0] = False
                obs = vec_env.get_observations()

            if args_cli.real_time and not args_cli.ros2:
                elapsed = time.time() - t_start
                sleep_time = step_dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n[INFO] Encerrando visualizacao...")
    finally:
        if bag_proc is not None:
            print("[INFO] Finalizando gravacao do rosbag (enviando SIGINT)...")
            bag_proc.send_signal(signal.SIGINT)
            try:
                bag_proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                bag_proc.kill()
            print(f"[INFO] ROS 2 bag gravado com sucesso em: {bag_path}")

        if relay_proc is not None:
            relay_proc.send_signal(signal.SIGINT)
            try:
                relay_proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                relay_proc.kill()

        if video_writer is not None:
            video_writer.close()
            if telemetry_path is not None and len(telemetry_data["times"]) > 0:
                import numpy as np
                np.savez_compressed(telemetry_path, **{k: np.array(v) for k, v in telemetry_data.items()})
            print(f"[INFO] Video 3D e telemetria salvos com sucesso em: {video_path}")

        if client_sock is not None:
            client_sock.close()

        simulation_app.close()


if __name__ == "__main__":
    main()
