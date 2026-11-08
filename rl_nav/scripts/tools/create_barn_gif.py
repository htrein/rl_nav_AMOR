#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import math
import os
import sys

for p in [
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def get_jackal_footprint_corners(x: float, y: float, yaw: float) -> np.ndarray:
    half_l = 0.508 / 2.0
    half_w = 0.430 / 2.0
    local_corners = np.array([
        [half_l, half_w],
        [half_l, -half_w],
        [-half_l, -half_w],
        [-half_l, half_w],
    ])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return local_corners @ rot.T + np.array([x, y])


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    bag_path = os.path.join(repo_root, "bags/barn_world_200_hierarchical_final")
    grid_path = os.path.join(repo_root, "assets/data/barn/BARN_dataset/grid_files/grid_200.npy")
    path_file = os.path.join(repo_root, "assets/data/barn/BARN_dataset/path_files/path_200.npy")
    output_gif = os.path.join(repo_root, "../docs/media/barn/barn_world_200_navigation.gif")
    os.makedirs(os.path.dirname(output_gif), exist_ok=True)

    grid = np.load(grid_path)
    from analyze_barn_bag import load_world_cylinders
    cylinders = load_world_cylinders(200)
    ref_arr = np.load(path_file) if os.path.exists(path_file) else np.zeros((0, 2))

    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: get_message(t.type) for t in topic_types}

    odom_times, odom_poses, odom_yaws = [], [], []
    carrot_times, carrot_poses = [], []

    while reader.has_next():
        topic, data, stamp = reader.read_next()
        if topic == "/jackal/odom":
            msg = deserialize_message(data, type_map[topic])
            t = float(stamp) * 1e-9
            pos = [msg.pose.pose.position.x, msg.pose.pose.position.y]
            q = msg.pose.pose.orientation
            yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
            odom_times.append(t)
            odom_poses.append(pos)
            odom_yaws.append(yaw)
        elif topic == "/jackal/local_goal":
            msg = deserialize_message(data, type_map[topic])
            t = float(stamp) * 1e-9
            carrot_times.append(t)
            carrot_poses.append([msg.point.x, msg.point.y])

    odom_times = np.array(odom_times)
    odom_poses = np.array(odom_poses)
    odom_yaws = np.array(odom_yaws)

    # Identifica episodios por resets (distancia de salto > 1.5m)
    dists = np.linalg.norm(np.diff(odom_poses, axis=0), axis=1)
    jump_indices = np.where(dists > 1.5)[0]
    ep_starts = [0] + (jump_indices + 1).tolist()
    ep_ends = jump_indices.tolist() + [len(odom_poses) - 1]

    # Escolhe o episodio 1 (sucesso comprovado)
    ep_idx = 1 if len(ep_starts) > 1 else 0
    s_idx, e_idx = ep_starts[ep_idx], ep_ends[ep_idx]
    traj_x = odom_poses[s_idx:e_idx, 0]
    traj_y = odom_poses[s_idx:e_idx, 1]
    traj_yaw = odom_yaws[s_idx:e_idx]
    traj_t = odom_times[s_idx:e_idx] - odom_times[s_idx]

    # Subsample para ~80 frames (20 fps = ~4s de GIF fluido)
    n_frames = min(90, len(traj_x))
    step = max(1, len(traj_x) // n_frames)
    frame_indices = list(range(0, len(traj_x), step))

    fig, ax = plt.subplots(figsize=(6, 8.5), dpi=120)
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#F3F4F6")

    # Paredes e arena
    ax.axvline(-2.175, color="#1E3A8A", linewidth=3, linestyle="-")
    ax.axvline(2.175, color="#1E3A8A", linewidth=3, linestyle="-")
    ax.axhline(-3.5, color="#64748B", linewidth=1.5, linestyle="--")
    ax.axhline(6.5, color="#64748B", linewidth=1.5, linestyle="--")

    # Cilindros com inflacao
    for cx, cy in cylinders:
        ax.add_patch(patches.Circle((cx, cy), 0.075 + 0.15, facecolor="#FDE68A", edgecolor="none", alpha=0.45, zorder=2))
        ax.add_patch(patches.Circle((cx, cy), 0.075, facecolor="#B91C1C", edgecolor="#7F1D1D", linewidth=1.0, zorder=3))

    # Caminho A* de referencia
    if len(ref_arr) > 0:
        ax.plot(ref_arr[:, 0], ref_arr[:, 1], color="#047857", linestyle="--", linewidth=2.0, alpha=0.75, label="Rota A* Global", zorder=4)

    # Alvo
    ax.add_patch(patches.Circle((0.0, 6.5), 0.35, facecolor="#10B981", edgecolor="#047857", linewidth=2, alpha=0.5, zorder=4))
    ax.scatter([0.0], [6.5], color="#065F46", marker="*", s=200, zorder=5, label="Alvo (Goal)")

    # Elementos dinâmicos
    line_traj, = ax.plot([], [], color="#2563EB", linewidth=2.5, zorder=6, label="Trajetória AMOR-Nav")
    chassis_poly = patches.Polygon([[0, 0], [0, 0], [0, 0], [0, 0]], closed=True, facecolor="#3B82F6", edgecolor="#1D4ED8", linewidth=2.0, alpha=0.85, zorder=7)
    ax.add_patch(chassis_poly)
    heading_line, = ax.plot([], [], color="#FFFFFF", linewidth=2.5, zorder=8)
    time_text = ax.text(-1.9, 6.0, "", fontsize=11, fontweight="bold", color="#0F172A", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#CBD5E1"), zorder=10)

    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-3.8, 7.2)
    ax.set_aspect("equal")
    ax.set_title("Navegação AMOR-Nav no BARN (Mundo 200)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Posição Lateral X (m)", fontsize=10)
    ax.set_ylabel("Posição Longitudinal Y (m)", fontsize=10)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)

    def update(frame_idx):
        idx = frame_indices[frame_idx]
        x, y, yaw = traj_x[idx], traj_y[idx], traj_yaw[idx]
        t = traj_t[idx]

        line_traj.set_data(traj_x[:idx+1], traj_y[:idx+1])
        corners = get_jackal_footprint_corners(x, y, yaw)
        chassis_poly.set_xy(corners)

        front_x = x + 0.254 * math.cos(yaw)
        front_y = y + 0.254 * math.sin(yaw)
        heading_line.set_data([x, front_x], [y, front_y])

        time_text.set_text(f"t = {t:4.1f} s | x = {x:4.2f} m")
        return line_traj, chassis_poly, heading_line, time_text

    anim = animation.FuncAnimation(fig, update, frames=len(frame_indices), interval=60, blit=True)
    anim.save(output_gif, writer="pillow", fps=16)
    plt.close(fig)
    print(f"[OK] GIF gerado em: {output_gif}")


if __name__ == "__main__":
    main()
