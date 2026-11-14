#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Gerador de graficos no estilo da Figura 8 do artigo AMOR (Alegre et al.,
# ACM TOG / SIGGRAPH 2025): Filmstrip de snapshots de navegacao no topo
# sincronizado com subplots empilhados da adaptacao dinamica dos pesos de
# preferencia w_t e variaveis de atuacao / folga fisica no benchmark BARN.
# ==============================================================================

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
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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


def load_world_cylinders(world_idx: int) -> np.ndarray:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    grid_path = os.path.join(repo_root, "assets", "data", "barn", "BARN_dataset", "grid_files", f"grid_{world_idx}.npy")
    if not os.path.isfile(grid_path):
        return np.zeros((0, 2), dtype=np.float32)

    grid = np.load(grid_path)
    cell_size = 0.15
    r_upper = -29 * cell_size - 0.075
    c_lower = 0.075
    c_upper = 0.075 + 5.0
    c_field = c_lower + cell_size
    while c_field <= c_upper:
        c_field += cell_size

    shift_x, shift_y = 2.25, -6.50
    coords = []
    rows, cols = grid.shape
    for r in range(1, rows - 1):
        for c in range(cols):
            if grid[r, c] == 1:
                surrounded = (
                    0 < r < rows - 1
                    and 0 < c < cols - 1
                    and np.all(grid[r - 1 : r + 2, c - 1 : c + 2] == 1)
                )
                if not surrounded:
                    coords.append((r_upper + r * cell_size + shift_x, c_field + c * cell_size + shift_y))
    return np.asarray(coords, dtype=np.float32)


def draw_arena_snapshot(ax, cylinders, ref_arr, x, y, yaw, title, box_color):
    ax.set_facecolor("#F8FAFC")
    # Paredes laterais
    ax.axvline(-2.175, color="#1E3A8A", linewidth=2.0)
    ax.axvline(2.175, color="#1E3A8A", linewidth=2.0)
    ax.axhline(-3.5, color="#94A3B8", linewidth=1.0, linestyle="--")
    ax.axhline(6.5, color="#94A3B8", linewidth=1.0, linestyle="--")

    # Cilindros
    for cx, cy in cylinders:
        ax.add_patch(patches.Circle((cx, cy), 0.075 + 0.14, facecolor="#FEF3C7", edgecolor="none", alpha=0.5, zorder=2))
        ax.add_patch(patches.Circle((cx, cy), 0.075, facecolor="#DC2626", edgecolor="#991B1B", linewidth=0.8, zorder=3))

    # Rota A*
    if len(ref_arr) > 0:
        ax.plot(ref_arr[:, 0], ref_arr[:, 1], color="#059669", linestyle="--", linewidth=1.2, alpha=0.7, zorder=4)

    # Alvo
    ax.scatter([0.0], [6.5], color="#10B981", marker="*", s=120, zorder=5)

    # Chassi do Robô
    corners = get_jackal_footprint_corners(x, y, yaw)
    poly = patches.Polygon(corners, closed=True, facecolor="#2563EB", edgecolor="#1E40AF", linewidth=1.5, zorder=6)
    ax.add_patch(poly)
    front_x = x + 0.254 * math.cos(yaw)
    front_y = y + 0.254 * math.sin(yaw)
    ax.plot([x, front_x], [y, front_y], color="#FFFFFF", linewidth=2.0, zorder=7)

    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-3.8, 7.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    # Borda colorida em torno do snapshot estilo filmstrip AMOR
    for spine in ax.spines.values():
        spine.set_edgecolor(box_color)
        spine.set_linewidth(3.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#1E293B", pad=4)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    parser = argparse.ArgumentParser(description="Plota telemetria no estilo da Figura 8 do AMOR (SIGGRAPH 2025)")
    parser.add_argument("--bag", type=str, default="bags/barn_world_200_retrained_dwa", help="Caminho para o ROS 2 bag")
    parser.add_argument("--world", type=int, default=200, help="Indice do mundo BARN")
    parser.add_argument("--episode", type=int, default=0, help="Indice do episodio a plotar")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(repo_root, "../docs/media/barn/amor_adaptive_weights_barn.png"),
        help="Caminho do arquivo PNG de saida",
    )
    args = parser.parse_args()

    bag_path = os.path.abspath(args.bag) if os.path.isabs(args.bag) else os.path.join(repo_root, args.bag)
    path_file = os.path.join(repo_root, f"assets/data/barn/BARN_dataset/path_files/path_{args.world}.npy")
    output_png = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_png), exist_ok=True)

    cylinders = load_world_cylinders(args.world)
    ref_arr = np.load(path_file) if os.path.exists(path_file) else np.zeros((0, 2))

    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: get_message(t.type) for t in topic_types}

    odom_times, odom_poses, odom_yaws, odom_vels = [], [], [], []
    hlp_times, hlp_weights = [], []
    clr_times, clr_min, clr_ahead, clr_side = [], [], [], []

    while reader.has_next():
        topic, data, stamp = reader.read_next()
        t = float(stamp) * 1e-9
        if topic == "/jackal/odom":
            msg = deserialize_message(data, type_map[topic])
            pos = [msg.pose.pose.position.x, msg.pose.pose.position.y]
            q = msg.pose.pose.orientation
            yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
            vx = msg.twist.twist.linear.x
            wz = msg.twist.twist.angular.z
            odom_times.append(t)
            odom_poses.append(pos)
            odom_yaws.append(yaw)
            odom_vels.append([vx, wz])
        elif topic == "/jackal/hlp_preference":
            msg = deserialize_message(data, type_map[topic])
            hlp_times.append(t)
            hlp_weights.append([msg.x, msg.y, msg.z])
        elif topic == "/jackal/clearance_dir":
            msg = deserialize_message(data, type_map[topic])
            clr_times.append(t)
            clr_ahead.append(msg.y)
            clr_side.append(msg.z)
            clr_min.append(msg.x)

    odom_times = np.array(odom_times)
    odom_poses = np.array(odom_poses)
    odom_yaws = np.array(odom_yaws)
    odom_vels = np.array(odom_vels)
    hlp_times = np.array(hlp_times)
    hlp_weights = np.array(hlp_weights)
    clr_times = np.array(clr_times)
    clr_ahead = np.array(clr_ahead)
    clr_side = np.array(clr_side)
    clr_min = np.array(clr_min)

    # Identifica limites de episodios por saltos de odom
    dists = np.linalg.norm(np.diff(odom_poses, axis=0), axis=1)
    jump_indices = np.where(dists > 1.5)[0]
    ep_starts = [0] + (jump_indices + 1).tolist()
    ep_ends = jump_indices.tolist() + [len(odom_poses) - 1]

    # Seleciona o episodio solicitado
    ep_idx = args.episode if args.episode < len(ep_starts) else 0
    s_idx, e_idx = ep_starts[ep_idx], ep_ends[ep_idx]
    t0 = odom_times[s_idx]
    t_end = odom_times[e_idx]

    t_odom = odom_times[s_idx:e_idx] - t0
    p_odom = odom_poses[s_idx:e_idx]
    yaw_odom = odom_yaws[s_idx:e_idx]
    v_odom = odom_vels[s_idx:e_idx]

    # Recorta HLP e Clearance para o mesmo intervalo de tempo
    mask_hlp = (hlp_times >= t0) & (hlp_times <= t_end)
    t_hlp = hlp_times[mask_hlp] - t0
    w_hlp = hlp_weights[mask_hlp]

    mask_clr = (clr_times >= t0) & (clr_times <= t_end)
    t_clr = clr_times[mask_clr] - t0
    c_ahead = clr_ahead[mask_clr]
    c_side = clr_side[mask_clr]
    c_min = clr_min[mask_clr]

    dur_total = t_odom[-1]

    # Delimita as 4 fases com base na progressao longitudinal y do robo no BARN:
    # y < -1.5m: Partida Aberta
    # -1.5m <= y < 0.5m: Entrada no Gargalo
    # 0.5m <= y < 3.2m: Passagem Estreita (DWA)
    # y >= 3.2m: Reta Final (Goal)
    y_vals = p_odom[:, 1]
    idx_p1_end = np.where(y_vals >= -1.5)[0]
    t_p1_end = t_odom[idx_p1_end[0]] if len(idx_p1_end) > 0 else 0.20 * dur_total

    idx_p2_end = np.where(y_vals >= 0.5)[0]
    t_p2_end = t_odom[idx_p2_end[0]] if len(idx_p2_end) > 0 else 0.50 * dur_total

    idx_p3_end = np.where(y_vals >= 3.2)[0]
    t_p3_end = t_odom[idx_p3_end[0]] if len(idx_p3_end) > 0 else 0.80 * dur_total

    snap_1 = t_p1_end * 0.5
    snap_2 = (t_p1_end + t_p2_end) * 0.5
    snap_3 = (t_p2_end + t_p3_end) * 0.5
    snap_4 = min(dur_total - 0.2, (t_p3_end + dur_total) * 0.5)

    phases = [
        {"name": "1. Partida Aberta", "t_range": (0.0, t_p1_end), "color": "#F43F5E", "alpha": 0.15, "snap_t": snap_1},
        {"name": "2. Entrada no Gargalo", "t_range": (t_p1_end, t_p2_end), "color": "#EAB308", "alpha": 0.18, "snap_t": snap_2},
        {"name": "3. Passagem Estreita (DWA)", "t_range": (t_p2_end, t_p3_end), "color": "#10B981", "alpha": 0.15, "snap_t": snap_3},
        {"name": "4. Reta Final (Goal)", "t_range": (t_p3_end, dur_total), "color": "#8B5CF6", "alpha": 0.15, "snap_t": snap_4},
    ]

    fig = plt.figure(figsize=(15, 11), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    # GridSpec: Linha superior com 4 filmstrips (snapshots), abaixo 6 subplots empilhados
    gs = GridSpec(8, 4, figure=fig, height_ratios=[2.3, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], hspace=0.15, wspace=0.12, left=0.08, right=0.96, top=0.94, bottom=0.06)

    # 1. FILMSTRIP SUPERIOR: 4 Snapshots da Navegação
    for p_idx, phase in enumerate(phases):
        ax_snap = fig.add_subplot(gs[0, p_idx])
        snap_t = phase["snap_t"]
        idx_snap = np.argmin(np.abs(t_odom - snap_t))
        sx, sy = p_odom[idx_snap, 0], p_odom[idx_snap, 1]
        syaw = yaw_odom[idx_snap]
        draw_arena_snapshot(ax_snap, cylinders, ref_arr, sx, sy, syaw, f"{phase['name']}\n(t ≈ {snap_t:.1f}s)", phase["color"])

    # Linha separadora discreta
    ax_div = fig.add_subplot(gs[1, :])
    ax_div.axis("off")

    # Configuração dos 6 Subplots Empilhados (estilo exato Fig. 8 AMOR)
    # 1. w_progresso (Progresso / Velocidade)
    # 2. w_seguranca (Segurança / Folga de Obstáculos)
    # 3. w_suavidade (Suavidade de Ação / Controle)
    # 4. Velocidade Linear v_x (m/s)
    # 5. Velocidade Angular w_z (rad/s)
    # 6. Folgas Analíticas d_min, d_ahead, d_side (m)
    stacked_axes = []
    for r in range(2, 8):
        share = stacked_axes[0] if len(stacked_axes) > 0 else None
        ax = fig.add_subplot(gs[r, :], sharex=share)
        ax.set_facecolor("#FFFFFF")
        ax.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
        # Aplica o sombreamento colorido das 4 fases em cada subplot
        for phase in phases:
            ax.axvspan(phase["t_range"][0], phase["t_range"][1], facecolor=phase["color"], alpha=phase["alpha"], zorder=1)
        stacked_axes.append(ax)

    # 1. Subplot w_progresso
    ax0 = stacked_axes[0]
    ax0.plot(t_hlp, w_hlp[:, 0], color="#2563EB", linewidth=2.0, zorder=3, label=r"$w_{\mathrm{prog}}$ (Progresso)")
    ax0.set_ylabel(r"$w_{\mathrm{prog}}$", fontsize=11, fontweight="bold", labelpad=8)
    ax0.set_ylim(-0.05, 1.05)
    ax0.set_yticks([0.0, 0.5, 1.0])

    # 2. Subplot w_seguranca
    ax1 = stacked_axes[1]
    ax1.plot(t_hlp, w_hlp[:, 1], color="#DC2626", linewidth=2.0, zorder=3, label=r"$w_{\mathrm{safe}}$ (Segurança)")
    ax1.axhline(0.40, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.7, label="Piso Analítico (0.40)")
    ax1.set_ylabel(r"$w_{\mathrm{safe}}$", fontsize=11, fontweight="bold", labelpad=8)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_yticks([0.0, 0.5, 1.0])

    # 3. Subplot w_suavidade
    ax2 = stacked_axes[2]
    ax2.plot(t_hlp, w_hlp[:, 2], color="#059669", linewidth=2.0, zorder=3, label=r"$w_{\mathrm{smooth}}$ (Suavidade)")
    ax2.set_ylabel(r"$w_{\mathrm{smooth}}$", fontsize=11, fontweight="bold", labelpad=8)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_yticks([0.0, 0.5, 1.0])

    # 4. Subplot Velocidade Linear
    ax3 = stacked_axes[3]
    ax3.plot(t_odom, v_odom[:, 0], color="#0284C7", linewidth=2.0, zorder=3, label=r"$v_x$ (Real)")
    ax3.axhline(0.40, color="#64748B", linestyle="--", linewidth=1.2, alpha=0.8, label="Crawling DWA (0.40 m/s)")
    ax3.set_ylabel(r"$v_x\ \mathrm{(m/s)}$", fontsize=11, fontweight="bold", labelpad=8)
    ax3.set_ylim(-0.1, 2.2)
    ax3.set_yticks([0.0, 1.0, 2.0])

    # 5. Subplot Velocidade Angular
    ax4 = stacked_axes[4]
    ax4.plot(t_odom, v_odom[:, 1], color="#7C3AED", linewidth=1.8, zorder=3, label=r"$\omega_z$ (Real)")
    ax4.axhline(0.0, color="#94A3B8", linestyle="-", linewidth=0.8, zorder=2)
    ax4.set_ylabel(r"$\omega_z\ \mathrm{(rad/s)}$", fontsize=11, fontweight="bold", labelpad=8)
    ax4.set_ylim(-2.2, 2.2)
    ax4.set_yticks([-2.0, 0.0, 2.0])

    # 6. Subplot Folgas Analíticas (SDF 2D)
    ax5 = stacked_axes[5]
    ax5.plot(t_clr, c_min, color="#B91C1C", linewidth=2.0, zorder=4, label=r"$d_{\mathrm{min}}$ (Chassi)")
    ax5.plot(t_clr, c_ahead, color="#EA580C", linestyle="--", linewidth=1.4, zorder=3, label=r"$d_{\mathrm{ahead}}$ (Frontal)")
    ax5.plot(t_clr, c_side, color="#0D9488", linestyle="-.", linewidth=1.4, zorder=3, label=r"$d_{\mathrm{side}}$ (Lateral)")
    ax5.axhline(0.0, color="#991B1B", linestyle="-", linewidth=1.0, label="Contato Físico (0.0 m)")
    ax5.set_ylabel(r"$\mathrm{Folga}\ \mathrm{(m)}$", fontsize=11, fontweight="bold", labelpad=8)
    ax5.set_ylim(-0.05, 1.4)
    ax5.set_yticks([0.0, 0.5, 1.0])
    ax5.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.9)

    # Esconde x-ticks dos subplots superiores
    for ax in stacked_axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    ax5.set_xlim(0.0, dur_total)
    ax5.set_xlabel("Tempo de Navegação (s)", fontsize=11, fontweight="bold", labelpad=6)

    # Título Geral e Legenda no estilo oficial SIGGRAPH
    fig.text(
        0.5, 0.98,
        "Fig. 8 Adaptada (AMOR-Nav): Visualização da Política de Alto Nível (HLP) ao Longo das Fases de Navegação",
        fontsize=13, fontweight="bold", ha="center", color="#0F172A"
    )

    plt.savefig(output_png, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"[OK] Gráfico estilo AMOR Figura 8 gerado em: {output_png}")


if __name__ == "__main__":
    main()
