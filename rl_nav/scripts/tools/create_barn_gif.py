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

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors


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
    parser = argparse.ArgumentParser(description="Gera GIF animado Tri-Pane: Trajetoria A*, Simulacao Isaac Lab 3D e HLP em tempo real")
    parser.add_argument("--video", type=str, default="logs/videos/barn_200_sim3d.mp4", help="Caminho do video MP4 da simulacao 3D")
    parser.add_argument("--telemetry", type=str, default=None, help="Caminho do arquivo .npz de telemetria sincronizada")
    parser.add_argument("--world", type=int, default=200, help="Indice do mundo BARN (padrao: 200)")
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(repo_root, "../docs/media/barn/barn_world_200_navigation.gif"),
        help="Caminho do arquivo GIF de saida",
    )
    parser.add_argument("--fps", type=int, default=14, help="Frames por segundo do GIF final")
    parser.add_argument("--max-frames", type=int, default=72, help="Numero maximo de frames no GIF final")
    args = parser.parse_args()

    video_path = os.path.abspath(args.video) if os.path.isabs(args.video) else os.path.join(repo_root, args.video)
    output_gif = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_gif), exist_ok=True)

    telemetry_path = args.telemetry
    if telemetry_path is None:
        default_npz = os.path.splitext(video_path)[0] + "_telemetry.npz"
        if os.path.exists(default_npz):
            telemetry_path = default_npz

    if not os.path.exists(video_path) or not telemetry_path or not os.path.exists(telemetry_path):
        raise FileNotFoundError(f"Video ({video_path}) ou telemetria ({telemetry_path}) nao encontrados.")

    print(f"[INFO] Carregando video 3D do Isaac Lab: {video_path}")
    print(f"[INFO] Carregando telemetria: {telemetry_path}")

    reader = imageio.get_reader(video_path)
    total_frames = reader.count_frames()

    data = np.load(telemetry_path)
    times = data["times"]
    weights = data["weights"]
    clearances = data["clearances"]
    vels = data["vels"]
    status = data["status"]
    poses = data["poses"]

    ds = load_barn_dataset_tensors(device="cpu")
    n_cyl = int(ds.cylinder_counts[args.world].item())
    cylinders = ds.cylinder_positions_local[args.world, :n_cyl, :2].numpy()

    ref_path_full = ds.reference_paths_local[args.world].numpy()
    valid_mask = np.where(np.linalg.norm(np.diff(ref_path_full, axis=0), axis=1) > 1e-4)[0]
    ref_path = ref_path_full[:valid_mask[-1] + 2] if len(valid_mask) > 0 else ref_path_full

    dx = np.diff(poses[:, 0], prepend=poses[0, 0])
    dy = np.diff(poses[:, 1], prepend=poses[0, 1])
    yaws = np.arctan2(dy, dx)
    for i in range(1, len(yaws)):
        if np.hypot(dx[i], dy[i]) < 0.01:
            yaws[i] = yaws[i - 1]

    n_samples = min(total_frames, len(times))
    step = max(1, n_samples // args.max_frames)
    frame_indices = list(range(0, n_samples, step))
    total_dur = times[-1]

    print(f"[INFO] Renderizando animacao Tri-Pane ({len(frame_indices)} frames a {args.fps} FPS)...")

    fig = plt.figure(figsize=(16.5, 7.2), dpi=110)
    fig.patch.set_facecolor("#FFFFFF")

    gs = GridSpec(
        3, 3,
        width_ratios=[0.78, 1.05, 1.25],
        height_ratios=[1.3, 1.0, 1.0],
        hspace=0.35,
        wspace=0.22,
        left=0.04,
        right=0.98,
        top=0.90,
        bottom=0.09
    )

    # ----------------------------------------------------
    # PAINEL 1 (ESQUERDA): Trajetória Global A* e Arena 2D
    # ----------------------------------------------------
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.set_facecolor("#F8FAFC")
    ax_map.set_title("1. Planejamento Global A* e Trajetoria 2D", fontsize=11.0, fontweight="bold", color="#0F172A", pad=8)
    ax_map.set_xlabel("Lateral X (m)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_map.set_ylabel("Longitudinal Y (m)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_map.set_xlim(-2.4, 2.4)
    ax_map.set_ylim(-4.2, 7.2)
    ax_map.set_aspect("equal")
    ax_map.tick_params(colors="#334155", labelsize=8.5)
    ax_map.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
    for spine in ax_map.spines.values():
        spine.set_edgecolor("#94A3B8")

    # Paredes e delimitação
    ax_map.axvspan(-2.4, -2.175, facecolor="#CBD5E1", alpha=0.7)
    ax_map.axvspan(2.175, 2.4, facecolor="#CBD5E1", alpha=0.7)
    ax_map.axvline(-2.175, color="#1E3A8A", linewidth=2.2)
    ax_map.axvline(2.175, color="#1E3A8A", linewidth=2.2)

    # Cilindros e inflação analítica
    for cx, cy in cylinders:
        ax_map.add_patch(patches.Circle((cx, cy), 0.075 + 0.15, facecolor="#F59E0B", alpha=0.28, edgecolor="none", zorder=2))
        ax_map.add_patch(patches.Circle((cx, cy), 0.075, facecolor="#B91C1C", edgecolor="#7F1D1D", linewidth=0.7, zorder=3))

    # Rota de referência A*
    ax_map.plot(ref_path[:, 0], ref_path[:, 1], color="#0F766E", linestyle="--", linewidth=2.0, alpha=0.9, label="Rota A* (BARN)", zorder=4)

    # Partida e meta
    ax_map.scatter([0.0], [-3.5], color="#15803D", marker="o", s=55, zorder=5, label="Partida (0, -3.5)")
    ax_map.add_patch(patches.Circle((0.0, 6.5), 0.35, facecolor="#10B981", edgecolor="#047857", linewidth=1.6, alpha=0.35, zorder=4))
    ax_map.scatter([0.0], [6.5], color="#065F46", marker="*", s=170, zorder=5, label="Alvo (0, 6.5)")

    line_traj, = ax_map.plot([], [], color="#1D4ED8", linewidth=2.4, zorder=6, label="Trajetoria Jackal")
    chassis_poly = patches.Polygon([[0, 0], [0, 0], [0, 0], [0, 0]], closed=True, facecolor="#3B82F6", edgecolor="#1E3A8A", linewidth=1.8, alpha=0.9, zorder=7)
    ax_map.add_patch(chassis_poly)
    heading_line, = ax_map.plot([], [], color="#FFFFFF", linewidth=2.2, zorder=8)
    carrot_marker, = ax_map.plot([], [], "x", color="#0F172A", markersize=8.5, markeredgewidth=2.2, zorder=9, label="Carrot Point")

    ax_map.legend(loc="lower left", fontsize=7.8, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A", framealpha=0.94)

    # ----------------------------------------------------
    # PAINEL 2 (CENTRO): Simulação 3D no Isaac Lab
    # ----------------------------------------------------
    ax_sim = fig.add_subplot(gs[:, 1])
    ax_sim.set_facecolor("#FFFFFF")
    ax_sim.axis("off")

    init_frame_idx = min(10, total_frames - 1)
    f0 = reader.get_data(init_frame_idx)[50:720, 260:1020]
    im_sim = ax_sim.imshow(f0, vmin=0, vmax=255)
    ax_sim.set_title("2. Simulador Isaac Lab 3D (Clearpath Jackal)", fontsize=11.0, fontweight="bold", color="#0F172A", pad=8)

    sim_badge = ax_sim.text(
        0.03, 0.94, "", transform=ax_sim.transAxes, fontsize=9.2, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", alpha=0.92, edgecolor="#94A3B8", linewidth=1.2)
    )

    # ----------------------------------------------------
    # PAINEL 3 (DIREITA): Telemetria e Decisões da HLP
    # ----------------------------------------------------
    # Cores de alto contraste para as 3 linhas da HLP sobre fundo branco:
    # w_vel: Azul Royal Forte (#0052CC)
    # w_seg: Vermelho Carmesim Vivo (#D90429)
    # w_suav: Verde Floresta Escuro (#15803D) / Laranja Escuro
    COLOR_W_VEL = "#0052CC"
    COLOR_W_SEG = "#D90429"
    COLOR_W_SUAV = "#009E2A"

    # Subplot 3.1: Pesos de Pareto
    ax_w = fig.add_subplot(gs[0, 2])
    ax_w.set_facecolor("#FFFFFF")
    ax_w.set_title("3. Tomada de Decisao da HLP: Pesos de Preferencia", fontsize=10.5, fontweight="bold", color="#0F172A", pad=5)
    ax_w.set_ylabel(r"$\mathbf{w}_t \in \Delta^2$", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_w.set_xlim(0, total_dur)
    ax_w.set_ylim(-0.06, 1.08)
    ax_w.set_yticks([0.0, 0.5, 1.0])
    ax_w.tick_params(colors="#334155", labelsize=8.5)
    ax_w.grid(True, linestyle=":", alpha=0.65, color="#CBD5E1")
    for spine in ax_w.spines.values():
        spine.set_edgecolor("#94A3B8")

    ax_w.plot(times, weights[:, 0], color=COLOR_W_VEL, linewidth=1.1, alpha=0.22, linestyle=":")
    ax_w.plot(times, weights[:, 1], color=COLOR_W_SEG, linewidth=1.1, alpha=0.22, linestyle=":")
    ax_w.plot(times, weights[:, 2], color=COLOR_W_SUAV, linewidth=1.1, alpha=0.22, linestyle=":")

    line_w_vel, = ax_w.plot([], [], color=COLOR_W_VEL, linewidth=2.5, label=r"$w_{\mathrm{vel}}$ (Velocidade)")
    line_w_seg, = ax_w.plot([], [], color=COLOR_W_SEG, linewidth=2.6, label=r"$w_{\mathrm{seg}}$ (Seguranca)")
    line_w_suav, = ax_w.plot([], [], color=COLOR_W_SUAV, linewidth=2.4, linestyle="-.", label=r"$w_{\mathrm{suav}}$ (Suavidade)")
    marker_w_vel, = ax_w.plot([], [], "o", color=COLOR_W_VEL, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8)
    marker_w_seg, = ax_w.plot([], [], "s", color=COLOR_W_SEG, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8)
    marker_w_suav, = ax_w.plot([], [], "^", color=COLOR_W_SUAV, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8)
    cursor_w = ax_w.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8)
    w_status_badge = ax_w.text(
        0.02, 0.77, "", transform=ax_w.transAxes, fontsize=8.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95)
    )
    ax_w.legend(loc="upper right", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A", ncol=3)

    # Subplot 3.2: Velocidade Linear
    ax_v = fig.add_subplot(gs[1, 2], sharex=ax_w)
    ax_v.set_facecolor("#FFFFFF")
    ax_v.set_title("Resposta Cinematica: Velocidade Linear e Crawling", fontsize=10.5, fontweight="bold", color="#0F172A", pad=5)
    ax_v.set_ylabel(r"$v_x\ (\mathrm{m/s})$", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_v.set_ylim(-0.1, 2.2)
    ax_v.set_yticks([0.0, 1.0, 2.0])
    ax_v.tick_params(colors="#334155", labelsize=8.5)
    ax_v.grid(True, linestyle=":", alpha=0.65, color="#CBD5E1")
    for spine in ax_v.spines.values():
        spine.set_edgecolor("#94A3B8")

    ax_v.plot(times, vels[:, 0], color="#0052CC", linewidth=1.1, alpha=0.22, linestyle=":")
    line_vx, = ax_v.plot([], [], color="#0052CC", linewidth=2.3, label=r"$v_x$ Jackal")
    ax_v.axhline(0.40, color="#D97706", linestyle="--", linewidth=1.5, label="Crawling DWA (0.40 m/s)")
    cursor_v = ax_v.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8)
    ax_v.legend(loc="upper left", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A")

    # Subplot 3.3: Folga Analítica
    ax_clr = fig.add_subplot(gs[2, 2], sharex=ax_w)
    ax_clr.set_facecolor("#FFFFFF")
    ax_clr.set_title("Folga Analitica de Obstaculos ao Chassi (SDF 2D)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=5)
    ax_clr.set_ylabel("Folga (m)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_clr.set_xlabel("Tempo Simulado (s)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_clr.set_ylim(-0.05, 1.2)
    ax_clr.set_yticks([0.0, 0.35, 0.8])
    ax_clr.tick_params(colors="#334155", labelsize=8.5)
    ax_clr.grid(True, linestyle=":", alpha=0.65, color="#CBD5E1")
    for spine in ax_clr.spines.values():
        spine.set_edgecolor("#94A3B8")

    ax_clr.plot(times, clearances, color="#D90429", linewidth=1.1, alpha=0.22, linestyle=":")
    line_clr, = ax_clr.plot([], [], color="#D90429", linewidth=2.3, label=r"$d_{\mathrm{min}}$ ao Chassi")
    ax_clr.axhline(0.35, color="#D97706", linestyle="--", linewidth=1.4, label="Alerta (0.35 m)")
    ax_clr.axhline(0.10, color="#7F1D1D", linestyle="-", linewidth=1.3, label="Critica (0.10 m)")
    cursor_clr = ax_clr.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8)
    ax_clr.legend(loc="upper right", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A")

    fig.suptitle(
        f"Mundo {args.world}",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.97
    )

    gif_frames = []

    for k, idx in enumerate(frame_indices):
        t_k = times[idx]
        w_k = weights[idx]
        v_k = vels[idx, 0]
        c_k = clearances[idx]
        st_k = status[idx]
        px, py = poses[idx, 0], poses[idx, 1]
        yaw = yaws[idx]

        # Atualização do Mapa 2D
        line_traj.set_data(poses[:idx+1, 0], poses[:idx+1, 1])
        corners = get_jackal_footprint_corners(px, py, yaw)
        chassis_poly.set_xy(corners)

        front_x = px + 0.254 * np.cos(yaw)
        front_y = py + 0.254 * np.sin(yaw)
        heading_line.set_data([px, front_x], [py, front_y])

        dists_to_ref = np.linalg.norm(ref_path - np.array([px, py]), axis=1)
        closest_ref_idx = np.argmin(dists_to_ref)
        carrot_idx = min(len(ref_path) - 1, closest_ref_idx + 4)
        carrot_pt = ref_path[carrot_idx]
        carrot_marker.set_data([carrot_pt[0]], [carrot_pt[1]])

        # Atualização da Simulação 3D
        raw_frame = reader.get_data(idx)
        if raw_frame.max() == 0:
            raw_frame = reader.get_data(min(10, total_frames - 1))
        cropped_frame = raw_frame[50:720, 260:1020]
        im_sim.set_data(cropped_frame)

        st_color = "#047857" if "SUCESSO" in str(st_k) else "#0F172A"
        sim_badge.set_text(f"t = {t_k:4.1f}s | v = {v_k:4.2f} m/s | Folga = {c_k:4.2f}m\nStatus: {st_k}")
        sim_badge.set_color(st_color)

        # Atualização da HLP
        mask = times <= t_k
        line_w_vel.set_data(times[mask], weights[mask, 0])
        line_w_seg.set_data(times[mask], weights[mask, 1])
        line_w_suav.set_data(times[mask], weights[mask, 2])

        marker_w_vel.set_data([t_k], [w_k[0]])
        marker_w_seg.set_data([t_k], [w_k[1]])
        marker_w_suav.set_data([t_k], [w_k[2]])
        cursor_w.set_xdata([t_k, t_k])

        if w_k[1] >= 0.50:
            regime = f"HLP: SEGURANCA MAXIMA (w_seg={w_k[1]:0.2f})"
            bg, fg, edge = "#FEE2E2", "#991B1B", "#DC2626"
        elif w_k[0] >= 0.35:
            regime = f"HLP: VELOCIDADE CRUZEIRO (w_vel={w_k[0]:0.2f})"
            bg, fg, edge = "#DBEAFE", "#1E40AF", "#2563EB"
        else:
            regime = f"HLP: SUAVIZACAO / TRANSICAO (w_suav={w_k[2]:0.2f})"
            bg, fg, edge = "#DCFCE7", "#166534", "#16A34A"

        w_status_badge.set_text(regime)
        w_status_badge.set_bbox(dict(boxstyle="round,pad=0.25", facecolor=bg, edgecolor=edge, alpha=0.95, linewidth=1.2))
        w_status_badge.set_color(fg)

        line_vx.set_data(times[mask], vels[mask, 0])
        cursor_v.set_xdata([t_k, t_k])

        line_clr.set_data(times[mask], clearances[mask])
        cursor_clr.set_xdata([t_k, t_k])

        fig.canvas.draw()
        buf = fig.canvas.buffer_rgba()
        pil_img = Image.fromarray(np.asarray(buf)).convert("RGB")
        pil_img = pil_img.resize((1500, 655), Image.Resampling.LANCZOS).quantize(colors=256, method=Image.Quantize.MAXCOVERAGE)
        gif_frames.append(pil_img)

        if (k + 1) % 20 == 0 or k == len(frame_indices) - 1:
            print(f"Frame {k+1}/{len(frame_indices)} gerado...")

    plt.close(fig)
    reader.close()

    print(f"[INFO] Salvando GIF animado Tri-Pane em: {output_gif}...")
    gif_frames[0].save(
        output_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    file_size_mb = os.path.getsize(output_gif) / (1024 * 1024)
    print(f"[OK] GIF Tri-Pane gerado com sucesso! Tamanho: {file_size_mb:.2f} MB ({len(gif_frames)} frames a {args.fps} FPS)")


if __name__ == "__main__":
    main()
