#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Renderizador CPU otimizado (com blitting) para GIFs Tri-Pane do benchmark BARN."""

from __future__ import annotations

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image


COLOR_W_VEL = "#0052CC"
COLOR_W_SEG = "#D90429"
COLOR_W_SUAV = "#009E2A"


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


def render_world_gif_from_npz(
    npz_path: str,
    output_gif: str,
    fps: int = 12,
    max_frames: int = 85,
    width: int = 1400,
    height: int = 610,
    delete_npz: bool = False,
) -> tuple[int, str, float]:
    """Compõe um GIF Tri-Pane a partir de um arquivo .npz contendo frames 3D e telemetria."""
    data = np.load(npz_path, allow_pickle=False)
    world_id = int(data["world_id"])
    frames_3d = data["frames_3d"]
    frame_step_indices = data["frame_step_indices"]
    times = data["times"]
    weights = data["weights"]
    clearances = data["clearances"]
    vels = data["vels"]
    poses = data["poses"]
    yaws = data["yaws"]
    status = data["status"]
    cylinders = data["cylinders"]
    ref_path = data["ref_path"]
    outcome = str(data["outcome"])

    n_vid = len(frames_3d)
    if n_vid == 0 or len(times) == 0:
        raise ValueError(f"Mundo {world_id}: nenhum frame ou telemetria gravado em {npz_path}")

    if n_vid > max_frames:
        sel = np.linspace(0, n_vid - 1, max_frames).round().astype(int)
        sel = np.unique(sel)
    else:
        sel = np.arange(n_vid)

    total_dur = max(float(times[-1]), 0.1)

    fig = plt.figure(figsize=(16.5, 7.2), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(f"Mundo {world_id}", fontsize=15.0, fontweight="bold", color="#0F172A", y=0.97)

    gs = GridSpec(
        3, 3,
        width_ratios=[0.78, 1.05, 1.25],
        height_ratios=[1.3, 1.0, 1.0],
        hspace=0.35,
        wspace=0.22,
        left=0.04,
        right=0.98,
        top=0.90,
        bottom=0.09,
    )

    # Painel 1: Caminho de referencia do dataset BARN e trajetoria 2D
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.set_facecolor("#F8FAFC")
    ax_map.set_title("1. Caminho de Referencia (BARN) e Trajetoria 2D", fontsize=11.0, fontweight="bold", color="#0F172A", pad=8)
    ax_map.set_xlabel("Lateral X (m)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_map.set_ylabel("Longitudinal Y (m)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_map.set_xlim(-2.4, 2.4)
    ax_map.set_ylim(-4.2, 7.2)
    ax_map.set_aspect("equal")
    ax_map.tick_params(colors="#334155", labelsize=8.5)
    ax_map.grid(True, linestyle=":", alpha=0.6, color="#CBD5E1")
    for spine in ax_map.spines.values():
        spine.set_edgecolor("#94A3B8")

    ax_map.axvspan(-2.4, -2.175, facecolor="#CBD5E1", alpha=0.7)
    ax_map.axvspan(2.175, 2.4, facecolor="#CBD5E1", alpha=0.7)
    ax_map.axvline(-2.175, color="#1E3A8A", linewidth=2.2)
    ax_map.axvline(2.175, color="#1E3A8A", linewidth=2.2)

    for cx, cy in cylinders:
        ax_map.add_patch(patches.Circle((cx, cy), 0.075 + 0.15, facecolor="#F59E0B", alpha=0.28, edgecolor="none", zorder=2))
        ax_map.add_patch(patches.Circle((cx, cy), 0.075, facecolor="#B91C1C", edgecolor="#7F1D1D", linewidth=0.7, zorder=3))

    if len(ref_path) > 0:
        ax_map.plot(ref_path[:, 0], ref_path[:, 1], color="#0F766E", linestyle="--", linewidth=2.0, alpha=0.9, label="Caminho de referência (dataset BARN)", zorder=4)

    ax_map.scatter([0.0], [-3.5], color="#15803D", marker="o", s=55, zorder=5, label="Partida (0, -3.5)")
    ax_map.add_patch(patches.Circle((0.0, 6.5), 0.35, facecolor="#10B981", edgecolor="#047857", linewidth=1.6, alpha=0.35, zorder=4))
    ax_map.scatter([0.0], [6.5], color="#065F46", marker="*", s=170, zorder=5, label="Alvo (0, 6.5)")

    # Placeholders estaticos para legenda (artistas animados nao aparecem no fundo)
    ax_map.plot([], [], color="#1D4ED8", linewidth=2.4, label="Trajetoria Jackal")
    ax_map.plot([], [], "x", color="#0F172A", markersize=8.5, markeredgewidth=2.2, label="Ponto à frente na referência")
    ax_map.legend(loc="lower left", fontsize=7.8, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A", framealpha=0.94)

    # Painel 2: Simulador Isaac Lab 3D
    ax_sim = fig.add_subplot(gs[:, 1])
    ax_sim.set_facecolor("#FFFFFF")
    ax_sim.axis("off")
    ax_sim.set_title("2. Simulador Isaac Lab 3D (Clearpath Jackal)", fontsize=11.0, fontweight="bold", color="#0F172A", pad=8)

    # Painel 3.1: Pesos de Preferencia da HLP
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
    ax_w.plot([], [], color=COLOR_W_VEL, linewidth=2.5, label=r"$w_{\mathrm{vel}}$ (Velocidade)")
    ax_w.plot([], [], color=COLOR_W_SEG, linewidth=2.6, label=r"$w_{\mathrm{seg}}$ (Seguranca)")
    ax_w.plot([], [], color=COLOR_W_SUAV, linewidth=2.4, linestyle="-.", label=r"$w_{\mathrm{suav}}$ (Suavidade)")
    ax_w.legend(loc="upper right", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A", ncol=3)

    # Painel 3.2: Velocidade Linear
    ax_v = fig.add_subplot(gs[1, 2], sharex=ax_w)
    ax_v.set_facecolor("#FFFFFF")
    ax_v.set_title("Resposta Cinematica: Velocidade Linear", fontsize=10.5, fontweight="bold", color="#0F172A", pad=5)
    ax_v.set_ylabel(r"$v_x\ (\mathrm{m/s})$", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_v.set_ylim(-0.3, 2.2)
    ax_v.set_yticks([0.0, 1.0, 2.0])
    ax_v.tick_params(colors="#334155", labelsize=8.5)
    ax_v.grid(True, linestyle=":", alpha=0.65, color="#CBD5E1")
    for spine in ax_v.spines.values():
        spine.set_edgecolor("#94A3B8")

    ax_v.plot(times, vels[:, 0], color="#0052CC", linewidth=1.1, alpha=0.22, linestyle=":")
    ax_v.plot([], [], color="#0052CC", linewidth=2.3, label=r"$v_x$ Jackal (RL Puro)")
    ax_v.legend(loc="upper left", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A")

    # Painel 3.3: Folga Analitica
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
    ax_clr.axhline(0.35, color="#D97706", linestyle="--", linewidth=1.4, label="Alerta (0.35 m)")
    ax_clr.axhline(0.10, color="#7F1D1D", linestyle="-", linewidth=1.3, label="Critica (0.10 m)")
    ax_clr.plot([], [], color="#D90429", linewidth=2.3, label=r"$d_{\mathrm{min}}$ ao Chassi")
    ax_clr.legend(loc="upper right", fontsize=8.0, framealpha=0.94, facecolor="#FFFFFF", edgecolor="#CBD5E1", labelcolor="#0F172A")

    # Artistas dinamicos com animated=True para blitting rapido
    im_sim = ax_sim.imshow(frames_3d[0], vmin=0, vmax=255, animated=True)
    sim_badge = ax_sim.text(
        0.03, 0.94, "", transform=ax_sim.transAxes, fontsize=9.2, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", alpha=0.92, edgecolor="#94A3B8", linewidth=1.2),
        animated=True,
    )

    line_traj, = ax_map.plot([], [], color="#1D4ED8", linewidth=2.4, zorder=6, animated=True)
    chassis_poly = patches.Polygon(
        [[0, 0], [0, 0], [0, 0], [0, 0]], closed=True,
        facecolor="#3B82F6", edgecolor="#1E3A8A", linewidth=1.8, alpha=0.9, zorder=7, animated=True,
    )
    ax_map.add_patch(chassis_poly)
    heading_line, = ax_map.plot([], [], color="#FFFFFF", linewidth=2.2, zorder=8, animated=True)
    carrot_marker, = ax_map.plot([], [], "x", color="#0F172A", markersize=8.5, markeredgewidth=2.2, zorder=9, animated=True)

    line_w_vel, = ax_w.plot([], [], color=COLOR_W_VEL, linewidth=2.5, animated=True)
    line_w_seg, = ax_w.plot([], [], color=COLOR_W_SEG, linewidth=2.6, animated=True)
    line_w_suav, = ax_w.plot([], [], color=COLOR_W_SUAV, linewidth=2.4, linestyle="-.", animated=True)
    marker_w_vel, = ax_w.plot([], [], "o", color=COLOR_W_VEL, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8, animated=True)
    marker_w_seg, = ax_w.plot([], [], "s", color=COLOR_W_SEG, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8, animated=True)
    marker_w_suav, = ax_w.plot([], [], "^", color=COLOR_W_SUAV, markersize=6.5, markeredgecolor="#FFFFFF", markeredgewidth=0.8, animated=True)
    cursor_w = ax_w.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8, animated=True)
    w_status_badge = ax_w.text(
        0.02, 0.77, "", transform=ax_w.transAxes, fontsize=8.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#94A3B8", alpha=0.95),
        animated=True,
    )

    line_vx, = ax_v.plot([], [], color="#0052CC", linewidth=2.3, animated=True)
    cursor_v = ax_v.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8, animated=True)

    line_clr, = ax_clr.plot([], [], color="#D90429", linewidth=2.3, animated=True)
    cursor_clr = ax_clr.axvline(0, color="#475569", linestyle="--", linewidth=1.3, alpha=0.8, animated=True)

    # Renderiza o fundo estatico (incluindo todos os cilindros) apenas UMA vez
    fig.canvas.draw()
    bg_cache = fig.canvas.copy_from_bbox(fig.bbox)

    gif_frames = []
    for pos_i, vid_idx in enumerate(sel):
        step_idx = int(frame_step_indices[vid_idx])
        t_k = float(times[step_idx])
        w_k = weights[step_idx]
        v_k = float(vels[step_idx, 0])
        c_k = float(clearances[step_idx])
        st_k = str(status[step_idx])
        if pos_i == len(sel) - 1:
            st_k = outcome
        px, py = float(poses[step_idx, 0]), float(poses[step_idx, 1])
        yaw = float(yaws[step_idx])

        fig.canvas.restore_region(bg_cache)

        # Painel 1
        line_traj.set_data(poses[: step_idx + 1, 0], poses[: step_idx + 1, 1])
        chassis_poly.set_xy(get_jackal_footprint_corners(px, py, yaw))
        heading_line.set_data([px, px + 0.254 * math.cos(yaw)], [py, py + 0.254 * math.sin(yaw)])
        if len(ref_path) > 0:
            dists_to_ref = np.linalg.norm(ref_path - np.array([px, py]), axis=1)
            carrot_idx = min(len(ref_path) - 1, int(np.argmin(dists_to_ref)) + 4)
            carrot_marker.set_data([ref_path[carrot_idx, 0]], [ref_path[carrot_idx, 1]])

        ax_map.draw_artist(line_traj)
        ax_map.draw_artist(chassis_poly)
        ax_map.draw_artist(heading_line)
        ax_map.draw_artist(carrot_marker)

        # Painel 2
        im_sim.set_data(frames_3d[vid_idx])
        if "SUCESSO" in st_k:
            st_color, st_bg, st_edge = "#047857", "#ECFDF5", "#10B981"
        elif "COLISAO" in st_k or "TIMEOUT" in st_k:
            st_color, st_bg, st_edge = "#B91C1C", "#FEF2F2", "#EF4444"
        else:
            st_color, st_bg, st_edge = "#0F172A", "#FFFFFF", "#94A3B8"
        sim_badge.set_text(f"t = {t_k:4.1f}s | v = {v_k:4.2f} m/s | Folga = {c_k:4.2f}m\nStatus: {st_k}")
        sim_badge.set_color(st_color)
        sim_badge.set_bbox(dict(boxstyle="round,pad=0.35", facecolor=st_bg, alpha=0.94, edgecolor=st_edge, linewidth=1.3))
        ax_sim.draw_artist(im_sim)
        ax_sim.draw_artist(sim_badge)

        # Painel 3
        sl = slice(0, step_idx + 1)
        line_w_vel.set_data(times[sl], weights[sl, 0])
        line_w_seg.set_data(times[sl], weights[sl, 1])
        line_w_suav.set_data(times[sl], weights[sl, 2])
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

        for artist in (line_w_vel, line_w_seg, line_w_suav, marker_w_vel, marker_w_seg, marker_w_suav, cursor_w, w_status_badge):
            ax_w.draw_artist(artist)

        line_vx.set_data(times[sl], vels[sl, 0])
        cursor_v.set_xdata([t_k, t_k])
        ax_v.draw_artist(line_vx)
        ax_v.draw_artist(cursor_v)

        line_clr.set_data(times[sl], clearances[sl])
        cursor_clr.set_xdata([t_k, t_k])
        ax_clr.draw_artist(line_clr)
        ax_clr.draw_artist(cursor_clr)

        fig.canvas.blit(fig.bbox)
        pil_img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        pil_img = pil_img.resize((width, height), Image.Resampling.LANCZOS).quantize(
            colors=256, method=Image.Quantize.MAXCOVERAGE
        )
        gif_frames.append(pil_img)

    plt.close(fig)

    os.makedirs(os.path.dirname(os.path.abspath(output_gif)), exist_ok=True)
    frame_ms = int(round(1000.0 / fps))
    durations = [frame_ms] * len(gif_frames)
    durations[-1] = 900  # Pausa curta no frame final para leitura do desfecho

    gif_frames[0].save(
        output_gif,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    if delete_npz and os.path.exists(npz_path):
        os.remove(npz_path)

    size_mb = os.path.getsize(output_gif) / (1024 * 1024)
    return world_id, outcome, size_mb
