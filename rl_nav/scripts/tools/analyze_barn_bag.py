#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# ==============================================================================
# ATRIBUICAO E ORIGEM:
# Diagnostico analitico multi-episodio e geracao de graficos de telemetria a
# partir de ROS 2 bags gravados no benchmark BARN. Avalia costmap 2D, posicao,
# guinada (yaw), velocidades lineares/angulares (desejada, comandada e real),
# derrapagem lateral (vy), objetivo local (carrot point), clearances direcionais
# e pesos de preferencia de Pareto da HLP.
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
    grid_path = os.path.join(
        repo_root, "assets", "data", "barn", "BARN_dataset", "grid_files", f"grid_{world_idx}.npy"
    )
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


def analyze_bag(bag_path: str, world_idx: int = 200, plot_out: str | None = None):
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr"
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = reader.get_all_topics_and_types()
    type_map = {t.name: get_message(t.type) for t in topic_types}

    sim_times = []
    odom_records = []
    cmd_records = []
    raw_cmd_records = []
    clearance_records = []
    clearance_dir_records = []
    hlp_records = []
    local_goal_records = []
    status_records = []
    reference_path = None
    target_pos = None
    costmap_msg = None

    cur_sim_time = 0.0
    cur_odom = None
    cur_cmd = (0.0, 0.0)
    cur_raw_cmd = (0.0, 0.0)
    cur_clearance = np.nan
    cur_clearance_dir = (np.nan, np.nan, np.nan)
    cur_hlp = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    cur_lg = (0.0, 0.0)
    cur_status = "EP_0:NAVIGATING"

    while reader.has_next():
        topic, data, stamp = reader.read_next()
        msg_type = type_map.get(topic)
        if msg_type is None:
            continue

        msg = deserialize_message(data, msg_type)

        if topic == "/clock":
            cur_sim_time = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

        elif topic == "/jackal/cmd_vel":
            cur_cmd = (float(msg.linear.x), float(msg.angular.z))

        elif topic == "/jackal/raw_cmd_vel":
            cur_raw_cmd = (float(msg.linear.x), float(msg.angular.z))

        elif topic == "/jackal/clearance":
            cur_clearance = float(msg.data)

        elif topic == "/jackal/clearance_dir":
            cur_clearance_dir = (float(msg.x), float(msg.y), float(msg.z))

        elif topic == "/jackal/hlp_preference":
            cur_hlp = (float(msg.x), float(msg.y), float(msg.z))

        elif topic == "/jackal/local_goal":
            cur_lg = (float(msg.point.x), float(msg.point.y))

        elif topic == "/jackal/target" and target_pos is None:
            target_pos = (float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z))

        elif topic == "/jackal/reference_path" and reference_path is None:
            reference_path = [(float(pose.pose.position.x), float(pose.pose.position.y)) for pose in msg.poses]

        elif topic == "/jackal/costmap" and costmap_msg is None:
            costmap_msg = msg

        elif topic == "/jackal/odom":
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
            vx = float(msg.twist.twist.linear.x)
            vy = float(msg.twist.twist.linear.y)
            wz = float(msg.twist.twist.angular.z)
            cur_odom = (float(p.x), float(p.y), float(p.z), yaw, vx, vy, wz)

        elif topic == "/jackal/status":
            cur_status = str(msg.data)
            if cur_odom is not None:
                sim_times.append(cur_sim_time)
                odom_records.append(cur_odom)
                cmd_records.append(cur_cmd)
                raw_cmd_records.append(cur_raw_cmd)
                clearance_records.append(cur_clearance)
                clearance_dir_records.append(
                    cur_clearance_dir if not np.isnan(cur_clearance_dir[0]) else (cur_clearance, cur_clearance, cur_clearance)
                )
                hlp_records.append(cur_hlp)
                local_goal_records.append(cur_lg)
                status_records.append(cur_status)

    if not odom_records:
        print("[ERRO] Nenhuma mensagem de odometria encontrada no bag.")
        return

    sim_times = np.array(sim_times)
    odom_arr = np.array(odom_records)
    cmd_arr = np.array(cmd_records)
    raw_cmd_arr = np.array(raw_cmd_records)
    clear_arr = np.array(clearance_records)
    clear_dir_arr = np.array(clearance_dir_records)
    hlp_arr = np.array(hlp_records)
    lg_arr = np.array(local_goal_records)

    # Segmentacao em episodios por queda de sim_time ou mudanca de prefixo EP_k
    ep_boundaries = [0]
    for i in range(1, len(sim_times)):
        if sim_times[i] < sim_times[i - 1] - 0.2 or (
            np.linalg.norm(odom_arr[i, :2] - odom_arr[i - 1, :2]) > 1.5
        ):
            ep_boundaries.append(i)
    ep_boundaries.append(len(sim_times))

    episodes = []
    for ep_idx in range(len(ep_boundaries) - 1):
        s, e = ep_boundaries[ep_idx], ep_boundaries[ep_idx + 1]
        if e - s < 5:
            continue
        t_ep = sim_times[s:e] - sim_times[s]
        pos_ep = odom_arr[s:e, :2]
        yaw_ep = odom_arr[s:e, 3]
        vx_ep = odom_arr[s:e, 4]
        vy_ep = odom_arr[s:e, 5]
        wz_ep = odom_arr[s:e, 6]
        cmd_ep = cmd_arr[s:e]
        raw_cmd_ep = raw_cmd_arr[s:e]
        c_ep = clear_arr[s:e]
        c_dir_ep = clear_dir_arr[s:e]
        hlp_ep = hlp_arr[s:e]
        lg_ep = lg_arr[s:e]
        statuses_ep = status_records[s:e]

        target_xy = np.array(target_pos[:2]) if target_pos is not None else np.array([0.0, 6.50])
        final_dist = float(np.linalg.norm(pos_ep[-1] - target_xy))
        min_c = float(np.nanmin(c_ep))

        outcome = "TIMEOUT"
        for st in reversed(statuses_ep):
            if "SUCESSO" in st:
                outcome = "SUCESSO"
                break
            if "COLISAO" in st:
                outcome = "COLISAO"
                break
        if outcome == "TIMEOUT":
            if final_dist <= 0.45:
                outcome = "SUCESSO"
            elif min_c <= 0.015:
                outcome = "COLISAO"

        episodes.append({
            "id": len(episodes),
            "t": t_ep,
            "pos": pos_ep,
            "yaw": yaw_ep,
            "vx": vx_ep,
            "vy": vy_ep,
            "wz": wz_ep,
            "cmd": cmd_ep,
            "raw_cmd": raw_cmd_ep,
            "clearance": c_ep,
            "clearance_dir": c_dir_ep,
            "hlp": hlp_ep,
            "local_goal": lg_ep,
            "outcome": outcome,
            "final_dist": final_dist,
            "min_clearance": min_c,
        })

    print("=" * 80)
    print(f"RELATORIO DE DIAGNOSTICO MULTI-EPISODIO - BARN MUNDO {world_idx} ({len(episodes)} EPISODIOS)")
    print("=" * 80)

    ref_arr = np.array(reference_path) if reference_path else np.zeros((0, 2))
    cylinders = load_world_cylinders(world_idx)

    for ep in episodes:
        t = ep["t"]
        pos = ep["pos"]
        vx = ep["vx"]
        vy = ep["vy"]
        wz = ep["wz"]
        c = ep["clearance"]
        c_dir = ep["clearance_dir"]
        hlp = ep["hlp"]
        dur = float(t[-1]) if len(t) > 0 else 0.0
        dist_traveled = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1))) if len(pos) > 1 else 0.0

        min_idx = int(np.nanargmin(c))
        min_pos = pos[min_idx]
        min_yaw = math.degrees(float(ep["yaw"][min_idx]))
        min_t = float(t[min_idx])
        min_c_dir = c_dir[min_idx]
        min_w = hlp[min_idx]

        # Encontra cilindro mais proximo no ponto critico
        if len(cylinders) > 0:
            d_cyls = np.linalg.norm(cylinders - min_pos, axis=1)
            ci = int(np.argmin(d_cyls))
            nearest_cyl = cylinders[ci]
            nearest_cyl_dist = float(d_cyls[ci]) - 0.075
        else:
            nearest_cyl = np.array([np.nan, np.nan])
            nearest_cyl_dist = np.nan

        if len(ref_arr) > 0:
            cross_err = [float(np.min(np.linalg.norm(ref_arr - p, axis=1))) for p in pos]
            mean_ce = float(np.mean(cross_err))
            max_ce = float(np.max(cross_err))
        else:
            mean_ce, max_ce = np.nan, np.nan

        print(
            f"[Episodio {ep['id']}] Status: {ep['outcome']:8s} | Duracao: {dur:5.2f}s | "
            f"Dist: {dist_traveled:5.2f}m | Start: ({pos[0,0]:5.2f}, {pos[0,1]:5.2f}, {math.degrees(ep['yaw'][0]):5.1f}deg) -> "
            f"End: ({pos[-1,0]:5.2f}, {pos[-1,1]:5.2f})"
        )
        print(
            f"  * Velocidades: vx_med={np.mean(vx):4.2f} m/s (max={np.max(vx):4.2f}), "
            f"|vy|_med={np.mean(np.abs(vy)):4.3f} m/s (max={np.max(np.abs(vy)):4.3f}), "
            f"|wz|_med={np.mean(np.abs(wz)):4.2f} rad/s (max={np.max(np.abs(wz)):4.2f})"
        )
        print(
            f"  * Folga Minima: {ep['min_clearance']:.3f}m em t={min_t:.2f}s, Pos=({min_pos[0]:.2f}, {min_pos[1]:.2f}), "
            f"Yaw={min_yaw:.1f}deg | [d_ahead={min_c_dir[1]:.3f}m, d_side={min_c_dir[2]:.3f}m] | "
            f"Cilindro mais prox: ({nearest_cyl[0]:.2f}, {nearest_cyl[1]:.2f}) (dist centro-borda={nearest_cyl_dist:.3f}m)"
        )
        print(
            f"  * Pesos HLP no ponto critico: [w_vel={min_w[0]:.2f}, w_seg={min_w[1]:.2f}, w_suav={min_w[2]:.2f}] | "
            f"Media Ep: [{np.mean(hlp[:,0]):.2f}, {np.mean(hlp[:,1]):.2f}, {np.mean(hlp[:,2]):.2f}] | "
            f"Erro A*: med={mean_ce:.2f}m (max={max_ce:.2f}m)"
        )
        print("-" * 80)

    if plot_out is None:
        plot_out = os.path.join(os.path.dirname(bag_path), "barn_world_200_diagnostics.png")

    generate_diagnostic_plots(episodes, cylinders, ref_arr, target_pos, costmap_msg, world_idx, plot_out)


def generate_diagnostic_plots(episodes, cylinders, ref_arr, target_pos, costmap_msg, world_idx, plot_out):
    fig = plt.figure(figsize=(20, 14), dpi=160)
    fig.patch.set_facecolor("#FAFAFA")
    gs = GridSpec(5, 2, width_ratios=[1.05, 1.45], hspace=0.38, wspace=0.22, left=0.05, right=0.97, top=0.93, bottom=0.05)

    fig.suptitle(
        f"Diagnostico Completo de Telemetria ROS 2 - Clearpath Jackal no BARN (Mundo {world_idx})",
        fontsize=15,
        fontweight="bold",
        y=0.975,
    )

    # Painel Esquerdo (Ocupa todas as 5 linhas): Costmap 2D + Obstaculos + Rota A* + Trajetorias + Pegada do Robo
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.set_facecolor("#F0F2F5")

    if costmap_msg is not None:
        w = costmap_msg.info.width
        h = costmap_msg.info.height
        res = costmap_msg.info.resolution
        ox = costmap_msg.info.origin.position.x
        oy = costmap_msg.info.origin.position.y
        grid_2d = np.array(costmap_msg.data, dtype=np.float32).reshape((h, w))
        extent = [ox, ox + w * res, oy, oy + h * res]
        ax_map.imshow(
            grid_2d,
            origin="lower",
            extent=extent,
            cmap="Greys",
            vmin=0,
            vmax=130,
            alpha=0.45,
            zorder=1,
        )

    # Paredes laterais de contencao
    ax_map.axvline(-2.10, color="#1F4E78", linewidth=2.5, linestyle="-", label="Paredes Laterais", zorder=2)
    ax_map.axvline(2.10, color="#1F4E78", linewidth=2.5, linestyle="-", zorder=2)

    # Cilindros BARN reais (r=0.075m) e margem de inflacao (r=0.075+0.25m)
    for idx_c, (cx, cy) in enumerate(cylinders):
        inf_circle = patches.Circle(
            (cx, cy),
            radius=0.075 + 0.25,
            edgecolor="#E67E22",
            facecolor="#F39C12",
            alpha=0.12,
            linewidth=0.6,
            zorder=2,
        )
        ax_map.add_patch(inf_circle)
        cyl_circle = patches.Circle(
            (cx, cy),
            radius=0.075,
            edgecolor="#641E16",
            facecolor="#C0392B",
            alpha=0.90,
            linewidth=1.0,
            label="Cilindros BARN (r=7.5cm)" if idx_c == 0 else None,
            zorder=3,
        )
        ax_map.add_patch(cyl_circle)

    # Rota de referencia A*
    if len(ref_arr) > 0:
        ax_map.plot(
            ref_arr[:, 0],
            ref_arr[:, 1],
            color="#008080",
            linestyle="--",
            linewidth=2.2,
            label="Rota Global A* (BARN)",
            zorder=4,
        )

    # Alvo global
    tx, ty = (target_pos[0], target_pos[1]) if target_pos is not None else (0.0, 6.50)
    goal_circle = patches.Circle((tx, ty), radius=0.35, edgecolor="#1E8449", facecolor="#2ECC71", alpha=0.35, linewidth=2.0, label="Zona do Alvo (0.35m)", zorder=4)
    ax_map.add_patch(goal_circle)
    ax_map.scatter([tx], [ty], color="#145A32", marker="*", s=180, zorder=6)

    palette = ["#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#FF7F0E", "#8C564B"]

    for ep in episodes:
        col = palette[ep["id"] % len(palette)]
        pos = ep["pos"]
        lg = ep["local_goal"]
        lbl = f"Ep {ep['id']} ({ep['outcome']}, {ep['t'][-1]:.1f}s, c_min={ep['min_clearance']:.2f}m)"
        ax_map.plot(pos[:, 0], pos[:, 1], color=col, linewidth=2.0, alpha=0.9, label=lbl, zorder=5)
        ax_map.scatter([pos[0, 0]], [pos[0, 1]], color=col, marker="o", s=45, zorder=6)

        # Carrot points (objetivo local) amostrados
        step_lg = max(1, len(lg) // 15)
        ax_map.scatter(
            lg[::step_lg, 0],
            lg[::step_lg, 1],
            color=col,
            marker="x",
            s=22,
            alpha=0.55,
            label="Carrot Point (Local Goal)" if ep["id"] == 0 else None,
            zorder=5,
        )

        # Desenha chassi retangular do Jackal (0.508m x 0.430m) no ponto de menor clearance (ou colisao)
        min_idx = int(np.nanargmin(ep["clearance"]))
        corners = get_jackal_footprint_corners(pos[min_idx, 0], pos[min_idx, 1], ep["yaw"][min_idx])
        poly = patches.Polygon(
            corners,
            closed=True,
            edgecolor=col,
            facecolor=col if ep["outcome"] == "COLISAO" else "none",
            alpha=0.45 if ep["outcome"] == "COLISAO" else 0.95,
            linewidth=1.8,
            linestyle="-",
            zorder=7,
        )
        ax_map.add_patch(poly)
        if ep["outcome"] == "COLISAO":
            ax_map.scatter([pos[min_idx, 0]], [pos[min_idx, 1]], color="black", marker="X", s=90, zorder=8)

    ax_map.set_xlim(-2.45, 2.45)
    ax_map.set_ylim(-4.20, 7.10)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_title("Costmap 2D, Cilindros, Rota A* e Trajetorias (Chassi nos Pontos Criticos)", fontsize=11, fontweight="bold")
    ax_map.set_xlabel("Posicao Lateral X (m)")
    ax_map.set_ylabel("Posicao Longitudinal Y (m)")
    ax_map.grid(True, linestyle=":", alpha=0.5)
    ax_map.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    # Paineis da Direita (Series Temporais)
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_vel = fig.add_subplot(gs[1, 1], sharex=ax_pos)
    ax_ang = fig.add_subplot(gs[2, 1], sharex=ax_pos)
    ax_hlp = fig.add_subplot(gs[3, 1], sharex=ax_pos)
    ax_clr = fig.add_subplot(gs[4, 1], sharex=ax_pos)

    for ep in episodes:
        col = palette[ep["id"] % len(palette)]
        t = ep["t"]
        pos = ep["pos"]
        yaw_deg = np.degrees(ep["yaw"])
        alpha_line = 0.95 if len(episodes) == 1 or ep["outcome"] == "COLISAO" else 0.75

        # 1. Posicao X, Y e Yaw
        ax_pos.plot(t, pos[:, 0], color=col, linestyle="-", linewidth=1.6, alpha=alpha_line, label=f"Ep {ep['id']} X (m)")
        ax_pos.plot(t, pos[:, 1] / 6.5, color=col, linestyle="--", linewidth=1.3, alpha=alpha_line * 0.8, label=f"Ep {ep['id']} Y/6.5" if ep["id"] == 0 else None)
        ax_pos.plot(t, (yaw_deg - 90.0) / 45.0, color=col, linestyle=":", linewidth=1.3, alpha=alpha_line * 0.8, label="Ep 0 (Yaw-90deg)/45" if ep["id"] == 0 else None)

        # 2. Velocidade Linear (Desejada, Comandada, Real vx e Drift Lateral vy)
        ax_vel.plot(t, ep["vx"], color=col, linestyle="-", linewidth=1.7, alpha=alpha_line, label=f"Ep {ep['id']} vx real")
        if ep["id"] == 0 or ep["outcome"] == "COLISAO":
            ax_vel.plot(t, ep["cmd"][:, 0], color=col, linestyle="--", linewidth=1.2, alpha=0.75, label=f"Ep {ep['id']} v_cmd (rampa)")
            ax_vel.plot(t, ep["vy"], color=col, linestyle=":", linewidth=1.2, alpha=0.80, label=f"Ep {ep['id']} vy (drift lateral)")

        # 3. Velocidade Angular (Comandada vs Real wz)
        ax_ang.plot(t, ep["wz"], color=col, linestyle="-", linewidth=1.6, alpha=alpha_line, label=f"Ep {ep['id']} wz real")
        if ep["id"] == 0 or ep["outcome"] == "COLISAO":
            ax_ang.plot(t, ep["cmd"][:, 1], color=col, linestyle="--", linewidth=1.1, alpha=0.70, label=f"Ep {ep['id']} w_cmd")

        # 4. Preferencias de Pareto HLP [w_vel, w_seg, w_suav]
        if ep["id"] == 0 or ep["outcome"] == "COLISAO":
            prefix = f"Ep {ep['id']} "
            ax_hlp.plot(t, ep["hlp"][:, 0], color="#2980B9", linestyle="-" if ep["id"] == 0 else "--", linewidth=1.6, label=prefix + "w_vel (Progresso)")
            ax_hlp.plot(t, ep["hlp"][:, 1], color="#C0392B", linestyle="-" if ep["id"] == 0 else "--", linewidth=1.8, label=prefix + "w_seg (Seguranca)")
            ax_hlp.plot(t, ep["hlp"][:, 2], color="#27AE60", linestyle="-" if ep["id"] == 0 else "--", linewidth=1.5, label=prefix + "w_suav (Suavidade)")

        # 5. Clearances Direcionais e Minima
        ax_clr.plot(t, ep["clearance"], color=col, linestyle="-", linewidth=1.8, alpha=alpha_line, label=f"Ep {ep['id']} d_min")
        if ep["id"] == 0 or ep["outcome"] == "COLISAO":
            ax_clr.plot(t, ep["clearance_dir"][:, 1], color=col, linestyle="--", linewidth=1.1, alpha=0.65, label=f"Ep {ep['id']} d_ahead")
            ax_clr.plot(t, ep["clearance_dir"][:, 2], color=col, linestyle=":", linewidth=1.1, alpha=0.65, label=f"Ep {ep['id']} d_side")

    ax_pos.set_title("1. Posicao Lateral X (m), Progresso Normalizado (Y/6.5) e Desvio de Yaw ((psi-90deg)/45)", fontsize=10.5, fontweight="bold")
    ax_pos.set_ylabel("X (m) / Norm.")
    ax_pos.grid(True, linestyle=":", alpha=0.5)
    ax_pos.legend(loc="upper right", ncol=3, fontsize=7.8)

    ax_vel.set_title("2. Velocidade Linear: Real (vx), Comandada c/ Rampa (v_cmd) e Drift Lateral (vy)", fontsize=10.5, fontweight="bold")
    ax_vel.set_ylabel("Vel. Linear (m/s)")
    ax_vel.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax_vel.grid(True, linestyle=":", alpha=0.5)
    ax_vel.legend(loc="lower right", ncol=3, fontsize=7.8)

    ax_ang.set_title("3. Velocidade Angular de Guinada: Real (wz) vs Comandada (w_cmd)", fontsize=10.5, fontweight="bold")
    ax_ang.set_ylabel("Vel. Angular (rad/s)")
    ax_ang.axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    ax_ang.grid(True, linestyle=":", alpha=0.5)
    ax_ang.legend(loc="upper right", ncol=3, fontsize=7.8)

    ax_hlp.set_title("4. Adaptacao dos Pesos de Preferencia de Pareto da HLP [w_vel, w_seg, w_suav]", fontsize=10.5, fontweight="bold")
    ax_hlp.set_ylabel("Peso w_i")
    ax_hlp.set_ylim(-0.05, 1.05)
    ax_hlp.axhline(0.40, color="#C0392B", linestyle=":", linewidth=1.0, alpha=0.6, label="Teto Piso Seg. (0.40)")
    ax_hlp.grid(True, linestyle=":", alpha=0.5)
    ax_hlp.legend(loc="upper right", ncol=2, fontsize=7.8)

    ax_clr.set_title("5. Folga Real ao Chassi (d_min), Folga Frontal (d_ahead) e Lateral (d_side)", fontsize=10.5, fontweight="bold")
    ax_clr.set_ylabel("Clearance (m)")
    ax_clr.set_xlabel("Tempo do Episodio (s)")
    ax_clr.axhline(0.35, color="#F39C12", linestyle="--", linewidth=1.2, label="Limiar Ativacao Seg. (0.35m)")
    ax_clr.axhline(0.00, color="#C0392B", linestyle="-", linewidth=1.5, label="Limite Colisao (0.00m)")
    ax_clr.set_ylim(-0.05, 1.25)
    ax_clr.grid(True, linestyle=":", alpha=0.5)
    ax_clr.legend(loc="upper right", ncol=3, fontsize=7.8)

    os.makedirs(os.path.dirname(os.path.abspath(plot_out)), exist_ok=True)
    plt.savefig(plot_out, dpi=160)
    plt.close(fig)
    print(f"\n[INFO] Grafico de diagnostico salvo em: {plot_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analise multi-episodio e plotagem de rosbag no BARN.")
    parser.add_argument("bag_path", type=str, help="Caminho do diretorio do rosbag.")
    parser.add_argument("--world", type=int, default=200, help="Indice do mundo BARN (padrao: 200).")
    parser.add_argument("--plot-out", type=str, default=None, help="Caminho de saida para a figura PNG.")
    args = parser.parse_args()
    analyze_bag(args.bag_path, world_idx=args.world, plot_out=args.plot_out)
