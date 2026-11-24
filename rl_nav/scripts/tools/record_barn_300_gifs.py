#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gravador em lote de GIFs Tri-Pane para os 300 mundos BARN (politica RL puro 30%).

Executa a simulacao 3D no Isaac Lab em um unico processo GPU (sem reiniciar o simulador)
e despacha a composicao dos GIFs Tri-Pane (Mapa 2D A* + Simulacao 3D + Curvas HLP) em
paralelo para multiplos workers CPU com blitting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ProcessPoolExecutor
import csv
import math
import multiprocessing
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_NAV_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

DEFAULT_HLP_CKPT = os.path.join(RL_NAV_ROOT, "logs/rsl_rl/jackal_barn_hlp/2026-11-24_14-16-07/model_1250.pt")
DEFAULT_LLP_CKPT = os.path.join(RL_NAV_ROOT, "logs/rsl_rl/jackal_barn_moppo/2026-11-24_13-26-44/model_5998.pt")
DEFAULT_OUTPUT_DIR = os.path.join(REPO_ROOT, "gifs_barn_rl_puro_suave")


def quat_wxyz_to_yaw(q) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def drain_futures(pending: list[Future], max_pending: int, stats: dict[str, int]) -> list[Future]:
    """Aguarda futures concluidos e limita o backlog em disco."""
    still_pending: list[Future] = []
    for fut in pending:
        if fut.done():
            w_id, outcome, size_mb = fut.result()
            stats["rendered"] += 1
            if stats["rendered"] % 10 == 0 or stats["rendered"] <= 3:
                print(
                    f"[GIF] mundo_{w_id:03d}.gif salvo ({outcome}, {size_mb:.2f} MB) | Total renderizados: {stats['rendered']}",
                    flush=True,
                )
        else:
            still_pending.append(fut)

    while len(still_pending) > max_pending:
        fut = still_pending.pop(0)
        w_id, outcome, size_mb = fut.result()
        stats["rendered"] += 1
        if stats["rendered"] % 10 == 0 or stats["rendered"] <= 3:
            print(
                f"[GIF] mundo_{w_id:03d}.gif salvo ({outcome}, {size_mb:.2f} MB) | Total renderizados: {stats['rendered']}",
                flush=True,
            )

    return still_pending


def main() -> None:
    import cv2
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Gera 300 GIFs Tri-Pane no BARN usando a politica RL puro (30% sucesso).")
    parser.add_argument("--hlp-checkpoint", type=str, default=DEFAULT_HLP_CKPT, help="Checkpoint .pt da HLP (padrao: baseline 30%).")
    parser.add_argument("--llp-checkpoint", type=str, default=DEFAULT_LLP_CKPT, help="Checkpoint .pt da LLP (padrao: baseline 30%).")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Pasta de saida para os 300 GIFs.")
    parser.add_argument("--world-start", type=int, default=0, help="Indice inicial do mundo BARN (inclusivo, 0..299).")
    parser.add_argument("--world-end", type=int, default=300, help="Indice final do mundo BARN (exclusivo, 1..300).")
    parser.add_argument("--capture-stride", type=int, default=3, help="Captura 1 frame 3D a cada N micro-passos (3 = 8.3 Hz).")
    parser.add_argument("--fps", type=int, default=10, help="FPS dos GIFs gerados.")
    parser.add_argument("--max-frames", type=int, default=70, help="Numero maximo de frames por GIF.")
    parser.add_argument("--width", type=int, default=1400, help="Largura em pixels dos GIFs.")
    parser.add_argument("--height", type=int, default=610, help="Altura em pixels dos GIFs.")
    parser.add_argument("--workers", type=int, default=8, help="Numero de workers CPU em paralelo para composicao dos GIFs.")
    parser.add_argument("--overwrite", action="store_true", default=False, help="Sobrescreve GIFs ja existentes na pasta de saida.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer="kit")

    args_cli = parser.parse_args()
    args_cli.enable_cameras = True

    hlp_ckpt = os.path.abspath(args_cli.hlp_checkpoint)
    llp_ckpt = os.path.abspath(args_cli.llp_checkpoint)
    if not os.path.isfile(hlp_ckpt):
        raise FileNotFoundError(f"Checkpoint HLP nao encontrado: {hlp_ckpt}")
    if not os.path.isfile(llp_ckpt):
        raise FileNotFoundError(f"Checkpoint LLP nao encontrado: {llp_ckpt}")

    output_dir = os.path.abspath(args_cli.output_dir)
    raw_dir = os.path.join(RL_NAV_ROOT, "logs", "barn_300_raw_tmp")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    # Importa worker puro-CPU e inicializa pool 'spawn' ANTES do AppLauncher/CUDA.
    # Como AppLauncher esta dentro de main(), os workers spawn NUNCA inicializam Isaac Sim.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from render_barn_gif_worker import render_world_gif_from_npz

    mp_ctx = multiprocessing.get_context("spawn")
    executor = ProcessPoolExecutor(max_workers=max(1, args_cli.workers), mp_context=mp_ctx)

    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app

    from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

    import rl_nav.tasks.nav.config.jackal  # noqa: F401
    from rl_nav.tasks.nav.barn_hlp_env import JackalBarnHLPEnv
    from rl_nav.tasks.nav.barn_loader import load_barn_dataset_tensors
    from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg
    from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg
    from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint

    world_start = max(0, min(299, args_cli.world_start))
    world_end = max(world_start + 1, min(300, args_cli.world_end))
    worlds = list(range(world_start, world_end))

    print("[INFO] Politica RL Puro (30%):", flush=True)
    print(f"       HLP: {hlp_ckpt}", flush=True)
    print(f"       LLP: {llp_ckpt}", flush=True)
    print(f"[INFO] Pasta de saida: {output_dir}", flush=True)
    print(f"[INFO] Mundos: {world_start}..{world_end - 1} ({len(worlds)} mundos) | Workers CPU: {args_cli.workers}", flush=True)

    barn_dataset = load_barn_dataset_tensors(device="cpu")

    env_cfg = JackalBarnHLPEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.llp_checkpoint_path = llp_ckpt
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    # Configuracao RL Puro (sem DWA e sem manobra de recuperacao/re)
    env_cfg.diff_drive_cfg.enable_dwa_filter = False
    env_cfg.diff_drive_cfg.enable_recovery = False

    env_cfg.viewer.eye = (-2.5, -3.5, 4.5)
    env_cfg.viewer.lookat = (3.5, 0.0, 0.5)
    env_cfg.viewer.origin_type = "env"

    env = JackalBarnHLPEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    agent_cfg = JackalBarnHLPPPORunnerCfg()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(vec_env, agent_cfg)
    runner.load(hlp_ckpt)
    policy = runner.get_inference_policy(device=args_cli.device)

    robot = env.scene["robot"]
    lidar = env.scene.sensors["lidar"]
    viz = env.sim.visualizers[0] if getattr(env.sim, "visualizers", None) else None
    if viz is None:
        raise RuntimeError("Nenhum visualizador Kit ativo para captura de frames 3D.")

    ep_state: dict[str, object] = {}

    def micro_step_callback(llp_action, succ=None, coll=None, time_out=None):
        if not ep_state.get("recording", False):
            return
        step_i = int(ep_state["micro_count"])
        sim_time = float(env._elapsed_time_s[0].item())
        pos = (robot.data.root_pos_w.torch[0, :2] - env.scene.env_origins[0, :2]).cpu().numpy()
        quat = robot.data.root_quat_w.torch[0].cpu().numpy()
        yaw = quat_wxyz_to_yaw(quat)
        lin_vx = float(robot.data.root_lin_vel_b.torch[0, 0].item())
        ang_wz = float(robot.data.root_ang_vel_b.torch[0, 2].item())
        clearance = float(compute_lidar_clearance_to_footprint(lidar, robot)[0].item())
        hlp_pref = env.preference_action.processed_actions[0].cpu().numpy().copy()

        is_succ = bool(succ is not None and succ[0].item())
        is_coll = bool(coll is not None and coll[0].item())
        is_tout = bool(time_out is not None and time_out[0].item())
        is_terminal = is_succ or is_coll or is_tout

        if is_succ:
            st_label = "SUCESSO"
        elif is_coll:
            st_label = "COLISAO"
        elif is_tout:
            st_label = "TIMEOUT"
        else:
            st_label = "NAVIGATING"

        ep_state["times"].append(sim_time)
        ep_state["weights"].append(hlp_pref)
        ep_state["clearances"].append(clearance)
        ep_state["poses"].append(pos.copy())
        ep_state["yaws"].append(yaw)
        ep_state["vels"].append([lin_vx, ang_wz])
        ep_state["status"].append(st_label)

        if step_i % args_cli.capture_stride == 0 or is_terminal:
            raw_frame = viz.render_rgb_array()
            if raw_frame is not None and raw_frame.max() > 0:
                cropped = raw_frame[50:720, 260:1020]
                resized = cv2.resize(cropped, (520, 458), interpolation=cv2.INTER_AREA)
                ep_state["frames_3d"].append(resized)
                ep_state["frame_step_indices"].append(step_i)

        ep_state["micro_count"] = step_i + 1
        if is_terminal:
            ep_state["recording"] = False

    env.micro_step_callback = micro_step_callback

    # Aquecimento inicial do pipeline RTX
    env.fixed_barn_world_ids = torch.tensor([worlds[0]], device=args_cli.device, dtype=torch.long)
    env.reset()
    for _ in range(4):
        env.sim.render()
        viz.render_rgb_array()

    csv_path = os.path.join(output_dir, "resumo_300_mundos.csv")
    csv_rows: dict[int, dict[str, object]] = {}
    if os.path.isfile(csv_path):
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                csv_rows[int(row["world_id"])] = row

    pending_futures: list[Future] = []
    stats = {"rendered": 0, "skipped": 0, "success": 0, "collision": 0, "timeout": 0}
    t_global_start = time.time()

    try:
        for idx_in_list, w in enumerate(worlds):
            if not simulation_app.is_running():
                break

            gif_path = os.path.join(output_dir, f"mundo_{w:03d}.gif")
            if os.path.isfile(gif_path) and not args_cli.overwrite:
                stats["skipped"] += 1
                continue

            t_w_start = time.time()

            env._active_world_ids = None
            env.fixed_barn_world_ids = torch.tensor([w], device=args_cli.device, dtype=torch.long)
            ep_state["recording"] = False
            env.reset()
            obs = vec_env.get_observations()

            # Propaga os novos cilindros ao renderer RTX antes do passo 0
            env.sim.render()
            viz.render_rgb_array()

            ep_state.clear()
            ep_state.update({
                "recording": True,
                "micro_count": 0,
                "times": [],
                "weights": [],
                "clearances": [],
                "poses": [],
                "yaws": [],
                "vels": [],
                "status": [],
                "frames_3d": [],
                "frame_step_indices": [],
            })

            outcome = "TIMEOUT"
            while simulation_app.is_running():
                with torch.inference_mode():
                    actions = policy(obs)
                obs, rews, dones, infos = vec_env.step(actions)
                if dones[0]:
                    succ = bool(env.last_macro_success[0].item())
                    coll = bool(env.last_macro_collision[0].item())
                    outcome = "SUCESSO" if succ else ("COLISAO" if coll else "TIMEOUT")
                    break

            ep_state["recording"] = False

            if outcome == "SUCESSO":
                stats["success"] += 1
            elif outcome == "COLISAO":
                stats["collision"] += 1
            else:
                stats["timeout"] += 1

            dur_s = float(ep_state["times"][-1]) if ep_state["times"] else 0.0
            min_clr = float(np.min(ep_state["clearances"])) if ep_state["clearances"] else 0.0

            csv_rows[w] = {
                "world_id": w,
                "split": "test" if w >= 250 else "train",
                "outcome": outcome,
                "duration_s": f"{dur_s:.2f}",
                "min_clearance_m": f"{min_clr:.3f}",
                "frames_captured": len(ep_state["frames_3d"]),
                "gif_file": f"mundo_{w:03d}.gif",
            }

            n_cyl = int(barn_dataset.cylinder_counts[w].item())
            cylinders = barn_dataset.cylinder_positions_local[w, :n_cyl, :2].numpy()
            ref_full = barn_dataset.reference_paths_local[w].numpy()
            valid_mask = np.where(np.linalg.norm(np.diff(ref_full, axis=0), axis=1) > 1e-4)[0]
            ref_path = ref_full[: valid_mask[-1] + 2] if len(valid_mask) > 0 else ref_full

            frames_arr = np.asarray(ep_state["frames_3d"], dtype=np.uint8)
            frame_steps_arr = np.asarray(ep_state["frame_step_indices"], dtype=np.int32)
            if len(frames_arr) == 0:
                fallback = viz.render_rgb_array()[50:720, 260:1020]
                frames_arr = np.asarray([cv2.resize(fallback, (520, 458), interpolation=cv2.INTER_AREA)], dtype=np.uint8)
                frame_steps_arr = np.asarray([0], dtype=np.int32)

            npz_path = os.path.join(raw_dir, f"world_{w:03d}.npz")
            np.savez(
                npz_path,
                world_id=np.int32(w),
                frames_3d=frames_arr,
                frame_step_indices=frame_steps_arr,
                times=np.asarray(ep_state["times"], dtype=np.float32),
                weights=np.asarray(ep_state["weights"], dtype=np.float32),
                clearances=np.asarray(ep_state["clearances"], dtype=np.float32),
                poses=np.asarray(ep_state["poses"], dtype=np.float32),
                yaws=np.asarray(ep_state["yaws"], dtype=np.float32),
                vels=np.asarray(ep_state["vels"], dtype=np.float32),
                status=np.asarray(ep_state["status"]),
                cylinders=cylinders.astype(np.float32),
                ref_path=ref_path.astype(np.float32),
                outcome=np.asarray(outcome),
            )

            fut = executor.submit(
                render_world_gif_from_npz,
                npz_path,
                gif_path,
                args_cli.fps,
                args_cli.max_frames,
                args_cli.width,
                args_cli.height,
                True,
            )
            pending_futures.append(fut)
            pending_futures = drain_futures(pending_futures, max_pending=args_cli.workers * 2, stats=stats)

            dt_sim = time.time() - t_w_start
            elapsed_total = time.time() - t_global_start
            done_now = idx_in_list + 1
            if done_now % 5 == 0 or done_now <= 5 or done_now == len(worlds):
                print(
                    f"[SIM {done_now:3d}/{len(worlds)}] Mundo {w:03d}: {outcome:7s} "
                    f"(t_sim={dur_s:4.1f}s, frames={len(frames_arr):2d}, dt_real={dt_sim:4.1f}s) | "
                    f"Decor.: {elapsed_total / 60.0:4.1f} min | Fila CPU: {len(pending_futures)}",
                    flush=True,
                )

            if done_now % 10 == 0 or done_now == len(worlds):
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["world_id", "split", "outcome", "duration_s", "min_clearance_m", "frames_captured", "gif_file"],
                    )
                    writer.writeheader()
                    for wk in sorted(csv_rows.keys()):
                        writer.writerow(csv_rows[wk])

        print(f"[INFO] Simulacao dos {len(worlds)} mundos concluida! Aguardando {len(pending_futures)} GIF(s) restantes na CPU...", flush=True)
        pending_futures = drain_futures(pending_futures, max_pending=0, stats=stats)

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["world_id", "split", "outcome", "duration_s", "min_clearance_m", "frames_captured", "gif_file"],
            )
            writer.writeheader()
            for wk in sorted(csv_rows.keys()):
                writer.writerow(csv_rows[wk])

        total_min = (time.time() - t_global_start) / 60.0
        n_eval = stats["success"] + stats["collision"] + stats["timeout"]
        print(f"\n[CONCLUIDO] Tempo total: {total_min:.2f} min", flush=True)
        print(f"  Renderizados agora: {stats['rendered']} | Pulados (ja existentes): {stats['skipped']}", flush=True)
        if n_eval > 0:
            print(
                f"  Desempenho simulado ({n_eval} mundos): "
                f"SUCESSO={stats['success']} ({100.0 * stats['success'] / n_eval:.1f}%), "
                f"COLISAO={stats['collision']} ({100.0 * stats['collision'] / n_eval:.1f}%), "
                f"TIMEOUT={stats['timeout']} ({100.0 * stats['timeout'] / n_eval:.1f}%)",
                flush=True,
            )
        print(f"  Pasta de saida: {output_dir}", flush=True)
        print(f"  Resumo CSV: {csv_path}", flush=True)

    except KeyboardInterrupt:
        print("\n[AVISO] Interrompido pelo usuario. Aguardando workers finalizarem tarefas em andamento...", flush=True)
        drain_futures(pending_futures, max_pending=0, stats=stats)
    finally:
        executor.shutdown(wait=True)
        simulation_app.close()


if __name__ == "__main__":
    main()
