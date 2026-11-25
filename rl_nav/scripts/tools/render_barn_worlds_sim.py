#!/usr/bin/env python3
"""Captura uma imagem do Isaac Lab de cada mundo BARN pedido e monta uma figura para o relatorio."""

import argparse
import os


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, nargs="+", default=[0, 99, 199, 299])
    parser.add_argument("--output", default="media/barn_mundos_isaac.png")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(visualizer="kit")
    args_cli = parser.parse_args()
    args_cli.enable_cameras = True

    simulation_app = AppLauncher(args_cli).app

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    import rl_nav.tasks.nav.config.jackal  # noqa: F401
    from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg, JackalBarnEnvCfg

    env_cfg = JackalBarnEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    env = ManagerBasedRLEnv(cfg=env_cfg)
    viz = env.sim.visualizers[0] if getattr(env.sim, "visualizers", None) else None
    if viz is None:
        raise RuntimeError("Nenhum visualizador Kit ativo; rode com --enable_cameras e o visualizador kit.")

    frames = []
    for world in args_cli.worlds:
        env.fixed_barn_world_ids = torch.tensor([world], device=env.device, dtype=torch.long)
        env.reset()
        # Vista obliqua de tras da partida. A camera fica abaixo de 4,5 m para nao enquadrar os cilindros
        # inativos, guardados a PARKED_Z = 5 m.
        origin = env.scene.env_origins[0].tolist()
        env.sim.set_camera_view(
            (origin[0], origin[1] - 8.5, origin[2] + 3.6), (origin[0], origin[1] - 0.5, origin[2])
        )
        # O renderer RTX precisa de alguns quadros para refletir os cilindros recem-posicionados.
        for _ in range(6):
            env.sim.render()
            frame = viz.render_rgb_array()
        frames.append(frame)

    fig, axes = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 3.0))
    for ax, world, frame in zip(axes, args_cli.worlds, frames):
        ax.imshow(frame)
        ax.set_title(f"Mundo {world}")
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args_cli.output)), exist_ok=True)
    fig.savefig(args_cli.output, dpi=200, bbox_inches="tight")
    print(f"[INFO] Figura salva em {args_cli.output}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
