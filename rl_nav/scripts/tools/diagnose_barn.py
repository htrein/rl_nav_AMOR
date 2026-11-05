import argparse
import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--world", type=int, default=250)
parser.add_argument("--hlp_checkpoint", type=str, default="logs/rsl_rl/jackal_barn_hlp/2026-11-04_19-48-07/model_1199.pt")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab_rl.entrypoints.backends.train_rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner

import rl_nav.tasks.nav.config.jackal
from rl_nav.tasks.nav.barn_hlp_env import JackalBarnHLPEnv
from rl_nav.tasks.nav.config.jackal.agents.hlp_ppo_cfg import JackalBarnHLPPPORunnerCfg
from rl_nav.tasks.nav.config.jackal.barn_env_cfg import BarnPhysicsCfg
from rl_nav.tasks.nav.config.jackal.barn_hlp_env_cfg import JackalBarnHLPEnvCfg
from rl_nav.tasks.nav.mdp.clearance import compute_lidar_clearance_to_footprint


def main():
    env_cfg = JackalBarnHLPEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.sim.physics = BarnPhysicsCfg().newton_mjwarp
    env_cfg.events.reset_robot.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    env = JackalBarnHLPEnv(cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env)

    agent_cfg = JackalBarnHLPPPORunnerCfg()
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    runner = create_rsl_rl_runner(vec_env, agent_cfg)
    runner.load(args_cli.hlp_checkpoint)
    policy = runner.get_inference_policy(device=args_cli.device)

    env.fixed_barn_world_ids = torch.tensor([args_cli.world], device=args_cli.device, dtype=torch.long)
    env.reset()
    obs = vec_env.get_observations()

    robot = env.scene["robot"]
    lidar = env.scene.sensors["lidar"]

    print(f"=== Diagnostico Mundo {args_cli.world} ===")
    import isaaclab.utils.math as math_utils
    for macro_step in range(60):
        with torch.inference_mode():
            actions = policy(obs)

        pref = env.preference_action.processed_actions[0].cpu().numpy()
        pos = robot.data.root_pos_w.torch[0, :2].cpu().numpy()
        r_quat = robot.data.root_quat_w.torch[0:1]
        yaw = math_utils.euler_xyz_from_quat(r_quat)[2][0].item()
        clearance = compute_lidar_clearance_to_footprint(lidar, robot)[0].item()

        obs, rews, dones, infos = vec_env.step(actions)
        vel = robot.data.root_lin_vel_w.torch[0, :2].norm().item()
        raw_cmd = env.diff_drive.raw_actions[0].cpu().numpy()

        if macro_step >= 35 and macro_step <= 55:
            print(
                f"Macro {macro_step:2d} | Pos: ({pos[0]:.2f}, {pos[1]:.2f}) Yaw: {yaw:.2f} rad | "
                f"Vel: {vel:.2f} m/s | Cmd(v,w): ({raw_cmd[0]:.2f}, {raw_cmd[1]:.2f}) | "
                f"Clear: {clearance:.3f} m | w: [{pref[0]:.2f}, {pref[1]:.2f}, {pref[2]:.2f}]"
            )

        if dones[0]:
            print(f"Finalizado no macro-passo {macro_step}. Sucesso: {env.last_macro_success[0].item()}, Colisao: {env.last_macro_collision[0].item()}")
            break

    simulation_app.close()


if __name__ == "__main__":
    main()
