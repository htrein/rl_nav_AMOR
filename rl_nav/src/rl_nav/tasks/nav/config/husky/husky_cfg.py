import os
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Caminho relativo: sobe 6 níveis até rl_nav/ext/husky/...
_REPO_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "../../../../../../.."))
HUSKY_USD_PATH = os.path.join(_REPO_ROOT, "rl_nav", "ext", "husky", "husky_asset", "husky", "husky.usda")

# Fallback se rodar de dentro de rl_nav diretamente
if not os.path.exists(HUSKY_USD_PATH):
    _RL_NAV_DIR = os.path.abspath(os.path.join(_CURRENT_DIR, "../../../../../.."))
    HUSKY_USD_PATH = os.path.join(_RL_NAV_DIR, "ext", "husky", "husky_asset", "husky", "husky.usda")

HUSKY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=HUSKY_USD_PATH,
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.17),
        joint_pos={
            "front_left_wheel_joint": 0.0,
            "front_right_wheel_joint": 0.0,
            "rear_left_wheel_joint": 0.0,
            "rear_right_wheel_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "drive": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            effort_limit=40.0,
            velocity_limit=10.0,
            stiffness=0.0,
            damping=10.0,
        )
    },
)
