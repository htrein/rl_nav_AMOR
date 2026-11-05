import os
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "../../../../../../.."))
LOCAL_JACKAL_USD_PATH = os.path.join(_REPO_ROOT, "rl_nav", "ext", "jackal", "jackal.usd")

if not os.path.exists(LOCAL_JACKAL_USD_PATH):
    _RL_NAV_DIR = os.path.abspath(os.path.join(_CURRENT_DIR, "../../../../../.."))
    LOCAL_JACKAL_USD_PATH = os.path.join(_RL_NAV_DIR, "ext", "jackal", "jackal.usd")

JACKAL_USD_PATH = (
    LOCAL_JACKAL_USD_PATH
    if os.path.exists(LOCAL_JACKAL_USD_PATH)
    else f"{ISAAC_NUCLEUS_DIR}/Robots/Clearpath/Jackal/jackal.usd"
)

JACKAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=JACKAL_USD_PATH,
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.08),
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
            velocity_limit=25.0,
            stiffness=0.0,
            damping=15.0,
        )
    },
)
