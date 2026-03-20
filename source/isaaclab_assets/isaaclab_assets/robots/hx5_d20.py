from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

HX5_D20_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="/workspace/isaaclab/hx5_d20/hx5_d20_left_y.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.5),
        rot=(0.0, 0.0, -0.7071, 0.7071),
        # rot=(0.7071, 0.0, 0.7071, 0.0),
        joint_pos={
            "finger_l_joint1": 0.0,
            "finger_l_joint2": 0.8,
            "finger_l_joint3": -0.3,
            "finger_l_joint4": -0.3,

            "finger_l_joint5": 0.0,
            "finger_l_joint6": 0.6,
            "finger_l_joint7": 0.4,
            "finger_l_joint8": 0.3,

            "finger_l_joint9": 0.0,
            "finger_l_joint10": 0.6,
            "finger_l_joint11": 0.4,
            "finger_l_joint12": 0.3,

            "finger_l_joint13": 0.0,
            "finger_l_joint14": 0.6,
            "finger_l_joint15": 0.4,
            "finger_l_joint16": 0.3,

            "finger_l_joint17": 0.0,
            "finger_l_joint18": 0.6,
            "finger_l_joint19": 0.4,
            "finger_l_joint20": 0.3,
        },
    ),
    actuators={
        "fingers": ImplicitActuatorCfg(
            joint_names_expr=["finger_l_joint.*"],
            effort_limit=3.0,
            velocity_limit=10.0,
            stiffness=20.0,
            damping=1.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)