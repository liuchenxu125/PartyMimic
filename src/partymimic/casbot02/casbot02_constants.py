"""CASBOT02 bare-wrist model and implicit PD drives from SuperMimic-Reproduced."""

import json
from functools import partial
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.casbot02.motion_io import load_motion
from partymimic.dr import DomainRandCfg
from partymimic.robot import RobotSpec

REPO = Path(__file__).resolve().parents[3]
ASSETS = REPO / "assets" / "casbot02"
MJCF_PATH = str(ASSETS / "xml" / "casbot02_primitives.xml")
MOTION_DIR = str(REPO / "data" / "casbot02_motions")
FLAT_FOOT_HEIGHT = 0.0648  # ankle-roll origin to the support plane of the flat collision mesh (m)

with (ASSETS / "motor_parameters.json").open() as f:
    _parameters = json.load(f)
MOTORS = _parameters["motors"]
DEFAULT_JOINT_POS = _parameters["default_joint_pos"]

# The serial joint order in the MJCF and the SuperMimic training motions.
LEFT_LEG = tuple(f"leg_l{i}_joint" for i in range(1, 7))
RIGHT_LEG = tuple(f"leg_r{i}_joint" for i in range(1, 7))
WAIST = ("waist_yaw_joint",)
LEFT_ARM = tuple(f"upper_left_{i}_joint" for i in range(1, 8))
RIGHT_ARM = tuple(f"upper_right_{i}_joint" for i in range(1, 8))
JOINT_NAMES = LEFT_LEG + RIGHT_LEG + WAIST + LEFT_ARM + RIGHT_ARM

TRACKED_BODIES = (
    "base_link",
    "left_leg_pelvic_roll_link", "left_leg_knee_pitch_link", "left_leg_ankle_roll_link",
    "right_leg_pelvic_roll_link", "right_leg_knee_pitch_link", "right_leg_ankle_roll_link",
    "waist_yaw_link",
    "left_shoulder_roll_link", "left_elbow_pitch_link", "left_wrist_roll_link",
    "right_shoulder_roll_link", "right_elbow_pitch_link", "right_wrist_roll_link",
)

# Sagittal reflection of each hinge axis in the MJCF's neutral pose.
_LEG_SIGN = (1., -1., -1., 1., 1., -1.)
_ARM_SIGN = (1., -1., -1., 1., -1., 1., -1.)


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    # The scene owns the simulator settings and mjlab builds the PD actuators.
    defaults = mujoco.MjSpec()
    for name in ("timestep", "iterations", "tolerance", "jacobian"):
        setattr(spec.option, name, getattr(defaults.option, name))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for i, geom in enumerate(spec.geoms):
        if not geom.name:
            geom.name = f"casbot_{i}_{'collision' if geom.contype else 'visual'}"
    return spec


def _actuator(name: str) -> BuiltinPositionActuatorCfg:
    p = MOTORS[name]
    return BuiltinPositionActuatorCfg(
        target_names_expr=(name,), stiffness=p["stiffness"], damping=p["damping"],
        effort_limit=p["effort_limit"], armature=p["armature"], frictionloss=p["friction"],
        viscous_damping=0.0,
    )


def get_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.9), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(_actuator(name) for name in JOINT_NAMES), soft_joint_pos_limit_factor=0.9,
        ),
    )


SPEC = RobotSpec(
    name="casbot02",
    mjcf_path=MJCF_PATH,
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: 0.25 * p["effort_limit"] / p["stiffness"] for n, p in MOTORS.items()},
    robot_cfg=get_robot_cfg,
    com_body="base_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    dr=DomainRandCfg(friction_geoms=r"(left|right)_foot_collision"),
    flat_foot_height=FLAT_FOOT_HEIGHT,
    contact_height=FLAT_FOOT_HEIGHT + 0.010,  # G1mj's flat-sole clearance at the upstream reward midpoint
    motion_dir=MOTION_DIR,
    motion_glob="*.npz",
    load_motion=partial(load_motion, joint_names=JOINT_NAMES),
    mirror_joint_names=RIGHT_LEG + LEFT_LEG + WAIST + RIGHT_ARM + LEFT_ARM,
    mirror_sign=_LEG_SIGN * 2 + (-1.,) + _ARM_SIGN * 2,
)
