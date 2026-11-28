"""CPU checks for the CASBOT02 policy joint order, implicit drives and sagittal mirror."""

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity

from partymimic.casbot02.casbot02_constants import MOTORS, SPEC
from partymimic.dr import XiLayout
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.mirror import Mirror
from partymimic.motion import CONTROL_DT, MotionLib, ankle_indices
from partymimic.robot import DEFAULT_CONTACT_HEIGHT, get_robot


def test_policy_order_and_motor_parameters():
    robot = Entity(SPEC.robot_cfg())
    model = robot.spec.compile()
    assert (model.nq, model.nv, model.nu) == (34, 33, 27)
    assert tuple(robot.joint_names) == SPEC.joint_names
    for i, name in enumerate(SPEC.joint_names):
        j = model.joint(name).id
        p = MOTORS[name]
        assert model.actuator_trnid[i, 0] == j
        assert model.key_qpos[0, model.jnt_qposadr[j]] == SPEC.default_joint_pos[name]
        assert model.actuator_gainprm[i, 0] == p["stiffness"]
        assert model.actuator_biasprm[i, 2] == -p["damping"]
        np.testing.assert_array_equal(model.actuator_forcerange[i], [-p["effort_limit"], p["effort_limit"]])
        assert model.dof_armature[model.jnt_dofadr[j]] == p["armature"]
        assert SPEC.action_scale[name] == 0.25 * p["effort_limit"] / p["stiffness"]


def test_tracked_poses_and_mirror_match_mujoco():
    model = mujoco.MjModel.from_xml_path(SPEC.mjcf_path)
    data = mujoco.MjData(model)
    kin = Kinematics(SPEC, "cpu")
    mirror = Mirror(SPEC, XiLayout(SPEC, "cpu").slices, "cpu")
    # Use a different angle at every joint so an unswapped leg is detectable.
    data.qpos[7:] = np.random.default_rng(74).uniform(model.jnt_range[1:, 0], model.jnt_range[1:, 1])
    mujoco.mj_forward(model, data)
    q = torch.from_numpy(data.qpos[7:].astype(np.float32))[None]
    R = torch.eye(3)[None]
    tracked = list(range(len(SPEC.tracked_bodies)))
    positions, rotations = kin.pose(R, q, tracked)
    mirrored_p, mirrored_R = kin.pose(R, mirror.joints(q), tracked)
    for i, name in enumerate(SPEC.tracked_bodies):
        b = model.body(name).id
        np.testing.assert_allclose(positions[0, i], data.xpos[b] - data.xpos[1], atol=1e-6)
        np.testing.assert_allclose(rotations[0, i], data.xmat[b].reshape(3, 3), atol=1e-6)
        partner = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        other = SPEC.tracked_bodies.index(partner)
        torch.testing.assert_close(mirrored_p[0, i], mirror.M @ positions[0, other])
        torch.testing.assert_close(mirrored_R[0, i], mirror.M @ rotations[0, other] @ mirror.M)


def test_calibrated_contact_reward_midpoint():
    assert get_robot("g1mj").contact_height == DEFAULT_CONTACT_HEIGHT == 0.045
    assert SPEC.contact_height == SPEC.flat_foot_height == 0.0648
    kin = Kinematics(SPEC, "cpu")
    p = np.zeros((2, 3))
    q = np.zeros((2, SPEC.num_joints))
    quat = np.tile([1., 0., 0., 0.], (2, 1))
    motion = MotionLib(["standing"], kin, "cpu", lambda _: (p, quat, q, 50))
    motion.set_interface("joint", SPEC.tracked_bodies, "none")
    motion.ref_contact = torch.ones(2, 2)
    mdp = MDP(kin, motion, torch.zeros(SPEC.num_joints), 0)
    mdp.feet = ankle_indices(SPEC.tracked_bodies)
    f = torch.tensor([0])
    root = motion.root_p[f].clone()
    # Both ankles are level. Set their world height to the flat-foot reward midpoint.
    root[:, 2] += SPEC.contact_height - motion.bodies(f)[0][:, mdp.feet[0], 2]
    state = (root, motion.root_R[f], motion.root_v[f], motion.root_w[f], motion.q[f], motion.joint_velocity(f))
    action = torch.zeros_like(state[4])
    extra = mdp.reward(state, f, action, action, w_contact=1) - mdp.reward(state, f, action, action)
    # A stationary support foot contributes a contact match of 1 - (0.5 - 1)^2 and a slip term of 1.
    torch.testing.assert_close(extra, torch.tensor([1.75 * CONTROL_DT]))
