"""Exercise TrackingSim's command bus and MuJoCo's compiled CASBOT02 PD drives on CPU."""

import mujoco
import numpy as np
import torch

from partymimic.casbot02.casbot02_constants import MOTORS, SPEC
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib


def test_episode_bus_bias_and_bounded_pd():
    n = 15
    kin = Kinematics(SPEC, "cpu")
    q = np.tile(SPEC.default_joint_pos_list(), (n, 1))
    q[:, 1] = kin.q_hi[1].item()  # reset to a pose touching a hard joint stop
    arrays = (np.tile([0., 0., 1.], (n, 1)), np.tile([1., 0., 0., 0.], (n, 1)), q, 50.)
    motion = MotionLib(["standing"], kin, "cpu", lambda _: arrays)
    motion.supermimic = True
    motion.set_interface("joint", SPEC.tracked_bodies)
    mdp = MDP(kin, motion, torch.tensor(SPEC.default_joint_pos_list()), XiLayout(SPEC, "cpu").dim)
    env = TrackingSim(make_sim(SPEC), 3, SPEC, motion, mdp, "cpu", reset_noise=False)
    env.set_act_lag(0, 2)
    zeros = torch.zeros(3, dtype=torch.long)
    ids = torch.arange(3)
    env.reset(ids, zeros)
    torch.testing.assert_close(env.state()[4][:, 1], env.reset_q_hi[1].expand(3))
    assert env.reset_q_hi[1] < kin.q_hi[1]

    lags = torch.tensor([0, 1, 2])
    env.episode_lag.copy_(lags)
    offsets = env.xi[:, 1:28].clone()
    assert 0 < offsets.abs().max() <= 0.01
    # Record the controls actually written by the mjlab actuators. Keep the feedback fixed
    # so that we can measure the transfer function independently of integration and contacts.
    commands = []
    env.sim.step = lambda: commands.append(env.sim.data.ctrl.clone())
    prev = torch.zeros_like(offsets)
    inputs = torch.linspace(-2., 2., 27).repeat(3, 1)
    inputs[:, :2] = torch.tensor([42., -42.])  # exercise both torque limits and out-of-range targets
    for action in (inputs, -inputs):
        env.step_core(action)
        target = env.default_q + action * env.alpha - offsets
        for k, ctrl in enumerate(commands[-4:]):
            torch.testing.assert_close(ctrl, torch.where(k < lags[:, None], prev, target))
        torch.testing.assert_close(env.a_prev, action)
        torch.testing.assert_close(env.episode_lag, lags)
        prev = target

    model = env.sim.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = env.sim.data.qpos[0].numpy()
    jids = model.actuator_trnid[:, 0]
    qd = np.linspace(-1.5, 1.5, 27)
    data.qvel[model.jnt_dofadr[jids]] = qd
    data.ctrl[:] = commands[-1][0].numpy()
    mujoco.mj_forward(model, data)
    p = [MOTORS[name] for name in SPEC.joint_names]
    kp, kd, limit = (np.array([x[key] for x in p]) for key in ("stiffness", "damping", "effort_limit"))
    expected = np.clip(kp * (data.ctrl - data.qpos[model.jnt_qposadr[jids]]) - kd * qd, -limit, limit)
    np.testing.assert_allclose(data.actuator_force, expected, atol=1e-9)
    np.testing.assert_allclose(expected[:2], [-limit[0], limit[1]])
    assert np.any((np.abs(expected) > 1e-3) & (np.abs(expected) < limit))

    # Both trainer reset paths must hold the startup bias, clear the ended bus and leave
    # any still-playing world (including its fixed lag) intact.
    env.reset(ids[:1], zeros[:1])
    env.reset_masked(torch.tensor([False, True, False]), frames=zeros)
    torch.testing.assert_close(env.xi[:, 1:28], offsets)
    torch.testing.assert_close(env.prev_target[:2], torch.zeros_like(prev[:2]))
    torch.testing.assert_close(env.prev_target[2], prev[2])
    assert env.episode_lag[2] == 2
