"""The playback ABI of the CASBOT02 proprio_primitive_ori2 controller."""

import hashlib
import json

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from partymimic.casbot02.casbot02_constants import SPEC
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP
from partymimic.motion import MotionLib


def reference(start, length):
    t = np.arange(start, start + length, dtype=np.float32)
    euler = np.column_stack((0.09 * t, -0.15 + 0.04 * t, 0.21 * t))
    q = t[:, None] / 7 + np.arange(27, dtype=np.float32)[None, :] / 27
    p = np.column_stack((t, t * t / 3, t * 0.02))
    # Deliberately unrelated to pose finite differences.
    return dict(fps=np.float32(50), robot="casbot02", joint_names=SPEC.joint_names,
                root_pos_w=p, root_quat_w=Rotation.from_euler("xyz", euler).as_quat()[:, [3, 0, 1, 2]].astype("f4"),
                root_lin_vel_w=p - 3, root_ang_vel_w=4 + p * .01, joint_pos=q, joint_vel=8 - q)


def goal(ref, start, length, default):
    indices = np.minimum(np.arange(start + 1, start + 1 + length), len(ref["joint_pos"]) - 1)
    pos = ref["root_pos_w"][indices]
    R = Rotation.from_quat(ref["root_quat_w"][indices][:, [1, 2, 3, 0]]).as_matrix()
    heading = np.arctan2(R[0, 1, 0], R[0, 0, 0])
    Ht = Rotation.from_euler("z", -heading).as_matrix()
    Rt = R.transpose(0, 2, 1)
    return np.column_stack((ref["joint_pos"][indices] - default, ref["joint_vel"][indices],
                            (pos - pos[0]) @ Ht.T, (Ht @ R)[:, :, :2].reshape(length, 6),
                            (Rt @ ref["root_lin_vel_w"][indices, :, None]).squeeze(-1),
                            (Rt @ ref["root_ang_vel_w"][indices, :, None]).squeeze(-1)))


def test_supermimic_goal_and_proprio(tmp_path):
    clips = [reference(1, 6), reference(9, 3)]
    for name, clip in zip(("a", "b"), clips):
        np.savez(tmp_path / f"{name}.npz", **clip)
    kin = Kinematics(SPEC, "cpu")
    motion = MotionLib.from_dir(str(tmp_path), SPEC, kin, "cpu", supermimic=True)
    frames = torch.tensor([0, 4, 5, 6])
    expected = [goal(clips[i], f, 10, np.asarray(SPEC.default_joint_pos_list()))
                for i, f in ((0, 0), (0, 4), (0, 5), (1, 0))]
    np.testing.assert_allclose(motion.goal(frames, 10).reshape(-1, 10, 69), expected, atol=4e-6)
    q0 = motion.default_q
    mdp = MDP(kin, motion, q0, 31)
    states = motion.ref_state(frames)
    previous = torch.randn_like(states[4])
    xi = torch.zeros(len(frames), 31)
    xi[:, 1:28] = 0.023
    # Include a terminal sample, and reconstruct a replay history in the same call.
    obs = mdp.obs(tuple(x[None] for x in states), previous[None], xi[None], frames[None])[0]
    p, R, v, w, q, dq = states
    expected_R = motion.root_R[[1, 5, 5, 7]]
    np.testing.assert_allclose(obs[:, :27], q + 0.023 - q0, atol=1e-6)
    np.testing.assert_array_equal(obs[:, 27:54], dq)
    np.testing.assert_allclose(obs[:, 54:57], (R.transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1))
    np.testing.assert_array_equal(obs[:, 57:60], -R[:, 2])
    np.testing.assert_array_equal(obs[:, 60:87], previous)
    np.testing.assert_allclose(obs[:, 87:], (R.transpose(1, 2) @ expected_R)[:, :, :2].reshape(-1, 6))


def test_packed_supermimic_uses_saved_velocities(tmp_path, monkeypatch):
    clip = reference(2, 7)
    source = tmp_path / "clip.npz"
    np.savez(source, **clip)
    directory = tmp_path / "cache"
    sidecar = directory / "supermimic_reference"
    sidecar.mkdir(parents=True)
    snapshot = b"name,frames,keep\nclip,7,1\n"
    (directory / "manifest.csv").write_bytes(snapshot)
    shared = dict(frame_count=7, joint_names=list(SPEC.joint_names), manifest_sha256=hashlib.sha256(snapshot).hexdigest())
    index = dict(shared, format="casbot02-50hz-v1", robot="casbot02", clip_count=1)
    (directory / "motion_index.json").write_text(json.dumps(index))
    velocities = np.column_stack([clip[k] for k in ("root_lin_vel_w", "root_ang_vel_w", "joint_vel")])
    poses = np.column_stack([clip[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")])
    np.save(directory / "frames.npy", poses)
    np.save(sidecar / "velocities.npy", velocities)
    vindex = dict(shared, format="casbot02-supermimic-vel-v1")
    (sidecar / "index.json").write_text(json.dumps(vindex))
    kin = Kinematics(SPEC, "cpu")
    monkeypatch.setenv("PM_LAZY_FK", "1")
    monkeypatch.setattr("partymimic.motion.LAZY_FK_FRAMES", 2)
    raw = MotionLib.from_dir(str(source), SPEC, kin, "cpu", supermimic=True)
    packed = MotionLib.from_dir(str(directory), SPEC, kin, "cpu", supermimic=True)
    query = torch.tensor([0, 4, 6])
    torch.testing.assert_close(packed.goal(query, 10), raw.goal(query, 10), rtol=0, atol=0)
    np.testing.assert_array_equal(packed.joint_velocity(query), velocities[query, 6:])
    (sidecar / "index.json").write_text(json.dumps(dict(vindex, manifest_sha256="bad")))
    with pytest.raises(ValueError, match="do not match"):
        MotionLib.from_dir(str(directory), SPEC, kin, "cpu", supermimic=True)
    ordinary = MotionLib.from_dir(str(directory), SPEC, kin, "cpu")
    assert not torch.allclose(ordinary.joint_velocity(query), packed.joint_velocity(query))
