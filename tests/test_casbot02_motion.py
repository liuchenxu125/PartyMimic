"""CPU regressions for CASBOT02 motion labels and native 50 Hz reference frames."""

import numpy as np
import pytest

from partymimic.casbot02.casbot02_constants import SPEC
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib


def test_labelled_motion_preserves_model_order_and_all_frames(tmp_path):
    # 47 intervals at 50 Hz previously rounded down to 46 in the resampler.
    count = 48
    joints = np.arange(count * SPEC.num_joints, dtype=np.float32).reshape(count, -1) / 1000
    root = np.arange(count * 3, dtype=np.float32).reshape(count, 3) / 100
    quats = np.tile([[1., 0., 0., 0.], [0., 1., 0., 0.]], (count, 1, 1))
    np.savez(
        tmp_path / "sample.npz", fps=50, robot="casbot02",
        joint_names=SPEC.joint_names[::-1], joint_pos=joints[:, ::-1],
        body_names=["waist_yaw_link", "base_link"], body_pos_w=np.stack((root + 1, root), axis=1),
        body_quat_w=quats,
    )
    motion = MotionLib.from_dir(str(tmp_path), SPEC, Kinematics(SPEC, "cpu"), "cpu")
    assert motion.clip_end.tolist() == [count - 1]
    np.testing.assert_array_equal(motion.q, joints)
    np.testing.assert_array_equal(motion.root_p, root)
    np.testing.assert_array_equal(motion.root_R[-1], np.diag([1., -1., -1.]))

    # A file passed to the training CLI must select only that clip, even in a large directory.
    (tmp_path / "unrelated.npz").write_bytes(b"not a reference")
    selected = MotionLib.from_dir(str(tmp_path / "sample.npz"), SPEC, Kinematics(SPEC, "cpu"), "cpu")
    assert selected.names == ["sample"]
    np.testing.assert_array_equal(selected.goal(selected.clip_start, 10), motion.goal(motion.clip_start, 10))


def test_duplicate_joint_name_is_rejected(tmp_path):
    names = list(SPEC.joint_names)
    names[0] = names[1]
    path = tmp_path / "duplicate.npz"
    np.savez(path, fps=50, joint_names=names, joint_pos=np.zeros((2, len(names))),
             body_pos_w=np.zeros((2, 1, 3)), body_quat_w=np.tile([1., 0., 0., 0.], (2, 1, 1)))
    with pytest.raises(ValueError, match="joint_names"):
        SPEC.load_motion(str(path))


def shared_arrays():
    frames = 4
    pos = np.arange(frames * 3, dtype=np.float32).reshape(frames, 3) / 10
    quat = np.tile(np.array([0., 0., 0., 1.], dtype=np.float32), (frames, 1))
    joints = np.arange(frames * SPEC.num_joints, dtype=np.float32).reshape(frames, -1)
    arrays = dict(fps=np.float32(50), robot=np.array('casbot02'), joint_names=np.array(SPEC.joint_names),
                  body_names=np.array(['waist_yaw_link', 'base_link']), joint_pos=joints, joint_vel=joints / 3)
    for key, root in [('pos_w', pos), ('quat_w', quat), ('lin_vel_w', pos + 10), ('ang_vel_w', pos - 5)]:
        arrays[f'root_{key}'] = root
        other = -root if key == 'quat_w' else root + 1
        arrays[f'body_{key}'] = np.stack((other, root), axis=1)
    return arrays


@pytest.mark.parametrize('schema', ['shared', 'full_body', 'deployment'])
def test_source_reference_velocity_and_joint_order(tmp_path, schema):
    from partymimic.casbot02.motion_io import load_reference

    arrays = shared_arrays()
    path = tmp_path / 'clip.npz'
    fields = arrays.copy()
    if schema == 'full_body':
        fields = {k: v for k, v in fields.items() if not k.startswith('root_')}
    elif schema == 'deployment':
        fields = {k: v for k, v in fields.items() if not k.startswith('body_') and k != 'robot'}
    fields['joint_names'] = fields['joint_names'][::-1]
    for key in ('joint_pos', 'joint_vel'):
        fields[key] = fields[key][:, ::-1]
    np.savez(path, **fields)
    p, quat, v, w, q, qd, fps = load_reference(path, SPEC.joint_names)
    assert fps == 50
    for actual, key in zip((p, quat, v, w, q, qd),
                           ('root_pos_w', 'root_quat_w', 'root_lin_vel_w', 'root_ang_vel_w', 'joint_pos', 'joint_vel')):
        np.testing.assert_array_equal(actual, arrays[key])
    tp, tquat, tq, tfps = SPEC.load_motion(path)
    assert tfps == fps
    for a, b in zip((tp, tquat, tq), (p, quat, q)):
        np.testing.assert_array_equal(a, b)


def test_shared_training_reads_only_pose_channels(tmp_path, monkeypatch):
    path = tmp_path / 'clip.npz'
    np.savez(path, **shared_arrays())
    with np.load(path) as clip:
        archive = type(clip)
    accessed = set()
    original = archive.__getitem__

    def getitem(instance, key):
        accessed.add(key)
        return original(instance, key)

    monkeypatch.setattr(archive, '__getitem__', getitem)
    SPEC.load_motion(path)
    assert accessed == {'fps', 'joint_names', 'robot', 'root_pos_w', 'root_quat_w', 'joint_pos'}


def test_partial_aliases_never_fall_back_to_body_poses(tmp_path):
    from partymimic.casbot02.motion_io import load_reference, validate_shared_reference

    arrays = shared_arrays()
    del arrays['root_ang_vel_w']
    path = tmp_path / 'clip.npz'
    np.savez(path, **arrays)
    for read in (SPEC.load_motion, lambda p: load_reference(p, SPEC.joint_names)):
        with pytest.raises(ValueError, match='root_ang_vel_w'):
            read(path)
    with pytest.raises(ValueError, match='root_ang_vel_w'):
        validate_shared_reference(arrays, SPEC.joint_names, require_roots=False)


def test_shared_validation_checks_body_aliases_and_deployment_contract():
    from partymimic.casbot02.motion_io import validate_shared_reference

    arrays = shared_arrays()
    roots = validate_shared_reference(arrays, SPEC.joint_names)
    legacy = {k: v for k, v in arrays.items() if not k.startswith('root_')}
    upgraded = validate_shared_reference(legacy, SPEC.joint_names, require_roots=False)
    for k in roots:
        np.testing.assert_array_equal(roots[k], arrays[k])
        np.testing.assert_array_equal(upgraded[k], arrays[k])
    # Even the angular velocity, unused during pose-only training, must match on export.
    with pytest.raises(ValueError, match='root_ang_vel_w'):
        validate_shared_reference(dict(arrays, root_ang_vel_w=arrays['root_ang_vel_w'] + 1), SPEC.joint_names)
    with pytest.raises(ValueError, match='model order'):
        validate_shared_reference(dict(arrays, joint_names=arrays['joint_names'][::-1]), SPEC.joint_names)
    with pytest.raises(ValueError, match='50 Hz'):
        validate_shared_reference(dict(arrays, fps=np.float32(30)), SPEC.joint_names)
    with pytest.raises(ValueError, match='fps'):
        validate_shared_reference(dict(arrays, fps=np.array([[50]], dtype=np.float32)), SPEC.joint_names)
    with pytest.raises(ValueError, match='body_names'):
        validate_shared_reference(arrays, SPEC.joint_names, required_bodies=SPEC.tracked_bodies)
