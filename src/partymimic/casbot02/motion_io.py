"""CASBOT02 shared training/deployment NPZs and older pose-only training clips."""

from pathlib import Path
from typing import BinaryIO

import numpy as np


# SuperMimic stores world-frame velocities and wxyz quaternions at the base_link origin.
_ROOT_FIELDS = {"pos_w": 3, "quat_w": 4, "lin_vel_w": 3, "ang_vel_w": 3}
_ROOT_KEYS = {f"root_{field}" for field in _ROOT_FIELDS}
_BODY_KEYS = {f"body_{field}" for field in _ROOT_FIELDS}


def _require(keys, required):
    missing = set(required) - keys
    if missing:
        raise ValueError(f"missing NPZ fields: {', '.join(sorted(missing))}")


def _has_roots(keys):
    if not keys.intersection(_ROOT_KEYS):
        return False
    _require(keys, _ROOT_KEYS)
    return True


def _joint_order(clip, joint_names, keys):
    if "robot" in keys and clip["robot"].item() != "casbot02":
        raise ValueError("expected a casbot02 clip")
    if "joint_names" in keys:
        labels = clip["joint_names"]
        if labels.shape != (len(joint_names),) or set(labels.tolist()) != set(joint_names):
            raise ValueError("joint_names differ from the CASBOT02 model")
        names = labels.tolist()
        if tuple(names) != tuple(joint_names):
            return [names.index(name) for name in joint_names]
    return slice(None)


def _check_array(value, field, shape, *, strict=False):
    if value.shape != shape:
        raise ValueError(f"{field}: expected shape {shape}, got {value.shape}")
    if strict and value.dtype != np.float32:
        raise ValueError(f"{field}: expected float32, got {value.dtype}")
    if value.dtype.kind not in "fiu" or not np.isfinite(value).all():
        raise ValueError(f"{field}: expected finite numbers")


def _check_quat(quat):
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1., rtol=0, atol=1e-3):
        raise ValueError("expected unit quaternions in wxyz order")


def _joint_pose(clip, joint_names, *, strict=False):
    q = clip["joint_pos"]
    if q.ndim != 2:
        raise ValueError(f"joint_pos: expected a matrix, got {q.shape}")
    _check_array(q, "joint_pos", (len(q), len(joint_names)), strict=strict)
    rate = np.asarray(clip["fps"])
    if strict and (rate.shape not in ((), (1,)) or rate.dtype.str not in ("<f4", "<f8", "<i4", "<i8", "<u4", "<u8")):
        raise ValueError("fps: deployment requires one 32- or 64-bit little-endian number")
    fps = float(rate.item())
    if not np.isfinite(fps) or fps <= 0 or len(q) < 2 or (len(q) - 1) / fps < 0.02:
        raise ValueError(f"need at least two 50 Hz reference frames, got {len(q)} frames at {fps} Hz")
    return q, fps


def _body_roots(clip, keys, frames, fields, *, strict=False, required_bodies=()):
    root, count = 0, None  # Unlabelled legacy PartyMimic clips store the root first.
    if "body_names" in keys:
        labels = clip["body_names"]
        bodies = labels.tolist()
        if labels.ndim != 1 or bodies.count("base_link") != 1:
            raise ValueError("body_names must identify the CASBOT02 base_link")
        if strict and (len(set(bodies)) != len(bodies) or set(required_bodies) - set(bodies)):
            raise ValueError("body_names must include all required bodies without duplicate labels")
        root, count = bodies.index("base_link"), len(bodies)
    roots = {}
    for suffix in fields:
        field = f"body_{suffix}"
        array = clip[field]
        if count is None and array.ndim == 3 and array.shape[1] > 0:
            count = array.shape[1]
        shape = (frames, count, _ROOT_FIELDS[suffix])
        if array.shape != shape:
            raise ValueError(f"{field}: expected shape {shape}, got {array.shape}")
        value = array[:, root].copy()
        if strict:
            _check_array(array, field, shape, strict=True)
        else:
            _check_array(value, field, (frames, _ROOT_FIELDS[suffix]))
        if suffix == "quat_w":
            _check_quat(value)
        roots[f"root_{suffix}"] = value
    return roots


def validate_shared_reference(clip, joint_names, *, require_roots=True, required_bodies=()):
    """Check an open full-body 50 Hz archive for deployment, returning its four base_link aliases.

    With require_roots=False a legacy full-body source can be upgraded. Existing aliases
    must always be complete and match the labelled body exactly in both dtype and value.
    """
    keys = set(clip)
    _require(keys, _BODY_KEYS | {"joint_names", "body_names", "robot", "fps", "joint_pos", "joint_vel"})
    if require_roots:
        _require(keys, _ROOT_KEYS)
    has_roots = _has_roots(keys)
    if not isinstance(_joint_order(clip, joint_names, keys), slice):
        raise ValueError("deployment requires joint_names in CASBOT02 model order")
    if not clip["joint_names"].dtype.isnative:
        raise ValueError("deployment requires native-endian joint_names")
    q, fps = _joint_pose(clip, joint_names, strict=True)
    if fps != 50.:
        raise ValueError(f"deployment requires 50 Hz, found {fps} Hz; resample the source motion to 50 Hz with its converter")
    _check_array(clip["joint_vel"], "joint_vel", q.shape, strict=True)
    roots = _body_roots(clip, keys, len(q), _ROOT_FIELDS, strict=True, required_bodies=required_bodies)
    if has_roots:
        for key, expected in roots.items():
            value = clip[key]
            if value.dtype != expected.dtype or not np.array_equal(value, expected):
                raise ValueError(f"{key} differs from the base_link reference")
    return roots


def _read(path, joint_names, *, velocities):
    with np.load(path, allow_pickle=False) as clip:
        keys = set(clip)
        fields = _ROOT_FIELDS if velocities else ("pos_w", "quat_w")
        explicit = _has_roots(keys)
        if explicit:
            _require(keys, {"joint_names", "joint_vel"})
            if keys.intersection(_BODY_KEYS):  # a shared archive, also usable by full-body readers
                _require(keys, _BODY_KEYS | {"body_names", "robot"})
        _require(keys, {"joint_pos", "fps"})
        order = _joint_order(clip, joint_names, keys)
        q, fps = _joint_pose(clip, joint_names)
        if explicit:
            roots = {}
            for suffix in fields:
                key = f"root_{suffix}"
                value = clip[key]
                _check_array(value, key, (len(q), _ROOT_FIELDS[suffix]))
                roots[key] = value
            _check_quat(roots["root_quat_w"])
        else:
            _require(keys, {f"body_{suffix}" for suffix in fields})
            roots = _body_roots(clip, keys, len(q), fields)
        p, quat = roots["root_pos_w"], roots["root_quat_w"]
        if not velocities:
            return p, quat, q[:, order], fps
        _require(keys, {"joint_vel", "joint_names"})
        qd = clip["joint_vel"]
        _check_array(qd, "joint_vel", q.shape)
        return p, quat, roots["root_lin_vel_w"], roots["root_ang_vel_w"], q[:, order], qd[:, order], fps


def load_motion(path: str | Path | BinaryIO, joint_names: tuple[str, ...]):
    """Return root xyz, root wxyz, model-ordered joints and source Hz for PartyMimic."""
    try:
        return _read(path, joint_names, velocities=False)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_reference(path: str | Path | BinaryIO, joint_names: tuple[str, ...]):
    """Return p, quat, world linear/angular velocities, joints, joint velocities and Hz."""
    try:
        return _read(path, joint_names, velocities=True)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
