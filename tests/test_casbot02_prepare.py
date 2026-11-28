"""Selection preserves the shared NPZ and the frozen manifest's source priority."""

import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from partymimic.casbot02.casbot02_constants import SPEC


def full_clip():
    # A nonzero base_link index makes a first-body shortcut observable.
    bodies = [*SPEC.tracked_bodies[1:], "base_link"]
    coords = np.arange(2 * len(bodies) * 3, dtype=np.float32).reshape(2, len(bodies), 3) / 100
    quats = np.zeros((2, len(bodies), 4), dtype=np.float32)
    quats[..., 0] = 1
    joints = np.ones((2, SPEC.num_joints), np.float32)
    return dict(robot="casbot02", fps=np.array([50], dtype=np.float32), body_names=bodies,
                joint_names=SPEC.joint_names, joint_pos=joints, joint_vel=joints * 2,
                body_pos_w=coords, body_quat_w=quats, body_lin_vel_w=coords + 1, body_ang_vel_w=-coords,
                source="original.data", input_fps=1000, source_marker=np.arange(5, dtype=np.int16))


def prepare(src, out, *args):
    script = Path(__file__).resolve().parents[1] / "tools/data/prepare_casbot02.py"
    return subprocess.run([sys.executable, str(script), "--src", str(src), "--out", str(out), *args],
                          capture_output=True, text=True)


def test_supermimic_velocity_cache_selects_exact_npz_and_rejects_pose_changes(tmp_path):
    arrays = full_clip()
    recorded = tmp_path / "X1.npz"
    np.savez(recorded, **arrays)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("name,frames,keep\nX1,2,1\n")
    cache = tmp_path / "packed"
    result = prepare(tmp_path, cache, "--manifest", str(manifest), "--packed", "--workers", "1")
    assert result.returncode == 0, result.stderr

    other = tmp_path / "overrides"
    other.mkdir()
    override = other / recorded.name
    script = Path(__file__).resolve().parents[1] / "tools/data/prepare_casbot02_velocities.py"
    command = [sys.executable, str(script), "--cache", str(cache), "--source", str(tmp_path),
               "--clip", str(override), "--workers", "1"]
    destination = cache / "supermimic_reference"
    np.savez(override, **dict(arrays, joint_pos=arrays["joint_pos"] + 1))
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0 and "differs from the frozen training cache" in failed.stderr
    assert not destination.exists()
    np.savez(override, **dict(arrays, joint_vel=arrays["joint_vel"] * 3))
    subprocess.run(command, check=True)
    expected = np.column_stack((arrays["body_lin_vel_w"][:, -1], arrays["body_ang_vel_w"][:, -1], arrays["joint_vel"] * 3))
    np.testing.assert_array_equal(np.load(destination / "velocities.npy"), expected)


def test_selected_full_npz_is_lossless_and_current_format_is_byte_identical(tmp_path):
    arrays = full_clip()
    fields = ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w")
    roots = {f"root_{field}": arrays[f"body_{field}"][:, -1] for field in fields}
    old = tmp_path / "legacy.npz"
    new = tmp_path / "current.npz"
    np.savez_compressed(old, **arrays)
    np.savez_compressed(new, **arrays, **roots)
    out = tmp_path / "selected"
    result = prepare(tmp_path, out, "--clips", "legacy", "current")
    assert result.returncode == 0, result.stderr
    assert (out / new.name).read_bytes() == new.read_bytes()
    with ZipFile(old) as before, ZipFile(out / old.name) as after:
        assert set(after.namelist()) == set(before.namelist()) | {f"{key}.npy" for key in roots}
        for member in before.namelist():
            assert before.read(member) == after.read(member)
    with np.load(out / old.name, allow_pickle=False) as upgraded:
        for key, expected in roots.items():
            np.testing.assert_array_equal(upgraded[key], expected)


@pytest.mark.parametrize("bad", ["missing_velocity", "disagreeing_root", "pose_only"])
def test_incomplete_or_conflicting_references_never_publish(tmp_path, bad):
    arrays = full_clip()
    np.savez(tmp_path / "good.npz", **arrays)
    if bad == "missing_velocity":
        del arrays["joint_vel"]
    elif bad == "pose_only":
        arrays["body_names"] = ["base_link"]
        for field in ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w"):
            arrays[f"body_{field}"] = arrays[f"body_{field}"][:, -1:]
    else:
        for field in ("pos_w", "quat_w", "lin_vel_w", "ang_vel_w"):
            arrays[f"root_{field}"] = arrays[f"body_{field}"][:, -1].copy()
        arrays["root_lin_vel_w"][0, 2] += 1
    np.savez(tmp_path / "bad.npz", **arrays)
    out = tmp_path / "selected"
    result = prepare(tmp_path, out, "--clips", "good", "bad")
    assert result.returncode != 0
    assert "bad.npz: cannot prepare a shared full-body reference" in result.stderr
    assert not out.exists()


def test_packed_fallback_only_fills_absent_manifest_clips(tmp_path):
    primary, fallback = tmp_path / "shared", tmp_path / "original"
    primary.mkdir()
    fallback.mkdir()
    arrays = full_clip()
    np.savez(primary / "both.npz", **arrays)
    arrays["joint_pos"] *= 4
    for name in ("both", "only_original", "filtered"):
        np.savez(fallback / f"{name}.npz", **arrays)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("name,frames,keep\nonly_original,2,1\nfiltered,2,0\nboth,2,1\n")
    out = tmp_path / "packed"
    result = prepare(primary, out, "--manifest", str(manifest), "--packed", "--fallback-src", str(fallback),
                     "--workers", "1")
    assert result.returncode == 0, result.stderr
    info = json.loads((out / "motion_index.json").read_text())
    assert info["source"] == str(primary) and info["fallback_source"] == str(fallback)
    assert info["fallback_clips"] == ["only_original"]
    frames = np.load(out / "frames.npy")
    np.testing.assert_array_equal(frames[:, 7], [4, 4, 1, 1])
    assert (out / "manifest.csv").read_bytes() == manifest.read_bytes()

    selected = tmp_path / "selected"
    result = prepare(primary, selected, "--manifest", str(manifest), "--fallback-src", str(fallback))
    assert result.returncode == 0, result.stderr
    assert {p.stem for p in selected.iterdir()} == {"both", "only_original"}
    for name, expected in (("both", 1), ("only_original", 4)):
        with np.load(selected / f"{name}.npz") as clip:
            assert np.all(clip["joint_pos"] == expected)
            np.testing.assert_array_equal(clip["root_ang_vel_w"], arrays["body_ang_vel_w"][:, -1])
