"""CPU coverage for the CASBOT02 training cache and its manifest contract."""

import hashlib
import json
import shutil
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch

from partymimic import motion
from partymimic.casbot02.casbot02_constants import SPEC
from partymimic.kinematics import Kinematics
from partymimic.motion import MotionLib, ankle_indices
from partymimic.spot import clip_features


def pack(src, manifest, out):
    script = Path(__file__).resolve().parents[1] / "tools/data/prepare_casbot02.py"
    return subprocess.run([sys.executable, str(script), "--src", str(src), "--manifest", str(manifest),
                           "--out", str(out), "--packed", "--workers", "1"], capture_output=True, text=True)


def write_clip(path, count, offset, fps=50):
    t = np.arange(count, dtype=np.float32) / fps
    root = np.column_stack((offset + t / 10, 0.1 * t**2, 0.9 + 0.1 * np.sin(offset + 4 * t)))
    yaw = offset + t**2
    quat = np.column_stack((np.cos(yaw / 2), t * 0, t * 0, np.sin(yaw / 2)))
    q = 0.1 * np.sin(offset + t[:, None]**2 + np.arange(SPEC.num_joints) / 20)
    # SuperMimic can provide a non-root body first and a different joint order.
    np.savez(path, fps=fps, robot="casbot02", joint_names=SPEC.joint_names[::-1],
             joint_pos=q[:, ::-1], body_names=["waist_yaw_link", "base_link"],
             body_pos_w=np.stack((root + 1, root), axis=1),
             body_quat_w=np.stack((np.tile([1, 0, 0, 0], (count, 1)), quat), axis=1))


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    src = root / "clips"
    src.mkdir()
    write_clip(src / "walk.npz", 55, 10)
    write_clip(src / "balance.npz", 2, 0)
    write_clip(src / "stretch.npz", 51, -3)
    manifest = root / "selection.csv"
    # Rejected clips may lack an NPZ. Row order, BOM and line endings are part of the snapshot.
    manifest.write_bytes(b"\xef\xbb\xbfname,frames,keep,reason\r\nwalk,55,1,\r\nskip,12,0,filtered\r\n"
                         b"balance,2,1,\r\nstretch,51,1,\r\n")
    packed = root / "packed"
    result = pack(src, manifest, packed)
    assert result.returncode == 0, result.stderr
    return src, manifest, packed


@pytest.mark.parametrize("lazy", ["0", "1"])
def test_packed_matches_named_npz_at_clip_and_batch_boundaries(cache, monkeypatch, lazy):
    src, _, path = cache
    monkeypatch.setenv("PM_LAZY_FK", lazy)
    monkeypatch.setattr(motion, "LAZY_FK_FRAMES", 100)
    # One oversized clip forms the first batch. Two discontinuous clips share the next batch.
    monkeypatch.setattr(motion, "_PACKED_BATCH_FRAMES", 54)
    kin = Kinematics(SPEC, "cpu")
    reference = MotionLib.from_dir(str(src), SPEC, kin, "cpu")
    packed = MotionLib.from_dir(str(path), SPEC, kin, "cpu")
    assert (packed._qd is None) == (lazy == "1")
    assert reference.names == ["balance", "stretch", "walk"]
    assert packed.names == ["walk", "balance", "stretch"]
    assert packed.clip_len.tolist() == [55, 2, 51]
    assert packed.bin_start.tolist() == [0, 50, 55, 57, 107]
    assert packed.future_frames(packed.clip_end, 3).tolist() == [[54] * 3, [56] * 3, [107] * 3]
    feet = ankle_indices(SPEC.tracked_bodies)
    for lib in (packed, reference):
        lib.set_ref_contact(feet)
    reorder = [reference.names.index(name) for name in packed.names]
    torch.testing.assert_close(clip_features(packed), clip_features(reference)[reorder], atol=2e-5, rtol=2e-5)
    packed_features, reference_features = packed.bin_features(), reference.bin_features()
    for ci, name in enumerate(packed.names):
        ri = reference.names.index(name)
        pf = torch.arange(packed.clip_start[ci], packed.clip_end[ci] + 1)
        rf = torch.arange(reference.clip_start[ri], reference.clip_end[ri] + 1)
        torch.testing.assert_close(packed.ref_state(pf), reference.ref_state(rf), atol=3e-6, rtol=1e-6)
        torch.testing.assert_close(packed.qd[pf], reference.qd[rf], atol=0, rtol=0)
        torch.testing.assert_close(packed.bodies(pf), reference.bodies(rf), atol=3e-6, rtol=1e-6)
        torch.testing.assert_close(packed.goal(pf, 3), reference.goal(rf, 3), atol=3e-6, rtol=1e-6)
        torch.testing.assert_close(packed.ref_contact[pf], reference.ref_contact[rf], atol=0, rtol=0)
        torch.testing.assert_close(packed_features[packed.bin_clip == ci], reference_features[reference.bin_clip == ri])

    if lazy == "1":
        expected = torch.cat([reference.qd[reference.clip_id == reference.names.index(name)] for name in packed.names])
        # Shaped, repeated, negative and boundary indices occur in goal horizons and ref-state lookups.
        f = torch.tensor([[55, -1, 0], [55, 56, 57]])
        torch.testing.assert_close(packed.qd[53:59], expected[53:59], atol=0, rtol=0)
        assert packed.qd[55:51].shape == expected[55:51].shape
        torch.testing.assert_close(packed.qd[-1], expected[-1], atol=0, rtol=0)
        compiled = torch.compile(packed.joint_velocity, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(f), expected[f], atol=0, rtol=0)


def test_packed_cache_binds_exact_manifest_and_joint_order(cache, tmp_path):
    _, manifest, path = cache
    clone = tmp_path / "copy"
    shutil.copytree(path, clone)
    snapshot = clone / "manifest.csv"
    index = clone / "motion_index.json"
    info = json.loads(index.read_text())
    data = manifest.read_bytes()
    assert snapshot.read_bytes() == data
    assert info["manifest_sha256"] == hashlib.sha256(data).hexdigest()
    assert (info["format"], info["robot"], info["joint_names"]) == ("casbot02-50hz-v1", SPEC.name, list(SPEC.joint_names))
    assert (info["rows"], info["clip_count"], info["frame_count"]) == (4, 3, 108)

    kin = Kinematics(SPEC, "cpu")
    # Replace a name without changing the counts or the tensor shape.
    snapshot.write_bytes(data.replace(b"walk", b"jogs"))
    with pytest.raises(ValueError, match="manifest"):
        MotionLib.from_dir(str(clone), SPEC, kin, "cpu")
    snapshot.write_bytes(data)
    index.write_text(json.dumps(dict(info, joint_names=info["joint_names"][::-1])))
    with pytest.raises(ValueError, match="joint order"):
        MotionLib.from_dir(str(clone), SPEC, kin, "cpu")
    index.write_text(json.dumps(dict(info, frame_count=107)))
    with pytest.raises(ValueError, match="dimensions"):
        MotionLib.from_dir(str(clone), SPEC, kin, "cpu")
    index.write_text(json.dumps(info))
    frames = clone / "frames.npy"
    np.save(frames, np.load(frames).astype(np.float16))
    with pytest.raises(ValueError, match="dimensions"):
        MotionLib.from_dir(str(clone), SPEC, kin, "cpu")


def test_mixed_source_rates_reject_entire_packed_cache(tmp_path):
    write_clip(tmp_path / "walk.npz", 7, 1)
    write_clip(tmp_path / "balance.npz", 9, 0, fps=30)
    manifest = tmp_path / "selection.csv"
    manifest.write_text("name,frames,keep\nwalk,7,1\nbalance,9,1\n")
    out = tmp_path / "packed"
    result = pack(tmp_path, manifest, out)
    assert result.returncode != 0
    assert "balance: expected 9 frames at 50 Hz, found 9 at 30" in result.stderr
    assert not out.exists()


def test_extend_packed_appends_one_independent_clip(cache, tmp_path):
    src, manifest, base = cache
    clip = tmp_path / "extra.npz"
    write_clip(clip, 13, 2)
    out = tmp_path / "extended"
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools/data/prepare_casbot02.py"),
           "--extend-packed", str(base)]
    bundle = subprocess.run([*cmd, "--out", str(out), "--append-clip", str(clip)], capture_output=True, text=True)
    assert bundle.returncode == 0, bundle.stderr
    assert (out / "manifest.csv").read_bytes() == manifest.read_bytes() + b"extra,13,1,sdk_supplement\r\n"
    original = np.load(base / "frames.npy")
    extended = np.load(out / "frames.npy")
    np.testing.assert_array_equal(extended[:len(original)], original)
    p, quat, q, _ = SPEC.load_motion(str(clip))
    np.testing.assert_array_equal(extended[len(original):], np.column_stack((p, quat, q)).astype(np.float32))
    info = json.loads((out / "motion_index.json").read_text())
    assert info["base_frame_payload_sha256"] == hashlib.sha256(original).hexdigest()
    assert info["supplement"]["sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert (out / info["supplement"]["file"]).read_bytes() == clip.read_bytes()
    lib = MotionLib.from_dir(str(out), SPEC, Kinematics(SPEC, "cpu"), "cpu")
    assert lib.names == ["walk", "balance", "stretch", "extra"]
    assert lib.clip_start.tolist() == [0, 55, 57, 108]
    assert lib.clip_end.tolist() == [54, 56, 107, 120]

    # The base manifest also reserves rejected names. A renamed selected clip cannot gain weight twice.
    rejected = tmp_path / "skip.npz"
    renamed = tmp_path / "renamed.npz"
    shutil.copyfile(clip, rejected)
    shutil.copyfile(src / "walk.npz", renamed)
    for bad, error in ((rejected, "already listed"), (renamed, "frames already stored as walk")):
        result = subprocess.run([*cmd, "--out", str(tmp_path / "invalid"), "--append-clip", str(bad)],
                                capture_output=True, text=True)
        assert result.returncode != 0 and error in result.stderr
    assert not (tmp_path / "invalid").exists()
    assert (base / "manifest.csv").read_bytes() == manifest.read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires mapped CUDA host memory")
def test_mapped_host_reference_replays_with_new_indices(cache, monkeypatch):
    src, _, packed = cache
    monkeypatch.setenv("PM_LAZY_FK", "1")
    device = "cuda:0"
    kin = Kinematics(SPEC, device)
    expected = MotionLib.from_dir(str(packed), SPEC, kin, device)
    lib = MotionLib.from_dir(str(packed), SPEC, kin, device, storage_device="cpu")
    feet = ankle_indices(SPEC.tracked_bodies)
    for item in (expected, lib):
        item.set_ref_contact(feet)
    assert lib.mapped_host_bytes >= (lib.q.numel() + lib.qd.numel()) * 4
    for name in ("clip_id", "frame_bin", "root_R", "q", "_qd", "root_v_local", "ref_contact"):
        tensor = getattr(lib, name)
        owner = lib._host_storage[name]
        assert owner.cpu.device.type == "cpu" and tensor.data_ptr() == owner.__cuda_array_interface__["data"][0]
    torch.testing.assert_close(lib.bin_features(), expected.bin_features())
    f = torch.tensor([0, 4, 54, 56], device=device)
    goal = torch.compile(lib.goal, fullgraph=True)
    goal(f, 3)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = goal(f, 3)
        contacts = lib.ref_contact[f]
    # Includes starts, ends and a two-frame clip; values must change on the same captured graph.
    for frames in ([0, 55, 57, 106], [54, 56, 62, 107]):
        f.copy_(torch.tensor(frames, device=device))
        graph.replay()
        torch.testing.assert_close(out, expected.goal(f, 3))
        torch.testing.assert_close(contacts, expected.ref_contact[f])

    # The same backend handles ordinary NPZ files. A surviving CUDA tensor retains its CPU allocation.
    small = MotionLib.from_dir(str(src), SPEC, kin, device, storage_device="cpu")
    alias = small.q
    held = weakref.ref(small._host_storage.pop("q"))
    assert held() is not None
    held().cpu[0, 0] = 0.125
    assert alias[0, 0].item() == 0.125
