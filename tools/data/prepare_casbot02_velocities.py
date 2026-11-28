"""Attach the recorded reference velocities to an existing 50 Hz CASBOT02 pose cache."""

import argparse
import functools
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from partymimic.casbot02.motion_io import load_reference
from prepare_casbot02 import _manifest_layout


def write_batch(batch, *, poses, velocities, joints):
    reference = np.load(poses, mmap_mode="r")
    output = np.load(velocities, mmap_mode="r+")
    for path, start, length in batch:
        p, quat, v, w, q, qd, fps = load_reference(path, joints)
        span = slice(start, start + length)
        if fps != 50 or not np.array_equal(reference[span], np.column_stack((p, quat, q))):
            raise ValueError(f"{path}: frame count, pose or sample rate differs from the frozen training cache")
        output[span] = np.column_stack((v, w, qd))
    return len(batch)


def prepare(cache, directories, overrides, workers):
    index = json.loads((cache / "motion_index.json").read_text())
    manifest = cache / "manifest.csv"
    snapshot = manifest.read_bytes()
    checksum = hashlib.sha256(snapshot).hexdigest()
    if index["format"] != "casbot02-50hz-v1" or checksum != index["manifest_sha256"]:
        raise ValueError(f"{cache}: expected a verified CASBOT02 v1 pose cache")
    joints = tuple(index["joint_names"])
    _, clips, nframes, _ = _manifest_layout(snapshot, manifest)
    shape = (nframes, 6 + len(joints))
    if nframes != index["frame_count"] or len(clips) != index["clip_count"]:
        raise ValueError(f"{cache}: manifest counts differ from the pose cache")
    destination = cache / "supermimic_reference"
    meta = dict(format="casbot02-supermimic-vel-v1", manifest_sha256=checksum,
                joint_names=list(joints), frame_count=nframes)
    if destination.exists():
        values = np.load(destination / "velocities.npy", mmap_mode="r")
        if json.loads((destination / "index.json").read_text()) != meta or values.shape != shape or values.dtype != np.float32:
            raise ValueError(f"{destination}: incompatible velocity cache")
        return destination

    explicit = {path.stem: path for path in overrides}
    if len(explicit) != len(overrides) or set(explicit) - {name for name, _, _ in clips}:
        raise ValueError("Each --clip must select one distinct clip in the manifest")
    # Resolve by name once. Explicit X1 and YELLOW take precedence over any BONES namesakes.
    tasks = []
    for name, start, length in clips:
        path = explicit.get(name)
        if path is None:
            path = next((d / f"{name}.npz" for d in directories if (d / f"{name}.npz").is_file()), None)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing recorded NPZ for {name}")
        tasks.append((path, start, length))
    poses = cache / "frames.npy"
    raw = np.load(poses, mmap_mode="r")
    if raw.shape != (nframes, 7 + len(joints)) or raw.dtype != np.float32:
        raise ValueError(f"{poses}: invalid pose array")
    with TemporaryDirectory(prefix=".supermimic-vel-", dir=cache) as temp:
        stage = Path(temp)
        velocities = stage / "velocities.npy"
        np.lib.format.open_memmap(velocities, mode="w+", dtype=np.float32, shape=shape)
        work = functools.partial(write_batch, poses=poses, velocities=velocities, joints=joints)
        batches = (tasks[i:i + 128] for i in range(0, len(tasks), 128))
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count in pool.map(work, batches):
                done += count
                if done % 8192 == 0 or done == len(tasks):
                    print(f"Verified {done}/{len(tasks)} clips", flush=True)
        (stage / "index.json").write_text(json.dumps(meta, indent=2) + "\n")
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--source", type=Path, action="append", default=[], help="NPZ directory in priority order")
    parser.add_argument("--clip", type=Path, action="append", default=[], help="use this exact NPZ for its clip name")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(prepare(args.cache, args.source, args.clip, args.workers), flush=True)
