"""Prepare shared CASBOT02 motion NPZs or build a packed PartyMimic training cache.

  python tools/data/prepare_casbot02.py --src <npz-dir> --out data/casbot02_motions --clips 踏步
  python tools/data/prepare_casbot02.py --src <bones-dir> --out data/casbot02_bones --manifest <manifest_filtered.csv>
  python tools/data/prepare_casbot02.py --extend-packed <base-cache> --append-clip <clip.npz> --out <new-cache>

Full SuperMimic NPZ directories can also be passed directly to --motion_dir.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def prepare_reference(source, output, robot):
    """Keep the archive intact, adding only the base_link aliases missing in older references."""
    from partymimic.casbot02.motion_io import validate_shared_reference

    # Validate the exact bytes that will be published in the staged output.
    shutil.copyfile(source, output)
    with np.load(output, allow_pickle=False) as clip:
        try:
            roots = validate_shared_reference(
                clip, robot.joint_names, require_roots=False, required_bodies=robot.tracked_bodies,
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{source}: cannot prepare a shared full-body reference: {exc}") from exc
        missing = {key: value for key, value in roots.items() if key not in clip}
    if missing:
        with ZipFile(output, "a", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in missing.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, value, allow_pickle=False)
    return len(roots["root_pos_w"])


def manifest_clips(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"name", "keep"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected SuperMimic manifest columns 'name' and 'keep'")
        names = []
        for row in rows:
            if row["keep"] not in {"0", "1"}:
                raise ValueError(f"{path}:{rows.line_num}: expected keep=0 or 1")
            if row["keep"] == "1":
                names.append(row["name"])
        return names


def source_clip(src: Path, fallback_src: Path | None, name: str) -> Path:
    path = src / f"{name}.npz"
    if fallback_src is None or path.exists():
        return path
    alternate = fallback_src / path.name
    if not alternate.is_file():
        raise FileNotFoundError(f"Selected clip is missing from both sources: {path} and {alternate}")
    return alternate


def _pack_batch(task):
    from partymimic.casbot02.motion_io import load_motion

    output, joint_names, batch = task
    frames = np.load(output, mmap_mode="r+")
    for path, start, length in batch:
        p, quat, q, fps = load_motion(str(path), joint_names)
        if fps != 50 or len(p) != length:
            raise ValueError(f"{path.stem}: expected {length} frames at 50 Hz, found {len(p)} at {fps} Hz")
        clip = frames[start : start + length]
        clip[:, :3], clip[:, 3:7], clip[:, 7:] = p, quat, q
    return len(batch)


def _manifest_layout(snapshot: bytes, manifest: Path, new_name: str | None = None):
    rows = csv.DictReader(io.StringIO(snapshot.decode("utf-8-sig")))
    if not {"name", "frames", "keep"}.issubset(rows.fieldnames or ()):
        raise ValueError(f"{manifest}: expected name,frames,keep columns")
    selected = []
    seen = set()
    nframes = nrows = 0
    for row in rows:
        nrows += 1
        if new_name is not None and row["name"] == new_name:
            raise ValueError(f"{manifest}: clip name already listed: {new_name}")
        if row["keep"] == "0":
            continue
        name, length = row["name"], int(row["frames"])
        if row["keep"] != "1" or not name or name in seen or Path(name).name != name or length < 2:
            raise ValueError(f"{manifest}:{rows.line_num}: invalid clip entry")
        seen.add(name)
        selected.append((name, nframes, length))
        nframes += length
    if not selected:
        raise ValueError(f"{manifest}: no selected clips")
    return rows.fieldnames, selected, nframes, nrows


def pack_manifest(src: Path, manifest: Path, out: Path, joint_names: tuple[str, ...], workers: int,
                  fallback_src: Path | None = None):
    """Pack the selected native-rate clips into contiguous float32 frames, without losing their boundaries."""
    snapshot = manifest.read_bytes()
    _, selected, nframes, nrows = _manifest_layout(snapshot, manifest)
    sources = []
    fallback_clips = []
    for name, start, length in selected:
        path = source_clip(src, fallback_src, name)
        if path.parent != src:
            fallback_clips.append(name)
        sources.append((path, start, length))
    with TemporaryDirectory(prefix=".packing-casbot02-", dir=out.parent) as temp:
        stage = Path(temp)
        frames = stage / "frames.npy"
        del_array = np.lib.format.open_memmap(frames, mode="w+", dtype=np.float32,
                                             shape=(nframes, 7 + len(joint_names)))
        del del_array
        metadata = {"format": "casbot02-50hz-v1", "robot": "casbot02", "joint_names": joint_names,
                    "source": str(src.resolve()), "manifest": str(manifest.resolve()),
                    "manifest_sha256": hashlib.sha256(snapshot).hexdigest(), "rows": nrows,
                    "clip_count": len(selected), "frame_count": nframes}
        if fallback_src is not None:
            metadata.update(fallback_source=str(fallback_src.resolve()), fallback_clips=fallback_clips)
        tasks = ((frames, joint_names, sources[s:s + 128]) for s in range(0, len(sources), 128))
        print(f"Packing {len(selected)} clips, {nframes} frames from {manifest}", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = 0
            for count in pool.map(_pack_batch, tasks):
                done += count
                if done % 5120 == 0 or done == len(selected):
                    print(f"Packed {done}/{len(selected)} clips", flush=True)
        (stage / "manifest.csv").write_bytes(snapshot)
        (stage / "motion_index.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(out)
    print(f"{nframes} 50 Hz reference frames -> {out}", flush=True)


def extend_packed(base: Path, clip: Path, out: Path, joint_names: tuple[str, ...]):
    """Make an independent packed cache with one additional native-rate SDK clip."""
    from partymimic.casbot02.motion_io import load_motion

    if clip.suffix != ".npz":
        raise ValueError(f"{clip}: expected an NPZ clip")
    info = json.loads((base / "motion_index.json").read_text())
    if (info["format"], info["robot"], info["joint_names"]) != ("casbot02-50hz-v1", "casbot02", list(joint_names)):
        raise ValueError(f"{base}: expected CASBOT02 50 Hz cache in model joint order")
    manifest = base / "manifest.csv"
    snapshot = manifest.read_bytes()
    base_digest = hashlib.sha256(snapshot).hexdigest()
    if base_digest != info["manifest_sha256"]:
        raise ValueError(f"{manifest}: base manifest checksum mismatch")
    columns, selection, nframes, nrows = _manifest_layout(snapshot, manifest, new_name=clip.stem)
    raw = np.load(base / "frames.npy", mmap_mode="r", allow_pickle=False)
    if ((nrows, len(selection), nframes) != (info["rows"], info["clip_count"], info["frame_count"])
            or raw.shape != (nframes, 7 + len(joint_names)) or raw.dtype != np.float32 or not raw.flags.c_contiguous):
        raise ValueError(f"{base}: inconsistent packed frame/clip dimensions")

    with TemporaryDirectory(prefix=".packing-casbot02-", dir=out.parent) as temp:
        stage = Path(temp)
        reference = Path("supplements") / clip.name
        (stage / reference.parent).mkdir()
        shutil.copyfile(clip, stage / reference)
        with (stage / reference).open("rb") as source:
            checksum = hashlib.sha256()
            for block in iter(lambda: source.read(1024 * 1024), b""):
                checksum.update(block)
            clip_digest = checksum.hexdigest()
            source.seek(0)
            p, quat, q, fps = load_motion(source, joint_names)
        if fps != 50:
            raise ValueError(f"{clip}: expected 50 Hz, found {fps} Hz")
        tail = np.column_stack((p, quat, q)).astype(np.float32, copy=False)
        for name, start, length in selection:
            if length == len(tail) and np.array_equal(raw[start:start + length], tail):
                raise ValueError(f"{clip}: frames already stored as {name}")

        row = {"name": clip.stem, "frames": len(tail), "keep": "1"}
        if "reason" in columns:
            row["reason"] = "sdk_supplement"
        line = io.StringIO(newline="")
        csv.DictWriter(line, columns).writerow(row)
        if not snapshot.endswith((b"\n", b"\r")):
            snapshot += b"\r\n"
        snapshot += line.getvalue().encode("utf-8")
        frames = np.lib.format.open_memmap(stage / "frames.npy", mode="w+", dtype=np.float32,
                                           shape=(nframes + len(tail), raw.shape[1]))
        base_payload = hashlib.sha256()
        for start in range(0, nframes, 131072):
            block = raw[start:start + 131072]
            frames[start:start + len(block)] = block
            base_payload.update(block)
        frames[nframes:] = tail
        frames.flush()
        del frames
        info.update(manifest=str((out / "manifest.csv").resolve()), manifest_sha256=hashlib.sha256(snapshot).hexdigest(),
                    rows=nrows + 1, clip_count=len(selection) + 1, frame_count=nframes + len(tail),
                    base_cache=str(base.resolve()), base_manifest_sha256=base_digest,
                    base_frame_payload_sha256=base_payload.hexdigest(),
                    supplement={"name": clip.stem, "source": str(clip.resolve()), "file": reference.as_posix(),
                                "sha256": clip_digest, "frames": len(tail)})
        (stage / "manifest.csv").write_bytes(snapshot)
        (stage / "motion_index.json").write_text(json.dumps(info, indent=2) + "\n")
        stage.rename(out)
    print(f"Added {clip.stem} ({len(tail)} frames at 50 Hz) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--src", type=Path, help="directory containing the original CASBOT02 NPZs")
    source.add_argument("--extend-packed", type=Path, help="existing packed library to extend in a new cache")
    ap.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    selection = ap.add_mutually_exclusive_group(required=True)
    selection.add_argument("--clips", nargs="+", help="clip stems")
    selection.add_argument("--manifest", type=Path, help="SuperMimic name,keep CSV; select only keep=1")
    selection.add_argument("--append-clip", type=Path, help="native 50 Hz supplementary NPZ for --extend-packed")
    ap.add_argument("--packed", action="store_true", help="pack a 50 Hz name,frames,keep manifest into one training library")
    ap.add_argument("--fallback-src", type=Path, help="directory to use for selected clips absent from --src")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1), help="workers for --packed")
    args = ap.parse_args()
    if args.fallback_src is not None and args.src is None:
        ap.error("--fallback-src requires --src")
    if (args.extend_packed is None) != (args.append_clip is None) or args.extend_packed is not None and args.packed:
        ap.error("use --extend-packed with --append-clip and a separate --out directory")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        ap.error(f"output directory is already populated: {args.out}")

    from partymimic.robot import get_robot
    robot = get_robot("casbot02")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.extend_packed is not None:
        extend_packed(args.extend_packed, args.append_clip, args.out, robot.joint_names)
        return
    if args.packed:
        if args.manifest is None or args.workers < 1:
            ap.error("--packed requires --manifest and at least one worker")
        pack_manifest(args.src, args.manifest, args.out, robot.joint_names, args.workers, args.fallback_src)
        return
    names = args.clips if args.clips is not None else manifest_clips(args.manifest)
    if not names or len(set(names)) != len(names) or any(not n or Path(n).name != n for n in names):
        ap.error("expected one or more distinct clip stems without directories")
    frames = 0
    # Publish only after all selected clips have been validated and converted.
    with TemporaryDirectory(prefix=".casbot02-", dir=args.out.parent) as staging:
        for name in names:
            source = source_clip(args.src, args.fallback_src, name)
            frames += prepare_reference(source, Path(staging) / source.name, robot)
        Path(staging).rename(args.out)
    print(f"{len(names)} CASBOT02 clips, {frames} source frames -> {args.out}")


if __name__ == "__main__":
    main()
