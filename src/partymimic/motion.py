"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import os
from pathlib import Path
from collections import defaultdict
from typing import Callable

import numpy as np
import torch

from . import terrain
from .kinematics import Kinematics
from .mapped_host import MappedHost
from .robot import MotionArrays, RobotSpec
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
LAZY_FK_FRAMES = 20_000_000  # above this many frames the tracked-body states are not stored (PM_LAZY_FK=0/1 forces)
_PACKED_BATCH_FRAMES = 131072


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)

# --interface: what the policy is told about the reference. "joint": root motion + joint positions / velocities per goal
# frame (GOAL_Q_OFFSET layout). "sparse5": poses of five keypoints per goal frame in the reference's own current pelvis
# heading frame, pelvis position + 6D (9), head 6D (6), then left wrist, right wrist, left ankle, right ankle position
# + 6D (9 each); no joint or velocity channel.
INTERFACES = ("joint", "sparse5")
SPARSE5_FRAME = 9 + 6 + 4 * 9
# sparse5 observation block (mdp.MDP.kp_err): wrist / ankle position (4 x 3) and orientation (4 x 3, so3_log) errors and
# the head orientation error (3) of the robot against reference frame f, both relative to their own pelvis heading frame
SPARSE5_ERR = 4 * 3 + 4 * 3 + 3
# --obs_err (joint interface only): "kp" adds sparse5's keypoint-error block for the decoder
OBS_ERRS = ("none", "kp")


def ankle_indices(tracked: tuple[str, ...]) -> list[int]:
    """Tracked ankle-roll body for each foot, in left, right order."""
    feet = []
    for side in ("left_", "right_"):
        matches = [i for i, name in enumerate(tracked) if name.startswith(side) and name.endswith("_ankle_roll_link")]
        if len(matches) != 1:
            raise ValueError(f"Expected one {side}ankle-roll body in {tracked}")
        feet.append(matches[0])
    return feet


def sparse5_bodies(tracked: tuple[str, ...]) -> list[int]:
    """Root, rigid torso/head orientation, left/right wrists and left/right feet."""
    head = next(n for n in ("waist_yaw_link", "torso_link") if n in tracked)
    wrist = [n for n in tracked if "_wrist_" in n]
    names = [tracked[0], head, *(next(n for n in wrist if n.startswith(s)) for s in ("left", "right"))]
    return [tracked.index(n) for n in names] + ankle_indices(tracked)


class MotionLib:
    supermimic = False

    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        self.device = device
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens = []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            # SuperMimic exports and prepared PartyMimic NPZs are already at the
            # control rate. Preserve their exact frames, including the endpoint.
            T_src = p.shape[0]
            if src_fps != 1.0 / CONTROL_DT:
                dur = (T_src - 1) / src_fps
                n = int(np.floor(dur / CONTROL_DT)) + 1
                t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
                i0 = torch.clamp(t.floor().long(), max=T_src - 2)
                a = (t - i0.float()).clamp(0, 1)
                p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
                j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
                quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(len(p))
        self._set_lengths(lens)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self._qd = cat(jq), cat(jqd)
        del ps, qs, js, root_p, root_R, root_v, root_w, jq, jqd
        self._finish_loading(kin)

    def _set_lengths(self, lengths):
        self.clip_len = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        self.num_frames = int(sum(lengths))
        self.clip_start = self.clip_len.cumsum(0) - self.clip_len
        self.clip_end = self.clip_start + self.clip_len - 1

    @property
    def qd(self):
        """Joint velocities, computed on access for large packed libraries using lazy FK."""
        return self._qd if self._qd is not None else _LazyJointVelocity(self)

    def joint_velocity(self, f):
        """Frame-indexed joint velocities with one-sided differences at clip endpoints."""
        if self._qd is not None:
            return self._qd[f]
        if isinstance(f, slice):
            indices = range(*f.indices(self.num_frames))
            f = torch.arange(len(indices), device=self.q.device) * indices.step + indices.start
        else:
            f = torch.as_tensor(f, device=self.q.device)
            if f.dtype == torch.bool:
                f = torch.where(f)[0]
        clip = self.clip_id[f]
        f = torch.where(f < 0, f + self.num_frames, f)
        prev = torch.maximum(f - 1, self.clip_start[clip])
        nxt = torch.minimum(f + 1, self.clip_end[clip])
        dt = (nxt - prev).float().unsqueeze(-1) * CONTROL_DT
        return (self.q[nxt] - self.q[prev]) / dt

    def _finish_loading(self, kin):
        self.kin = kin
        lazy = os.environ.get("PM_LAZY_FK")
        # tracked-body states take 1.3 KB per frame (G1): large libraries recompute them from the root and joints
        self.lazy_fk = self.num_frames > LAZY_FK_FRAMES if lazy is None else lazy == "1"
        if self.lazy_fk:
            self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        else:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e],
                                      self.q[s:e], self.joint_velocity(slice(s, e)))
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        self._init_bins()

    def _init_bins(self) -> None:
        """Tile each clip with one-second bins, including its last partial bin."""
        dev = self.device
        self.clip_id = torch.repeat_interleave(self.clip_len, output_size=self.num_frames)
        per_clip = (self.clip_len + BIN_FRAMES - 1) // BIN_FRAMES
        first_bin = per_clip.cumsum(0) - per_clip
        self.num_bins = int(per_clip.sum())
        self.bin_clip = torch.repeat_interleave(per_clip, output_size=self.num_bins)
        offset = torch.arange(self.num_bins, device=dev) - first_bin[self.bin_clip]
        self.bin_start = self.clip_start[self.bin_clip] + BIN_FRAMES * offset
        widths = (self.clip_len[self.bin_clip] - BIN_FRAMES * offset).clamp(max=BIN_FRAMES)
        self.frame_bin = torch.repeat_interleave(widths, output_size=self.num_frames)

    def bin_features(self) -> torch.Tensor:
        """(num_bins, 5) per 1 s bin of the reference: root height mean and std, log(1 + horizontal root speed),
        |yaw rate|, log(1 + joint speed norm)."""
        sums = torch.zeros(self.num_bins, 5, device=self.device)
        for s in range(0, self.num_frames, 262144):
            rows = slice(s, min(s + 262144, self.num_frames))
            z = self.root_p[rows, 2]
            features = torch.stack((z, z.square(), self.root_v[rows, :2].norm(dim=-1),
                                    self.root_w[rows, 2].abs(), self.joint_velocity(rows).norm(dim=-1)), -1)
            sums.index_add_(0, self.frame_bin[rows], features)
        counts = (self.clip_end[self.bin_clip] + 1 - self.bin_start).clamp(max=BIN_FRAMES)
        mz, mz2, speed, yaw, joint_speed = (sums / counts[:, None]).unbind(-1)
        return torch.stack((mz, (mz2 - mz.square()).clamp(min=0).sqrt(), speed.log1p(), yaw, joint_speed.log1p()), -1)

    def bin_clusters(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
        """k-means labels (num_bins,) of the standardized bin_features."""
        x = self.bin_features()
        if len(x) == 1:
            return torch.zeros(1, dtype=torch.long, device=x.device)
        x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        k = min(k, len(x))
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)]

        def assign():
            # Limit the bins-by-centres distance matrix for million-bin libraries.
            return torch.cat([torch.cdist(block, c).argmin(1) for block in x.split(65536)])

        for _ in range(iters):
            lab = assign()
            for j in range(k):
                points = x[lab == j]
                if len(points):
                    c[j] = points.mean(0)
        return assign()

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str, *, storage_device: str | None = None,
                 supermimic: bool = False) -> MotionLib:
        """Load a clip, a clip directory or a packed library, optionally in CUDA-mapped host memory."""
        mapped = storage_device == "cpu" and torch.device(device).type == "cuda"
        load_device = "cpu" if mapped else device
        load_kin = Kinematics(robot, "cpu") if mapped else kin
        directory = Path(path)
        if supermimic and robot.name != "casbot02":
            raise ValueError("The SuperMimic deployment interface requires CASBOT02")
        if (directory / "motion_index.json").is_file():
            lib = MotionLib._from_packed(directory, robot, load_kin, load_device,
                                         materialize_qd=mapped, supermimic=supermimic)
            if supermimic:
                lib._enable_supermimic(robot)
        elif supermimic:
            files = [directory] if directory.is_file() else sorted(directory.glob("*.npz"))
            if not files:
                raise FileNotFoundError(f"No CASBOT02 SuperMimic NPZ references in {path}")
            lib = MotionLib.from_supermimic_files(files, robot, load_kin, load_device)
        elif directory.is_file():
            if Path(path).match(robot.motion_glob):
                loader = robot.load_motion
            elif Path(path).suffix == ".npz":
                loader = load_npz
            else:
                raise ValueError(f"{path}: expected a {robot.motion_glob} or *.npz motion for {robot.name}")
            lib = MotionLib([str(path)], load_kin, load_device, loader)
        else:
            files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
            loader = robot.load_motion
            if not files:  # humanoid_s0 motion library: npz clips of world body states, pelvis first
                files = sorted(glob.glob(os.path.join(path, "*.npz")))
                if not files:
                    raise FileNotFoundError(f"No {robot.name} motion files in {path} (expected {robot.motion_glob} or *.npz)")
                loader = load_npz
            lib = MotionLib(files, load_kin, load_device, loader)
        if mapped:
            lib._map_to_cuda(kin, device)
        return lib

    def _enable_supermimic(self, robot):
        self.supermimic = True
        self.default_q = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32, device=self.device)

    @classmethod
    def from_supermimic_files(cls, files, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        """Load native-rate CASBOT02 references with their recorded velocities in the given clip order."""
        from .casbot02.motion_io import load_reference

        if robot.name != "casbot02":
            raise ValueError("The SuperMimic deployment interface requires CASBOT02")
        files = [Path(file) for file in files]
        if not files:
            raise ValueError("The SuperMimic library needs at least one NPZ clip")
        lib = cls.__new__(cls)
        lib.device = device
        lib.names = [path.stem for path in files]
        clips = []
        for path in files:
            p, quat, v, w, q, qd, fps = load_reference(path, robot.joint_names)
            if fps != 1.0 / CONTROL_DT:
                raise ValueError(f"{path}: SuperMimic requires 50 Hz stored positions and velocities, got {fps} Hz")
            clips.append(tuple(torch.as_tensor(x, dtype=torch.float32) for x in (p, quat, v, w, q, qd)))
        lib._set_lengths([len(clip[0]) for clip in clips])
        lib.root_p, quat, lib.root_v, lib.root_w, lib.q, lib._qd = (
            torch.cat(parts).to(device) for parts in zip(*clips)
        )
        lib.root_R = quat_to_mat(quat)
        lib._enable_supermimic(robot)
        lib._finish_loading(kin)
        return lib

    _host_storage: dict[str, MappedHost] | None = None

    @property
    def mapped_host_bytes(self):
        return sum(allocation.nbytes for allocation in self._host_storage.values()) if self._host_storage else 0

    def _host_tensor(self, name, source):
        """Publish a CPU tensor into mapped RAM, holding the host allocation for this library."""
        if not source.numel():
            return source.to(self.device)
        owner = MappedHost(source.shape, source.dtype, self.device)
        owner.cpu.copy_(source)
        self._host_storage[name] = owner
        return owner.tensor(self.device)

    def _map_to_cuda(self, kin, device):
        self.kin, self.device, self._host_storage = kin, device, {}
        # root_gz is a strided view of root_R, not a second storage allocation.
        del self.root_gz
        for name in tuple(vars(self)):
            value = getattr(self, name)
            if isinstance(value, torch.Tensor):
                if name == "default_q":
                    self.default_q = value.to(device)  # constant used on every goal query
                else:
                    setattr(self, name, self._host_tensor(name, value))
        self.root_gz = self.root_R[:, 2, 2]
        print(f"MotionLib: {self.mapped_host_bytes:,} bytes in mapped pinned CPU RAM "
              f"({len(self._host_storage)} CUDA-verified host allocations); CUDA reads frames on demand", flush=True)

    @classmethod
    def _from_packed(cls, path: Path, robot: RobotSpec, kin: Kinematics, device: str, *, materialize_qd=False,
                     supermimic=False) -> MotionLib:
        """Load tools/data/prepare_casbot02.py --packed without opening an NPZ per clip."""
        info = json.loads((path / "motion_index.json").read_text())
        if (info["format"] != "casbot02-50hz-v1" or info["robot"] != robot.name
                or tuple(info["joint_names"]) != robot.joint_names):
            raise ValueError(f"{path}: packed library does not match the requested robot and joint order")
        snapshot = (path / "manifest.csv").read_bytes()
        if hashlib.sha256(snapshot).hexdigest() != info["manifest_sha256"]:
            raise ValueError(f"{path}: selected motion manifest differs from the packed data")
        rows = csv.DictReader(io.StringIO(snapshot.decode("utf-8-sig")))
        selected = [(row["name"], int(row["frames"])) for row in rows if row["keep"] == "1"]
        lengths = [n for _, n in selected]
        raw = np.load(path / "frames.npy", mmap_mode="r", allow_pickle=False)
        total = sum(lengths)
        if (not selected or min(lengths) < 2 or len(selected) != info["clip_count"] or total != info["frame_count"]
                or raw.dtype != np.float32 or raw.shape != (total, 7 + robot.num_joints)):
            raise ValueError(f"{path}: inconsistent packed frame/clip dimensions")
        saved_vel = None
        if supermimic:
            directory = path / "supermimic_reference"
            metadata = json.loads((directory / "index.json").read_text())
            if (metadata.get("format") != "casbot02-supermimic-vel-v1"
                    or any(metadata.get(k) != info[k] for k in ("manifest_sha256", "joint_names", "frame_count"))):
                raise ValueError(f"{directory}: SuperMimic velocities do not match the selected motion library")
            saved_vel = np.load(directory / "velocities.npy", mmap_mode="r", allow_pickle=False)
            if saved_vel.dtype != np.float32 or saved_vel.shape != (total, 6 + robot.num_joints):
                raise ValueError(f"{directory}: invalid SuperMimic velocity array dimensions or dtype")
        lib = cls.__new__(cls)
        lib.device = device
        lib.names = [name for name, _ in selected]
        lib._set_lengths(lengths)
        lib.root_p = torch.empty((total, 3), dtype=torch.float32, device=device)
        lib.root_R = torch.empty((total, 3, 3), dtype=torch.float32, device=device)
        lib.root_v, lib.root_w = torch.empty_like(lib.root_p), torch.empty_like(lib.root_p)
        lib.q = torch.empty((total, robot.num_joints), dtype=torch.float32, device=device)
        # A full second joint array costs 4.6 GiB for the historical CASBOT02 library.
        # Derivatives at sampled frames use the same finite differences as the native-rate loader.
        lazy_qd = (saved_vel is None and not materialize_qd and total > LAZY_FK_FRAMES
                   and os.environ.get("PM_LAZY_FK", "1") == "1")
        lib._qd = None if lazy_qd else torch.empty_like(lib.q)
        # Batch full clips, preserving central differences and one-sided endpoints on each clip.
        bounds = np.concatenate(([0], np.cumsum(lengths)))
        c = 0
        while c < len(lengths):
            c_end = max(c + 1, int(np.searchsorted(bounds, bounds[c] + _PACKED_BATCH_FRAMES, side="right")) - 1)
            s, e = bounds[c], bounds[c_end]
            data = torch.from_numpy(np.array(raw[s:e], copy=True))
            p, R, q = data[:, :3], quat_to_mat(data[:, 3:7]), data[:, 7:]
            lib.root_p[s:e], lib.root_R[s:e], lib.q[s:e] = p, R, q
            if saved_vel is not None:
                vel = torch.from_numpy(np.array(saved_vel[s:e], copy=True))
                lib.root_v[s:e], lib.root_w[s:e], lib._qd[s:e] = vel[:, :3], vel[:, 3:6], vel[:, 6:]
                c = c_end
                continue
            idx = torch.arange(e - s)
            prev, nxt = idx - 1, idx + 1
            starts, ends = bounds[c:c_end] - s, bounds[c + 1:c_end + 1] - s - 1
            prev[starts], nxt[ends] = idx[starts], idx[ends]
            dt = ((nxt - prev).float() * CONTROL_DT).unsqueeze(-1)
            lib.root_v[s:e] = (p[nxt] - p[prev]) / dt
            if lib._qd is not None:
                lib._qd[s:e] = (q[nxt] - q[prev]) / dt
            lib.root_w[s:e] = so3_log(R[nxt] @ R[prev].transpose(-1, -2)) / dt
            c = c_end
        lib._finish_loading(kin)
        return lib

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (LAFAN1 subject1:
        floor ~4.5 cm against ~3.5 cm for the others)."""
        chunk = 65536
        shape = (self.num_frames, len(feet))
        if self._host_storage is None:
            z = torch.empty(shape, device=self.device)
            self.ref_contact = torch.empty_like(z)
        else:
            heights_owner = MappedHost(shape, torch.float32, self.device)
            z = heights_owner.tensor(self.device)
            contacts_owner = MappedHost(shape, torch.float32, self.device)
            self._host_storage["ref_contact"] = contacts_owner
            self.ref_contact = contacts_owner.tensor(self.device)
        with torch.no_grad():
            for s in range(0, self.num_frames, chunk):
                end = min(s + chunk, self.num_frames)
                f = torch.arange(s, end, device=self.device)
                bp, _, bv, _ = self.bodies(f)
                zf = bp[:, feet, 2]
                if self.terrain_boxes is not None:  # height above the terrain under the foot
                    zf = zf - terrain.top(self.terrain_boxes[self.clip_id[f]], bp[:, feet, 0], bp[:, feet, 1])
                z[s:end] = zf
                self.ref_contact[s:end] = bv[:, feet, :2].norm(dim=-1) < vmax

            # Clips of equal length share a batched quantile call. Each foot keeps its own
            # per-clip floor and the frame-height scratch array is allocated only once.
            clips_by_length = defaultdict(list)
            for clip, length in enumerate(self.clip_len.tolist()):
                clips_by_length[length].append(clip)
            for length, clips in clips_by_length.items():
                offsets = torch.arange(length, device=self.device)
                ids = torch.tensor(clips, device=self.device)
                for batch in ids.split(max(1, chunk // length)):
                    frames = self.clip_start[batch, None] + offsets
                    heights = z[frames]
                    floor = heights.quantile(q, dim=1, keepdim=True)
                    self.ref_contact[frames] *= heights < floor + margin
        if self._host_storage is not None:
            print(f"MotionLib: {self.mapped_host_bytes:,} bytes in mapped pinned CPU RAM including reference contacts",
                  flush=True)

    def bodies(self, f: torch.Tensor):
        """Tracked-body positions, rotations, linear and angular velocities of reference frames f (any shape)."""
        if self.lazy_fk:
            return self.kin.forward(self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.joint_velocity(f))
        return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]

    terrain_boxes: torch.Tensor | None = None  # --terrain: (num_clips, terrain.BOXES, terrain.BOX), set_terrain

    def set_terrain(self, motion_dir: str) -> int:
        """Load the clips' terrain (terrain.load) before set_ref_contact; returns the number of terrain clips."""
        dev = "cpu" if self._host_storage is not None else self.device
        directory = Path(motion_dir)
        boxes, n = terrain.load(str(directory.parent if directory.is_file() else directory), self.names, dev)
        self.terrain_boxes = self._host_tensor("terrain_boxes", boxes) if self._host_storage is not None else boxes
        return n

    interface = "joint"
    obs_err = "none"  # --obs_err: error block of the joint interface (mdp.obs_err_dim)
    kp: list[int] | None = None  # sparse5 / --obs_err kp: tracked-body indices of the keypoints (sparse5_bodies)

    def set_interface(self, interface: str, tracked: tuple[str, ...], obs_err: str = "none") -> None:
        if self.supermimic and (interface != "joint" or obs_err != "none"):
            raise ValueError("The CASBOT02 SuperMimic actor requires joint goals and the six standard proprioception terms")
        assert interface in INTERFACES, interface
        assert obs_err in OBS_ERRS and (obs_err == "none" or interface == "joint"), (interface, obs_err)
        self.interface, self.obs_err = interface, obs_err
        if interface == "sparse5" or obs_err == "kp":
            self.kp = sparse5_bodies(tuple(tracked))
            if self.lazy_fk:
                self.kp_p, self.kp_R = _LazyBodies(self, 0, self.kp), _LazyBodies(self, 1, self.kp)
            elif self._host_storage is not None:
                self.kp_p = self._host_tensor("kp_p", self._host_storage["body_p"].cpu[:, self.kp])
                self.kp_R = self._host_tensor("kp_R", self._host_storage["body_R"].cpu[:, self.kp])
            else:
                self.kp_p, self.kp_R = self.body_p[:, self.kp].contiguous(), self.body_R[:, self.kp].contiguous()

    def goal_dim(self, K: int) -> int:
        if self.interface == "sparse5":
            return K * SPARSE5_FRAME
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        # The legacy controller starts playback at start_frame+1 and anchors the
        # whole feature window to the first frame shown to the policy.
        anchor = fut[:, 0] if self.supermimic else f
        H = yaw_mat(self.root_R[anchor])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        if self.interface == "sparse5":
            Hk = Ht.unsqueeze(2)
            p = mv3(Hk, self.kp_p[fut] - self.root_p[f][:, None, None])  # (B,K,6,3)
            r = mat_to_6d(mm3(Hk, self.kp_R[fut]))  # (B,K,6,6)
            feats = torch.cat((p[:, :, 0], r[:, :, 0], r[:, :, 1], torch.cat((p[:, :, 2:], r[:, :, 2:]), -1).flatten(-2)), -1)
            return feats.reshape(f.shape[0], -1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[anchor].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        if self.supermimic:
            feats = torch.cat((self.q[fut] - self.default_q, self.joint_velocity(fut), dp, rot,
                               self.root_v_local[fut], self.root_w_local[fut]), -1)
            return feats.reshape(f.shape[0], -1)
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.joint_velocity(fut) * 0.1), -1
        )  # (B,K,15+2J)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.joint_velocity(f)


class _LazyJointVelocity:
    def __init__(self, lib: MotionLib):
        self.lib = lib

    def __getitem__(self, frames):
        return self.lib.joint_velocity(frames)


class _LazyBodies:
    """body_p / body_R / body_v / body_w (k = 0..3) of a library without stored body states: indexing with frames
    computes them by forward kinematics (``bodies``); ``sel`` keeps only those tracked bodies (keypoints)."""

    def __init__(self, lib: MotionLib, k: int, sel: list[int] | None = None):
        self.lib, self.k, self.sel = lib, k, sel

    def __getitem__(self, f):
        x = self.lib.bodies(f)[self.k]
        return x if self.sel is None else x[..., self.sel, :] if self.k != 1 else x[..., self.sel, :, :]


def load_npz(path: str):
    d = np.load(path)
    return d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"], float(d["fps"].reshape(-1)[0])


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
