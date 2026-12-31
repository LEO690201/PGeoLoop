"""Single-video reader for official ARKitScenes upsampling RGB/Faro depth."""
from pathlib import Path
import re

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from dvlt.data.sources.datasets import (
    CameraModel, DataField, DatasetMetadata, DataSource, DepthType,
)
from dvlt.data.sources.datasets.base import BaseDataset


class ARKitScenesUpsampling(BaseDataset):
    """Read time-matched high-resolution RGB/Faro depth and raw camera metadata."""
    def __init__(
        self,
        root_path: str,
        video_id: str = "42446156",
        max_frames: int = 12,
        metadata_root: str | None = None,
        pose_tolerance_sec: float = 0.05,
    ):
        super().__init__()
        self.root = Path(root_path)
        self.video_id = str(video_id)
        self.max_frames = int(max_frames)
        self.metadata_root = Path(metadata_root) if metadata_root else None
        rgb_dir = self.root / "wide"
        depth_dir = self.root / "highres_depth"
        if not rgb_dir.is_dir() or not depth_dir.is_dir():
            raise FileNotFoundError(f"Expected wide/ and highres_depth/ under {self.root}")

        def keyed(directory: Path, pattern: str):
            result = {}
            for path in directory.glob(pattern):
                match = re.search(r"_(\d+\.\d+)\.", path.name)
                if match:
                    result[match.group(1)] = path
            return result

        rgb, depth = keyed(rgb_dir, "*.png"), keyed(depth_dir, "*.png")
        common = sorted(set(rgb) & set(depth), key=float)
        if len(common) < self.max_frames:
            raise ValueError(f"Only {len(common)} RGB/Faro-depth timestamps, need {self.max_frames}")
        indices = np.linspace(0, len(common) - 1, self.max_frames, dtype=np.int64)
        selected = [common[i] for i in indices]
        if len(set(selected)) != self.max_frames:
            raise RuntimeError("Uniform timestamp selection produced duplicate frames")
        self.frames = [(rgb[t], depth[t], t) for t in selected]
        self.pose_tolerance_sec = float(pose_tolerance_sec)

        self.frame_intrinsics = None
        self.frame_poses = None
        self.calibration_size = None
        if self.metadata_root is not None:
            intr_dir = self.metadata_root / "lowres_wide_intrinsics"
            traj_path = self.metadata_root / "lowres_wide.traj"
            if not intr_dir.is_dir() or not traj_path.is_file():
                raise FileNotFoundError(f"Expected trajectory and intrinsics under {self.metadata_root}")
            intrinsics = keyed(intr_dir, "*.pincam")
            trajectory = []
            for line in traj_path.read_text().splitlines():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                values = np.asarray([float(v) for v in line.split()], dtype=np.float64)
                if values.shape != (7,):
                    raise ValueError(f"Expected 7 trajectory columns, got {values.shape}")
                trajectory.append(values)
            trajectory = np.asarray(trajectory, dtype=np.float64)
            if len(trajectory) < 2 or np.any(np.diff(trajectory[:, 0]) <= 0):
                raise ValueError("Trajectory must contain >=2 strictly ordered timestamps")
            self.trajectory = trajectory
            self.frame_intrinsics = []
            self.frame_poses = []
            for rgb_path, _, timestamp in self.frames:
                if timestamp not in intrinsics:
                    raise ValueError(f"No exact timestamp-matched intrinsics for {timestamp}")
                calib = np.asarray([float(v) for v in intrinsics[timestamp].read_text().split()])
                if calib.shape != (6,):
                    raise ValueError(f"Expected 6 .pincam values for {timestamp}, got {calib.shape}")
                cw, ch, fx, fy, cx, cy = calib
                with Image.open(rgb_path) as im:
                    iw, ih = im.size
                if not np.isclose(iw / ih, cw / ch, rtol=0, atol=1e-6):
                    raise ValueError(f"Image/calibration aspect ratio mismatch at {timestamp}: {(iw, ih)} vs {(cw, ch)}")
                self.calibration_size = (int(cw), int(ch))
                sx, sy = iw / cw, ih / ch
                self.frame_intrinsics.append([fx * sx, fy * sy, cx * sx, cy * sy])
                self.frame_poses.append(self._interpolate_camera_to_world(float(timestamp)))
            self.frame_intrinsics = np.asarray(self.frame_intrinsics, dtype=np.float32)
            self.frame_poses = np.asarray(self.frame_poses, dtype=np.float32)

    def _interpolate_camera_to_world(self, timestamp: float) -> np.ndarray:
        """Interpolate Apple trajectory (world-to-camera) without extrapolation."""
        times = self.trajectory[:, 0]
        if timestamp < times[0] or timestamp > times[-1]:
            raise ValueError(f"Timestamp {timestamp} is outside trajectory coverage")
        right = int(np.searchsorted(times, timestamp, side="left"))
        if right < len(times) and np.isclose(times[right], timestamp, atol=1e-9):
            left = right
            alpha = 0.0
        else:
            left = right - 1
            if left < 0 or right >= len(times):
                raise ValueError(f"Cannot interpolate trajectory at {timestamp}")
            alpha = (timestamp - times[left]) / (times[right] - times[left])
        nearest_delta = float(np.min(np.abs(times - timestamp)))
        if nearest_delta > self.pose_tolerance_sec + 1e-9:
            raise ValueError(
                f"Nearest trajectory row is {nearest_delta:.9f}s away "
                f"(limit {self.pose_tolerance_sec}s) at {timestamp:.9f}"
            )

        rows = self.trajectory[[left, right]]
        rotations = Rotation.from_rotvec(rows[:, 1:4])
        if left == right:
            rotation_w2c = rotations[0].as_matrix()
            translation_w2c = rows[0, 4:7]
        else:
            rotation_w2c = Slerp(times[[left, right]], rotations)([timestamp]).as_matrix()[0]
            translation_w2c = (1.0 - alpha) * rows[0, 4:7] + alpha * rows[1, 4:7]
        # Official ARKitScenes code treats Rodrigues + translation as world-to-camera,
        # then inverts this matrix before lifting camera points into world coordinates.
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = rotation_w2c
        w2c[:3, 3] = translation_w2c
        return np.linalg.inv(w2c)

    def available_data_fields(self):
        fields = [DataField.KEY, DataField.IMAGE_RGB, DataField.DEPTH]
        if self.frame_intrinsics is not None:
            fields.extend([
                DataField.CAMERA_C2W_TRANSFORM,
                DataField.CAMERA_INTRINSICS,
                DataField.CAMERA_MODEL,
            ])
        return fields

    def num_videos(self):
        return 1

    def num_views(self, video_idx: int):
        if video_idx != 0:
            raise IndexError(video_idx)
        return 1

    def num_frames(self, video_idx: int, view_idx: int = 0):
        if video_idx != 0 or view_idx != 0:
            raise IndexError((video_idx, view_idx))
        return len(self.frames)

    def get_dataset_metadata(self):
        return DatasetMetadata(has_ordered_frames=True, fps=None,
                               has_variable_size_images=False, is_metric_scale=True,
                               depth_type=DepthType.METRIC, data_origin=DataSource.REAL)

    def _read_data(self, video_idx, frame_idxs, view_idxs, data_fields):
        if video_idx != 0 or any(v != 0 for v in view_idxs):
            raise IndexError((video_idx, view_idxs))
        if any(i < 0 or i >= len(self.frames) for i in frame_idxs):
            raise IndexError(frame_idxs)
        result = {DataField.KEY: self.video_id}
        if DataField.IMAGE_RGB in data_fields:
            images = []
            for i in frame_idxs:
                arr = np.asarray(Image.open(self.frames[i][0]).convert("RGB"), dtype=np.uint8)
                images.append(torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0)
            result[DataField.IMAGE_RGB] = images
        if DataField.DEPTH in data_fields:
            depths = []
            for i in frame_idxs:
                # Official ARKitScenes depth PNG is uint16 millimeters; zero is invalid.
                arr = np.asarray(Image.open(self.frames[i][1]), dtype=np.float32) / 1000.0
                depths.append(torch.from_numpy(arr.copy()))
            result[DataField.DEPTH] = depths
        if DataField.CAMERA_C2W_TRANSFORM in data_fields:
            result[DataField.CAMERA_C2W_TRANSFORM] = torch.from_numpy(
                self.frame_poses[frame_idxs].copy()).float()
        if DataField.CAMERA_INTRINSICS in data_fields:
            result[DataField.CAMERA_INTRINSICS] = torch.from_numpy(
                self.frame_intrinsics[frame_idxs].copy()).float()
        if DataField.CAMERA_MODEL in data_fields:
            result[DataField.CAMERA_MODEL] = torch.full(
                (len(frame_idxs),), CameraModel.PINHOLE.value, dtype=torch.uint8)
        return result
