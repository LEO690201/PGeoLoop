# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reader for timestamped TUM RGB-D sequences with ground-truth poses."""

from pathlib import Path
from typing import Any, List

import cv2
import numpy as np
import torch
from PIL import Image

from dvlt.data.sources.datasets import CameraModel, DataField, DatasetMetadata, DataSource, DepthType
from .base import BaseDataset


def _quat_xyzw_to_matrix(q):
    x, y, z, w = q
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]], dtype=np.float32)

class TUMRGBD(BaseDataset):
    """Read one TUM sequence, associating RGB, registered depth, and mocap poses by timestamp.

    TUM depth values are optical-axis meters encoded with 5000 units per meter. Freiburg 3
    RGB images are already undistorted and use the published 640x480 pinhole calibration.
    """

    FX, FY, CX, CY = 535.4, 539.2, 320.1, 247.6
    WIDTH, HEIGHT = 640, 480

    def __init__(self, root_path: str, sequence: str = "rgbd_dataset_freiburg3_walking_halfsphere",
                 rgb_depth_tolerance: float = 0.02, pose_tolerance: float = 0.02):
        super().__init__()
        self.root = Path(root_path) / sequence
        self.sequence = sequence
        self.rgb_depth_tolerance = float(rgb_depth_tolerance)
        self.pose_tolerance = float(pose_tolerance)
        rgb = self._read_index(self.root / "rgb.txt")
        depth = self._read_index(self.root / "depth.txt")
        poses = self._read_poses(self.root / "groundtruth.txt")
        if not rgb or not depth or not poses:
            raise RuntimeError(f"Missing RGB, depth, or ground truth entries under {self.root}")
        rgb_ts = np.asarray([x[0] for x in rgb])
        depth_ts = np.asarray([x[0] for x in depth])
        pose_ts = np.asarray([x[0] for x in poses])
        self.frames = []
        for t_rgb, rgb_name in rgb:
            di = int(np.argmin(np.abs(depth_ts - t_rgb)))
            pi = int(np.argmin(np.abs(pose_ts - t_rgb)))
            dt = abs(float(depth_ts[di] - t_rgb))
            pt = abs(float(pose_ts[pi] - t_rgb))
            if dt > self.rgb_depth_tolerance or pt > self.pose_tolerance:
                continue
            self.frames.append((t_rgb, self.root / rgb_name, self.root / depth[di][1], poses[pi][1], dt, pt))
        if len(self.frames) < 12:
            raise RuntimeError(f"Only {len(self.frames)} synchronized frames found; expected at least 12")
        sizes = {Image.open(self.frames[0][1]).size}
        if sizes != {(self.WIDTH, self.HEIGHT)}:
            raise ValueError(f"Unexpected RGB sizes {sizes}; calibration assumes 640x480")
        calibration = self.root / "calibration.txt"
        if calibration.is_file():
            values = np.asarray([float(x) for x in calibration.read_text().split()], dtype=np.float32)
            if values.shape != (4,):
                raise ValueError(f"Expected fx fy cx cy in {calibration}, got {values.shape}")
            self._intrinsics = torch.from_numpy(values)
        else:
            self._intrinsics = torch.tensor([self.FX, self.FY, self.CX, self.CY], dtype=torch.float32)

    @staticmethod
    def _read_index(path: Path):
        out = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                ts, name = line.split()[:2]
                out.append((float(ts), name))
        return out

    @staticmethod
    def _read_poses(path: Path):
        out = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                v = np.asarray([float(x) for x in line.split()], dtype=np.float64)
                if len(v) != 8:
                    continue
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = _quat_xyzw_to_matrix(v[4:8])
                pose[:3, 3] = v[1:4]
                out.append((float(v[0]), pose))
        return out

    def available_data_fields(self) -> List[DataField]:
        return [DataField.KEY, DataField.IMAGE_RGB, DataField.DEPTH,
                DataField.CAMERA_C2W_TRANSFORM, DataField.CAMERA_INTRINSICS, DataField.CAMERA_MODEL]

    def num_videos(self) -> int:
        return 1

    def num_views(self, video_idx: int) -> int:
        return 1

    def num_frames(self, video_idx: int, view_idx: int = 0) -> int:
        return len(self.frames)

    def get_dataset_metadata(self) -> DatasetMetadata:
        return DatasetMetadata(has_ordered_frames=True, fps=30, has_variable_size_images=False,
                               is_metric_scale=True, depth_type=DepthType.METRIC, data_origin=DataSource.REAL)

    def read_video_metadata(self, video_idx: int) -> dict[str, Any]:
        return {"max_rgb_depth_dt": max(f[4] for f in self.frames),
                "max_rgb_pose_dt": max(f[5] for f in self.frames)}

    def _read_data(self, video_idx: int, frame_idxs: List[int], view_idxs: List[int],
                   data_fields: List[DataField]) -> dict[DataField, Any]:
        result: dict[DataField, Any] = {DataField.KEY: self.sequence}
        if DataField.IMAGE_RGB in data_fields:
            images = []
            for idx in frame_idxs:
                image = cv2.imread(str(self.frames[idx][1]), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(self.frames[idx][1])
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images.append(torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0)
            result[DataField.IMAGE_RGB] = images
        if DataField.DEPTH in data_fields:
            depths = []
            for idx in frame_idxs:
                raw = cv2.imread(str(self.frames[idx][2]), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.ndim != 2:
                    raise ValueError(f"Invalid registered depth image: {self.frames[idx][2]}")
                depth = raw.astype(np.float32) / 5000.0
                depth[raw == 0] = 0.0
                depths.append(torch.from_numpy(depth))
            result[DataField.DEPTH] = depths
        if DataField.CAMERA_C2W_TRANSFORM in data_fields:
            result[DataField.CAMERA_C2W_TRANSFORM] = torch.stack(
                [torch.from_numpy(self.frames[idx][3].copy()) for idx in frame_idxs])
        if DataField.CAMERA_INTRINSICS in data_fields:
            result[DataField.CAMERA_INTRINSICS] = self._intrinsics.repeat(len(frame_idxs), 1)
        if DataField.CAMERA_MODEL in data_fields:
            result[DataField.CAMERA_MODEL] = torch.full((len(frame_idxs),), CameraModel.PINHOLE.value, dtype=torch.uint8)
        return result
