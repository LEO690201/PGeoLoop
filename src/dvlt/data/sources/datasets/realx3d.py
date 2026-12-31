# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal RealX3D paired-view reader for frozen reconstruction diagnostics."""
from pathlib import Path
from typing import Any, List
import json

import cv2
import numpy as np
import torch

from . import CameraModel, DataField, DatasetMetadata, DataSource, DepthType
from .base import BaseDataset


class RealX3D(BaseDataset):
    """Read one RealX3D scene; optionally replace selected sharp views by paired train images."""

    def __init__(self, root_path: str, depth_root_path: str, split: str = "val",
                 corrupt_frame: str = ""):
        super().__init__()
        if split not in {"val", "test"}:
            raise ValueError("split must be 'val' or 'test'")
        self.root = Path(root_path)
        self.depth_root = Path(depth_root_path)
        self.split = split
        self.corrupt_all = corrupt_frame.strip().lower() in {"all", "*"}
        self.corrupt_frame = Path(corrupt_frame).name if corrupt_frame and not self.corrupt_all else ""
        meta = json.loads((self.root / f"transforms_{split}.json").read_text())
        self.width, self.height = int(meta["w"]), int(meta["h"])
        self.intrinsics = np.asarray(
            [meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]], dtype=np.float32)
        self.frames = []
        for entry in meta["frames"]:
            rel = Path(entry["file_path"])
            if rel.parts[0] != split:
                raise ValueError(f"Unexpected split path in {rel}")
            sharp = self.root / rel
            blurred = self.root / "train" / rel.name
            depth = self.depth_root / f"{rel.stem}.png"
            if not sharp.is_file() or not depth.is_file():
                raise FileNotFoundError(f"Missing test image/depth for {rel.name}")
            needs_blurred = self.corrupt_all or rel.name == self.corrupt_frame
            if needs_blurred and not blurred.is_file():
                raise FileNotFoundError(f"Corruption requested for {rel.name}, but paired train image is missing: {blurred}")
            c2w_blender = np.asarray(entry["transform_matrix"], dtype=np.float32)
            # Blender/NeRF camera axes (+X right,+Y up,+Z back) -> OpenCV RDF.
            c2w_opencv = c2w_blender @ np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
            self.frames.append({"name": rel.name, "sharp": sharp,
                                "blurred": blurred if blurred.is_file() else None,
                                "depth": depth, "c2w": c2w_opencv})
        self.frames.sort(key=lambda x: x["name"])
        self._intrinsics = torch.from_numpy(self.intrinsics.copy())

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
        return DatasetMetadata(has_ordered_frames=True, fps=None, has_variable_size_images=False,
                               is_metric_scale=True, depth_type=DepthType.METRIC, data_origin=DataSource.REAL)

    def read_video_metadata(self, video_idx: int) -> dict[str, Any]:
        return {"scene": self.root.name, "split": self.split,
                "corrupt_frame": "all" if self.corrupt_all else (self.corrupt_frame or None)}

    def _read_data(self, video_idx: int, frame_idxs: List[int], view_idxs: List[int],
                   data_fields: List[DataField]) -> dict[DataField, Any]:
        out: dict[DataField, Any] = {DataField.KEY: self.root.name}
        if DataField.IMAGE_RGB in data_fields:
            imgs = []
            for idx in frame_idxs:
                frame = self.frames[idx]
                use_blurred = self.corrupt_all or frame["name"] == self.corrupt_frame
                path = frame["blurred"] if use_blurred else frame["sharp"]
                bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(path)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.shape[:2] != (self.height, self.width):
                    raise ValueError(f"Unexpected image shape {rgb.shape} for {path}")
                imgs.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)
            out[DataField.IMAGE_RGB] = imgs
        if DataField.DEPTH in data_fields:
            depths = []
            for idx in frame_idxs:
                frame = self.frames[idx]
                raw = cv2.imread(str(frame["depth"]), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.ndim != 2 or raw.dtype != np.uint16:
                    raise ValueError(f"Expected uint16 metric depth PNG: {frame['depth']}")
                # RealX3D stores depth in millimeters; zero is invalid. Resize 4x scan depth to RGB grid.
                raw = cv2.resize(raw, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                depth = raw.astype(np.float32) / 1000.0
                depth[raw == 0] = 0.0
                depths.append(torch.from_numpy(depth))
            out[DataField.DEPTH] = depths
        if DataField.CAMERA_C2W_TRANSFORM in data_fields:
            out[DataField.CAMERA_C2W_TRANSFORM] = torch.stack(
                [torch.from_numpy(self.frames[idx]["c2w"].copy()) for idx in frame_idxs])
        if DataField.CAMERA_INTRINSICS in data_fields:
            out[DataField.CAMERA_INTRINSICS] = self._intrinsics.repeat(len(frame_idxs), 1)
        if DataField.CAMERA_MODEL in data_fields:
            out[DataField.CAMERA_MODEL] = torch.full(
                (len(frame_idxs),), CameraModel.PINHOLE.value, dtype=torch.uint8)
        return out
