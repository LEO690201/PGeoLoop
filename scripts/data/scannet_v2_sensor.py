"""Read ScanNet RGB-D frames directly from indexed shared archive shards."""
from contextlib import ExitStack, contextmanager
import bisect
import os
import io
import struct
import zlib

import numpy as np
from PIL import Image


class SensorReader:
    def __init__(self, root, index, scan):
        member = index["sensors"][scan]
        self.root = root
        self.starts = index["starts"]
        self.shards = index["shards"]
        self.position = member["offset"]
        self.end = self.position + member["size"]
        if self.unpack("I")[0] != 4:
            raise ValueError("Expected ScanNet sensor format v4")
        self.sensor_name = self.read(self.unpack("Q")[0]).decode()
        self.color_K, self.color_extrinsic, self.depth_K, self.depth_extrinsic = (
            self.matrix() for _ in range(4)
        )
        self.compressions = self.unpack("ii")
        self.color_width, self.color_height, self.depth_width, self.depth_height = self.unpack("4I")
        self.depth_shift, self.frame_count = self.unpack("fQ")
        self.frames_offset = self.position
        if self.compressions != (2, 1) or self.depth_shift <= 0:
            raise ValueError("Expected JPEG color and zlib depth with a positive depth scale")

    def read(self, size):
        if self.position + size > self.end:
            raise EOFError("Sensor record exceeds archive member")
        pieces = []
        while size:
            i = bisect.bisect_right(self.starts, self.position) - 1
            length = min(size, self.starts[i + 1] - self.position)
            if getattr(self, "_streams", None) is not None:
                if i not in self._streams:
                    self._streams[i] = self._stack.enter_context(
                        (self.root / self.shards[i]).open("rb", buffering=0))
                chunk = os.pread(self._streams[i].fileno(), length, self.position - self.starts[i])
            else:
                with (self.root / self.shards[i]).open("rb") as stream:
                    stream.seek(self.position - self.starts[i])
                    chunk = stream.read(length)
            if len(chunk) != length:
                raise EOFError(self.shards[i])
            pieces.append(chunk)
            self.position += length
            size -= length
        return b"".join(pieces)

    def unpack(self, fmt):
        record = struct.Struct("<" + fmt)
        return record.unpack(self.read(record.size))

    def matrix(self):
        return np.frombuffer(self.read(64), dtype="<f4").reshape(4, 4)

    @contextmanager
    def _open_shards(self):
        with ExitStack() as stack:
            self._streams = {}
            self._stack = stack
            try:
                yield
            finally:
                self._streams = None
                self._stack = None

    def build_frame_index(self):
        """Collect absolute archive offsets and poses without loading pixel payloads."""
        self.position = self.frames_offset
        with self._open_shards():
            return self._index_headers()

    def _index_headers(self):
        offsets = np.empty(self.frame_count, dtype=np.int64)
        poses = np.empty((self.frame_count, 4, 4), dtype=np.float32)
        for i in range(self.frame_count):
            offsets[i] = self.position
            header = self.read(96)
            poses[i] = np.frombuffer(header, dtype="<f4", count=16).reshape(4, 4)
            color_size, depth_size = struct.unpack_from("<2Q", header, 80)
            self.position += color_size + depth_size
            if self.position > self.end:
                raise EOFError("Frame payload outside indexed sensor member")
        # Sensor members may carry additional records after the declared RGB-D frames.
        self.trailing_bytes = self.end - self.position
        return offsets, poses

    def frames(self, frame_ids=None, offsets=None):
        selected = None if frame_ids is None else set(frame_ids)
        if selected is not None and any(i < 0 or i >= self.frame_count for i in selected):
            raise IndexError("Requested frame outside scan")
        self.position = self.frames_offset
        last = self.frame_count - 1 if selected is None else max(selected, default=-1)
        frame_order = range(last + 1)
        if offsets is not None:
            if len(offsets) != self.frame_count or offsets[0] != self.frames_offset:
                raise ValueError("Index does not match scan")
            frame_order = frame_order if selected is None else sorted(selected)
        for frame_id in frame_order:
            if offsets is not None:
                self.position = int(offsets[frame_id])
                if not self.frames_offset <= self.position < self.end:
                    raise ValueError("Frame offset outside scan")
            header = self.read(96)
            pose = np.frombuffer(header, dtype="<f4", count=16).reshape(4, 4)
            color_time, depth_time, color_size, depth_size = struct.unpack_from("<4Q", header, 64)
            if (selected is not None and frame_id not in selected) or not np.isfinite(pose).all():
                self.position += color_size + depth_size
                if self.position > self.end:
                    raise EOFError("Invalid frame length")
                continue
            with Image.open(io.BytesIO(self.read(color_size))) as image:
                if image.size != (self.color_width, self.color_height):
                    raise ValueError("Color calibration size mismatch")
                color = np.asarray(image.convert("RGB"))
            raw = np.frombuffer(zlib.decompress(self.read(depth_size)), dtype="<u2")
            depth = raw.reshape(self.depth_height, self.depth_width).astype(np.float32) / self.depth_shift
            yield frame_id, color_time, depth_time, pose, color, depth

    def color_on_depth_grid(self, rgb):
        """Sample RGB at depth-camera pixel centers for co-located calibrated cameras."""
        from scipy.ndimage import map_coordinates

        if not (np.allclose(self.color_extrinsic, np.eye(4), atol=1e-6)
                and np.allclose(self.depth_extrinsic, np.eye(4), atol=1e-6)):
            raise ValueError("This reader requires identity color and depth extrinsics")
        if rgb.shape != (self.color_height, self.color_width, 3):
            raise ValueError("Unexpected native RGB dimensions")
        if not hasattr(self, "_rgb_coordinates"):
            y, x = np.indices((self.depth_height, self.depth_width), dtype=np.float64)
            pixels = np.stack((x.ravel(), y.ravel(), np.ones(x.size)))
            rays = np.linalg.solve(self.depth_K[:3, :3], pixels)
            projected = self.color_K[:3, :3] @ rays
            u, v = (projected[:2] / projected[2]).reshape(2, *x.shape)
            self._rgb_coordinates = np.stack((v, u))
            self._rgb_valid = ((u >= 0) & (u <= self.color_width - 1)
                               & (v >= 0) & (v <= self.color_height - 1))
        color = np.stack([map_coordinates(channel, self._rgb_coordinates, order=1,
                                          mode="constant", cval=0, prefilter=False)
                          for channel in rgb.transpose(2, 0, 1)], axis=-1)
        return color, self._rgb_valid

    def multiview(self, frame_ids, offsets=None):
        """Return a synchronized RGB-D sequence on the native depth-camera grid."""
        ids = tuple(frame_ids)
        if not ids or list(ids) != sorted(set(ids)):
            raise ValueError("Expected distinct frame indices in increasing order")
        colors, depths, poses, times = [], [], [], []
        with self._open_shards():
            for i, tc, td, pose, rgb, depth in self.frames(ids, offsets):
                aligned, valid = self.color_on_depth_grid(rgb)
                colors.append(aligned)
                depths.append(np.where(valid, depth, 0))
                poses.append(pose)
                times.append((tc, td))
        if len(poses) != len(ids):
            raise ValueError("Requested window includes a frame without a finite pose")
        return dict(frame_ids=np.asarray(ids), rgb=np.stack(colors), depth_m=np.stack(depths),
                    camera_to_world=np.stack(poses), intrinsics=self.depth_K[:3, :3].copy(),
                    timestamps=np.asarray(times, dtype=np.uint64))
