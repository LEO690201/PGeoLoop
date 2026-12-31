"""Read selected ScanNet++ iPhone RGB-D frames without copying the shared dataset."""
from __future__ import annotations
import ctypes
import ctypes.util
import json
import os
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("PGEOL_SCANNETPP_ROOT", "data/scannetpp"))
H, W = 192, 256


def depth_offsets(path: Path) -> list[tuple[int, int]]:
    offsets = []
    total = path.stat().st_size
    with path.open('rb') as f:
        while f.tell() < total:
            header = f.read(4)
            if len(header) != 4:
                raise ValueError('truncated depth header')
            size = struct.unpack('<I', header)[0]
            start = f.tell()
            if not 100 <= size <= 1000000 or start + size > total:
                raise ValueError(f'invalid depth block at {start}')
            offsets.append((start, size))
            f.seek(size, 1)
        final_offset = f.tell()
    if final_offset != total:
        raise ValueError('depth index did not reach end')
    return offsets


def decode_depth(block: bytes) -> np.ndarray:
    try:
        raw = zlib.decompress(block, wbits=-zlib.MAX_WBITS)
        if len(raw) != H * W * 4:
            raise ValueError('wrong zlib depth size')
        depth = np.frombuffer(raw, dtype='<f4').reshape(H, W).copy()
    except (zlib.error, ValueError):
        libpath = ctypes.util.find_library('lz4')
        if libpath is None:
            raise RuntimeError('LZ4 system library absent')
        lib = ctypes.CDLL(libpath)
        lib.LZ4_decompress_safe.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.LZ4_decompress_safe.restype = ctypes.c_int
        dst = ctypes.create_string_buffer(H * W * 2)
        n = lib.LZ4_decompress_safe(block, dst, len(block), len(dst))
        if n != len(dst):
            raise ValueError(f'LZ4 depth bytes {n}')
        depth = np.frombuffer(dst, dtype='<u2').reshape(H, W).astype(np.float32) / 1000
    return depth


def read_window(scene_id: str, frame_ids, offsets=None):
    scene = ROOT / scene_id / 'iphone'
    metadata = json.loads((scene / 'pose_intrinsic_imu.json').read_text())
    depth_path = scene / 'depth.bin'
    offsets = depth_offsets(depth_path) if offsets is None else offsets
    ids = [int(i) for i in frame_ids]
    cap = cv2.VideoCapture(str(scene / 'rgb.mkv'))
    if not cap.isOpened():
        raise RuntimeError('RGB video unavailable')
    rgb, depth, poses, intrinsics = [], [], [], []
    try:
        with depth_path.open('rb') as f:
            for i in ids:
                if i < 0 or i >= len(offsets):
                    raise IndexError('depth frame absent')
                record = metadata[f'frame_{i:06d}']
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f'RGB frame {i} unavailable')
                cap_at = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) - 1
                if cap_at != i:
                    raise RuntimeError(f'RGB seek landed at {cap_at}, expected {i}')
                start, size = offsets[i]
                f.seek(start)
                block = f.read(size)
                if len(block) != size:
                    raise RuntimeError('depth block truncated')
                rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                depth.append(decode_depth(block))
                poses.append(np.asarray(record['aligned_pose'], dtype=np.float32))
                intrinsics.append(np.asarray(record['intrinsic'], dtype=np.float32))
    finally:
        cap.release()
    images = np.stack(rgb)
    depths = np.stack(depth)
    poses = np.stack(poses)
    K = np.stack(intrinsics)
    if images.shape[0] != len(ids) or depths.shape != (len(ids), H, W) or poses.shape != (len(ids), 4, 4) or K.shape != (len(ids), 3, 3):
        raise RuntimeError('window shape mismatch')
    return {'rgb': images, 'depth_m': depths, 'camera_to_world': poses,
            'intrinsics': K, 'frame_ids': np.asarray(ids, dtype=np.int64)}
