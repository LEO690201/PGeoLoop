"""Build a DVLT batch from a calibrated, ordered ScanNet RGB-D window."""
import cv2
import numpy as np

from dvlt.common.constants import DataField as F
from dvlt.data.collate import default_collate_fn
from dvlt.data.datasets.multi_source import MultiSourceDataset


def make_batch(scan, window, width=504, patch=14):
    rgb = window["rgb"]
    _, h, w, _ = rgb.shape
    if width < patch or width % patch:
        raise ValueError("Expected width divisible by patch size")
    height = max(patch, round(h * width / w / patch) * patch)
    sx, sy = width / w, height / h
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2],
                       [0, 0, 1]], dtype=np.float32)
    K = resize @ window["intrinsics"]
    y, x = np.indices((height, width), dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), -1) @ np.linalg.inv(K).T
    depths, masks, worlds = [], [], []
    for depth, pose in zip(window["depth_m"], window["camera_to_world"], strict=True):
        z = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        valid = np.isfinite(z) & (z > 0)
        world = (rays * z[..., None]) @ pose[:3, :3].T + pose[:3, 3]
        world[~valid] = 0
        depths.append(z)
        masks.append(valid)
        worlds.append(world)
    raw = {F.SEQ_NAME: scan, F.METRIC_SCALE: True, F.IDS: window["frame_ids"],
           F.IMAGES: [cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) for image in rgb],
           F.DEPTHS: depths, F.POINT_MASKS: masks, F.WORLD_POINTS: worlds,
           F.INTRINSICS: [K] * len(rgb), F.EXTRINSICS_C2W: list(window["camera_to_world"])}
    wrapper = MultiSourceDataset({}, normalize_scene=False)
    return default_collate_fn([wrapper._build_sample(raw)])
