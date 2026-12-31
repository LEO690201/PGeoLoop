"""Build a DVLT batch from aligned ScanNet++ iPhone RGB-D frames."""
import cv2
import numpy as np
from dvlt.common.constants import DataField as F
from dvlt.data.collate import default_collate_fn
from dvlt.data.datasets.multi_source import MultiSourceDataset


def make_batch(scene, window, width=504, patch=14):
    rgb = window['rgb']
    S, h, w, _ = rgb.shape
    if width < patch or width % patch:
        raise ValueError('width/patch layout')
    height = max(patch, round(h * width / w / patch) * patch)
    sx, sy = width / w, height / h
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], dtype=np.float32)
    depth_maps, masks, worlds, intrinsics = [], [], [], []
    y, x = np.indices((height, width), dtype=np.float32)
    grid = np.stack((x, y, np.ones_like(x)), -1)
    for depth, pose, native_K in zip(window['depth_m'], window['camera_to_world'], window['intrinsics'], strict=True):
        K = resize @ native_K
        rays = grid @ np.linalg.inv(K).T
        z = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        valid = np.isfinite(z) & (z > .05) & (z < 20)
        world = (rays * z[..., None]) @ pose[:3, :3].T + pose[:3, 3]
        world[~valid] = 0
        depth_maps.append(z)
        masks.append(valid)
        worlds.append(world)
        intrinsics.append(K)
    raw = {F.SEQ_NAME: scene, F.METRIC_SCALE: True, F.IDS: window['frame_ids'],
           F.IMAGES: [cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA) for im in rgb],
           F.DEPTHS: depth_maps, F.POINT_MASKS: masks, F.WORLD_POINTS: worlds,
           F.INTRINSICS: intrinsics, F.EXTRINSICS_C2W: list(window['camera_to_world'])}
    wrapper = MultiSourceDataset({}, normalize_scene=False)
    return default_collate_fn([wrapper._build_sample(raw)])
