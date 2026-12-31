"""Shared imports and deterministic sequence sampling for reproduction scripts."""
from __future__ import annotations
import os, json, hashlib, random
from pathlib import Path
import numpy as np
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from dvlt.config.cli import cli
from dvlt.common.constants import DataField, PredictionField
from dvlt.model.dvlt.pvgt_reconstruction import install, terminal_inference
from patch_register import PatchRegister
from data.scannetpp_iphone_stream import read_window
from data.scannetpp_dvlt_batch import make_batch
from pvgt_scannet_data import build_scannet, SensorReader, scannet_window_ids
from train_utils import add_rays, make_input, move
import geometry_eval as g

T = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
S = (43, 2026)[T % 2]
W = 1 + T // 2

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def scan_window(sampler, scan, index=None):
    rng = None if index is None else random.Random(S * 10000000 + index)
    ids = scannet_window_ids(sampler, scan, rng)
    with np.load(sampler["cache"] / "frames" / (scan + ".npz")) as z:
        w = SensorReader(sampler["raw"], sampler["index"], scan).multiview(ids, offsets=z["offsets"])
    w["intrinsics"] = np.repeat(w["intrinsics"][None], 12, axis=0)
    return w
