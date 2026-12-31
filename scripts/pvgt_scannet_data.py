"""Official-split ScanNet windows for the recurrent PVGT experiment."""
import json
import os
import random
from pathlib import Path

import numpy as np

from data.scannet_dvlt_batch import make_batch
from data.scannet_v2_sensor import SensorReader


class ScanWindows:
    def __init__(self, scans, sampler):
        self.scans = scans
        self.sampler = sampler

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return read_window(self.sampler, self.scans[index], None)


def scannet_window_ids(sampler, scan, rng):
    with np.load(sampler["cache"] / "frames" / (scan + ".npz")) as cached:
        valid = np.flatnonzero(np.isfinite(cached["camera_to_world"]).all(axis=(1, 2)))
        n = sampler["view_count"]
        if sampler.get("window_style") == "stratified_full_scan_12":
            if n != 12:
                raise ValueError("stratified full-scan protocol requires 12 views")
            segments = [part for part in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
                        if len(part) >= n]
            if not segments:
                raise ValueError(f"{scan} has no continuously tracked {n}-view segment")
            segment = max(segments, key=len)
            boundaries = np.linspace(0, len(segment), n + 1, dtype=np.int64)
            ids = [segment[(int(a) + int(b) - 1) // 2] if rng is None
                   else segment[rng.randrange(int(a), int(b))]
                   for a, b in zip(boundaries[:-1], boundaries[1:])]
            return np.asarray(ids, dtype=np.int64)
        if len(valid) < n:
            raise ValueError(f"{scan} has only {len(valid)} tracked frames")
        # Keep each RGB-D window within one continuously tracked segment.
        segments = [segment for segment in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
                    if len(segment) >= n]
        if not segments:
            raise ValueError(f"{scan} has no continuously tracked {n}-frame window")
        strides = [min(10, (len(segment) - 1) // (n - 1)) for segment in segments]
        starts = [len(segment) - stride * (n - 1) for segment, stride in zip(segments, strides)]
        total = sum(starts)
        position = total // 2 if rng is None else rng.randrange(total)
        for segment, stride, count in zip(segments, strides, starts):
            if position < count:
                ids = segment[position + stride * np.arange(n)]
                break
            position -= count
    return ids


def read_window(sampler, scan, rng):
    ids = scannet_window_ids(sampler, scan, rng)
    with np.load(sampler["cache"] / "frames" / (scan + ".npz")) as cached:
        reader = SensorReader(sampler["raw"], sampler["index"], scan)
        window = reader.multiview(ids, offsets=cached["offsets"])
    return {"scene": scan.split("_")[0], "sequence": scan,
            "batch": make_batch(scan, window, sampler["width"], sampler["patch"])}


def build_scannet(config, views, seed):
    raw = Path(os.environ["PGEOL_SCANNET_RAW"])
    cache = Path(os.environ["PGEOL_SCANNET_INDEX"])
    index = json.loads((cache / "train_val.json").read_text())
    groups = {s: sorted(k for k, v in index["sensors"].items() if v["split"] == s)
              for s in ("train", "val")}
    study = os.environ.get("PVGT_CELL_SCANNET_STUDY", "").strip()
    if study:
        if study not in {"same_room_32", "same_room_32_extra", "same_room_32_expanded", "same_room_32_replication", "same_room_32_confirm"}:
            raise ValueError(f"Unsupported ScanNet study: {study}")
        split = Path("data/manifests/scannet_same_room")
        fit_file = ("fit_expanded_192.txt" if study == "same_room_32_expanded" else
                    "replication_fit_64.txt" if study == "same_room_32_replication" else
                    "confirm_fit_64.txt" if study == "same_room_32_confirm" else "fit_64.txt")
        fit = (split / fit_file).read_text().splitlines()
        val_file = ("dev_32.txt" if study == "same_room_32" else
                    "replication_val_32.txt" if study == "same_room_32_replication" else
                    "confirm_val_32.txt" if study == "same_room_32_confirm" else "extra_32.txt")
        heldout = (split / val_file).read_text().splitlines()
        if len(fit) != (192 if study == "same_room_32_expanded" else 64) or len(heldout) != 32 or set(fit) & set(heldout):
            raise ValueError("Invalid same-room study scan lists")
        if not set(fit + heldout) <= set(groups["train"]):
            raise ValueError("Same-room study contains scans outside official train")
        groups = {"train": sorted(fit), "val": sorted(heldout)}
    calibration = json.loads((cache / "calibrations.json").read_text())
    expected = (192, 32) if study == "same_room_32_expanded" else ((64, 32) if study else (1201, 312))
    if (len(groups["train"]), len(groups["val"])) != expected:
        raise ValueError("Incomplete ScanNet split")
    if not study and {s.split("_")[0] for s in groups["train"]} & {s.split("_")[0] for s in groups["val"]}:
        raise ValueError("Physical scene overlap in ScanNet split")
    manifest = [{"scene": s.split("_")[0], "sequence": s, "frame_count": calibration[s]["frames"]}
                for s in groups["train"]]
    window_style = os.environ.get("PVGT_CELL_SCANNET_WINDOW_STYLE", "local_stride10")
    if window_style not in {"local_stride10", "stratified_full_scan_12"}:
        raise ValueError(f"Unknown ScanNet window style: {window_style}")
    sampling = ("one random frame in each of 12 equal chronological bins of the longest continuously tracked segment"
                if window_style == "stratified_full_scan_12" else
                "one window per scan per shuffled epoch, stride up to 10 within a continuously tracked segment")
    sampler = dict(dataset="ScanNetV2", choices=groups["train"], view_count=views,
                   manifest=manifest, total_frames=sum(r["frame_count"] for r in manifest),
                   window_style=window_style, sampling=sampling,
                   width=int(config.data.image_size), patch=int(config.data.patch_size),
                   raw=raw, cache=cache, index=index, seed=seed)
    return sampler, manifest, ScanWindows(groups["val"], sampler)


def scannet_choice(sampler, update):
    epoch, slot = divmod(update, len(sampler["choices"]))
    if sampler.get("epoch") != epoch:
        sampler["order"] = sampler["choices"].copy()
        random.Random(sampler["seed"] + epoch).shuffle(sampler["order"])
        sampler["epoch"] = epoch
    return sampler["order"][slot], random.Random((sampler["seed"] << 32) + update)


def sample_scannet(sampler, update):
    scan, generator = scannet_choice(sampler, update)
    return read_window(sampler, scan, generator)
