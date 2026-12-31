# Reproduction inputs

The public code is complete for inference given an authorized PGeoLoop bundle. Reproducing training additionally requires the two official datasets, their access permissions, and a ScanNet v2 archive index. No model weights or dataset bytes are included.

`PGEOL_SCANNET_INDEX/train_val.json` must have a `sensors` mapping from scan ID to a record containing at least `split` (`train` or `val`), `offset`, and `size`, plus `starts` and `shards` describing concatenated archive members. `calibrations.json` maps each scan to a record containing `frames`. Each `frames/<scan>.npz` contains `offsets` (absolute frame byte offsets) and `camera_to_world` (per-frame 4×4 poses). These fields are read by `SensorReader` and `scannet_window_ids`; the index must correspond exactly to the archive shards in `PGEOL_SCANNET_RAW`.

The bundled `official_train.txt` and `nvs_sem_val_1226.txt` contain ScanNet++ scene IDs, not images. `prepare` validates disjointness, excludes unreadable or implausible camera trajectories, reserves 32 development scenes, and writes `outputs/strict/phone.json` and `scan.json`. The ScanNet v2 index must contain 1,201 official training scans and 312 official validation scans. The preparation script reserves all scans of 32 training rooms for development, leaving 1,137 training scans.

Training first runs 1,200 warm-up updates for each branch and seed on ScanNet v2. It then alternates ScanNet v2 and ScanNet++ for 9,000 updates per branch, evaluates checkpoints every 1,000 steps, and selects the joint model by equal-weight mean development H5 over datasets and seeds. The final evaluation uses two ScanNet++ validation windows per scene and all official ScanNet v2 validation scans. Each GPU task checks its GPU model name; keep all tasks on the same GPU model for comparable results.

The full run is expensive and has not been executed from this standalone release package. The source files were extracted from the experiment code and checked statically; this release deliberately contains no pretrained or fine-tuned checkpoint.
