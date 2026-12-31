# PGeoLoop

**Progressive Geometric Refinement in Loop Transformers**  
Guangli Hu*, Yayun Xiao*, Duo Liu (* equal contribution)

PGeoLoop extends [DéjàView](https://github.com/nv-tlabs/dvlt) for feed-forward multi-view 3D reconstruction. Early Geometric Adaptation (EGA) schedules Cross-View Geometric Aggregation (CGA) on register queries and patch values in the first loop steps. Fine-Grained Geometric Readout (FGR) uses the terminal state to retrieve subpatch evidence across views for depth decoding. The released DéjàView backbone remains frozen.

> **Weights:** This repository contains source code only. PGeoLoop adapter checkpoints are **not released yet**. Inference requires a checkpoint obtained separately from the authors or reproduced by training. The DéjàView backbone weights must be obtained under their own [NVIDIA non-commercial research/evaluation license](LICENSES/NVIDIA-LICENSE.txt).

## Quick start

Linux, Python 3.11, CUDA, and an NVIDIA GPU are required for model execution. The reported experiments used **NVIDIA A100-SXM4-80GB** GPUs. No dataset or checkpoint is included.

```bash
bash setup.sh
```

The single command creates `.venv`, installs the package and verifies imports. To infer from exactly 12 RGB images in capture order after obtaining an authorized PGeoLoop checkpoint:

```bash
PGEOL_IMAGES=/path/to/12_rgb_images \
PGEOL_ADAPTER=/path/to/joint9000_seed43.pt \
PGEOL_BASE_MODEL=/path/to/authorized_dejaview \
PGEOL_STEPS=16 bash run.sh infer
```

`PGEOL_BASE_MODEL` may be omitted to load the authorized `nvidia/dvlt` checkpoint from Hugging Face. The output is `outputs/prediction.npz` with predicted `depth`, `rays`, `world_points`, and confidence maps on a 504×378 grid. The 12 filenames are sorted lexicographically; name them in capture order. Supported inference budgets are 12, 14 and 16 steps. The initial three steps use CGA; FGR reads the final state.

## Reproduce training and evaluation

This path uses the paper's **joint** ScanNet++ iPhone and ScanNet v2 protocol. Both official datasets must be downloaded under their own terms. Dataset bytes and the DéjàView backbone are not distributed here. The following paths are supplied through environment variables rather than hard-coded server locations:

| Variable | Expected content |
| --- | --- |
| `PGEOL_SCANNETPP_ROOT` | ScanNet++ scene directories, each containing `iphone/rgb.mkv`, `iphone/depth.bin`, and `iphone/pose_intrinsic_imu.json` |
| `PGEOL_SCANNET_RAW` | ScanNet v2 indexed archive shards referenced by the JSON index |
| `PGEOL_SCANNET_INDEX` | `train_val.json`, `calibrations.json`, and `frames/<scan>.npz` index files for the archive |
| `PGEOL_BASE_MODEL` | Authorized local DéjàView checkpoint directory; omit only if authorized Hub access is configured |
| `PGEOL_GPU_NAME` | Expected GPU name; defaults to `NVIDIA A100-SXM4-80GB` |

The ScanNet index format is the indexed `.sens` archive format used by the experiment; the index is **not** shipped and must be prepared before training. [`docs/REPRODUCE.md`](docs/REPRODUCE.md) describes the expected JSON and NPZ fields. With the datasets and index ready, run:

```bash
export PGEOL_SCANNETPP_ROOT=/path/to/scannetpp/data
export PGEOL_SCANNET_RAW=/path/to/scannet_v2/raw
export PGEOL_SCANNET_INDEX=/path/to/scannetv2_index
export PGEOL_BASE_MODEL=/path/to/authorized_dejaview
bash run.sh prepare
bash run.sh train
```

`run.sh prepare` audits the official scene lists and initializes two seeds. `run.sh train` performs branch warm-up, joint training, development checkpoint selection, and final evaluation. It runs the four seed/branch tasks sequentially on one GPU so the command works without Slurm; the same tasks can be launched independently on matching GPUs. Training outputs go to `outputs/strict/`. The final adapter bundles are `joint<selected_updates>_seed43.pt` and `joint<selected_updates>_seed2026.pt`.

## Repository map

- `src/dvlt/`: DéjàView source fork and our loop/decoder integration. PGeoLoop's core is in `model/dvlt/pvgt_reconstruction.py`, `pvgt_loop_cells.py`, `pvgt_cell_transport.py`, and the attention integration.
- `scripts/infer.py`: RGB inference entry point.
- `scripts/strict_*.py`: exact split, warm-up, joint training, checkpoint selection, and evaluation pipeline used for the paper.
- `scripts/geometry_eval.py`: aligned point, boundary and pose metrics.
- `scripts/data/`: ScanNet++ and ScanNet v2 RGB-D readers.
- `data/manifests/`: official scene ID lists used by the split script.
- `docs/TECHNICAL.md`: architecture, optimization, and metric definitions.

## License and attribution

The DéjàView source fork retains its Apache-2.0 license and upstream copyright notices; see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Its pretrained checkpoint has separate NVIDIA terms and is not included. Dataset licenses apply separately. Please cite DéjàView and PGeoLoop when using the method.
