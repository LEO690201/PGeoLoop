# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Déjà View Looping Transformer (DVLT).

A recurrent transformer that loops shared attention blocks with discrete
depth indexing:

  z_0 = DINOv2 patch features
  for k in active_steps: z = block(z, k)
  z_final → decoder heads → rays, depth, camera poses

Each step k has a learned embedding. Training uses N_max steps with
stochastic depth (randomly dropping to N_min), so the model learns to
produce valid outputs from any step count in [N_min, N_max]. At
inference, the model runs a fixed number of steps (``inference_steps``
when ``k_sampling="linspace"``, otherwise ``num_steps``).

:class:`LoopedAABlock` alternates intra-frame attention (over the per-frame
tokens) with inter-frame ("global") attention over the flattened sequence,
applied recurrently with shared weights and step-conditioned depth scaling.
"""

import logging
import math
import os
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin
from torch import Tensor, nn

from dvlt.common.amp import force_fp32
from dvlt.common.constants import DataField, PredictionField
from dvlt.common.geometry import depth_to_world_coords_points
from dvlt.common.rays import compute_world_rays, rays_to_pose
from dvlt.config.schema import LossConfig
from dvlt.model.base import Model, Module
from dvlt.model_components import (
    CameraLoss,
    DepthLoss,
    MultiTaskLoss,
    PointLoss,
    PositionGetter,
    RayLoss,
    RotaryPositionEmbedding2D,
    activate_head,
    vit_base,
    vit_giant2,
    vit_large,
    vit_small,
)
from dvlt.struct.util import extri_intri_to_cameras

from .blocks import LoopedAABlock
from .heads import DecoderHead, SimpleCameraHead


logger = logging.getLogger(__name__)


# ==================== Constants & helpers (formerly in diffnrm/model_pi3.py and diffnrm/decoder.py) ====================

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

_PATCH_EMBED_URLS = {
    "dinov2_vitl14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2_vitb14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vits14_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
    "dinov2_vitg2_reg": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_reg4_pretrain.pth",
}

_PATCH_EMBED_BUILDERS = {
    "dinov2_vitl14_reg": vit_large,
    "dinov2_vitb14_reg": vit_base,
    "dinov2_vits14_reg": vit_small,
    "dinov2_vitg2_reg": vit_giant2,
}


def _slice_expand_flatten(token: Tensor, B: int, S: int) -> Tensor:
    """Expand a (1, 2, X, C) token for B batches and S sequences.

    Index 0 is used for the first frame, index 1 for the remaining S-1 frames.
    """
    first = token[:, 0:1].expand(B, 1, -1, -1)
    rest = token[:, 1:2].expand(B, S - 1, -1, -1)
    return torch.cat([first, rest], dim=1).reshape(B * S, *token.shape[2:])


# ==================== Model ====================


class DVLTModel(
    Model,
    PyTorchModelHubMixin,
    library_name="dvlt",
    repo_url="https://research.nvidia.com/labs/dvl/projects/dvlt/",
    paper_url="https://arxiv.org/abs/2605.30215",
    docs_url="https://research.nvidia.com/labs/dvl/projects/dvlt/",
    pipeline_tag="image-to-3d",
    license="other",
    license_name="nvidia-internal-scientific-research-and-development-model-license",
    license_link="https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-internal-scientific-research-and-development-model-license/",
    tags=[
        "3d-reconstruction",
        "depth-estimation",
        "camera-pose",
        "pointmap",
        "looped-transformer",
    ],
):
    """Déjà View Looping Transformer with block-recurrent attention.

    Training: N_max fixed steps with stochastic depth dropping to N_min.
    Inference: fixed step count (``inference_steps`` or ``num_steps``).
    """

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 768,
        num_steps: int = 16,
        min_steps: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 4,
        patch_embed: str = "dinov2_vitb14_reg",
        load_patch_embed_weights: bool = True,
        decoder_depth: int = 2,
        decoder_embed_dim: int = 384,
        decoder_num_heads: int = 6,
        gradient_checkpointing_config: Optional[Dict[str, Any]] = None,
        camera_head: bool = True,
        drop_path: float = 0.1,
        stochastic_depth: float = 0.3,
        stochastic_depth_mode: str = "random",
        sync_stochastic_depth: bool = True,
        recurrence_mode: str = "gated",
        time_conditioning: str = "interval",
        k_sampling: Optional[str] = "linspace",
        k_sampler_beta_a: int = 2,
        k_sampler_beta_b: int = 1,
        inference_steps: Optional[int] = None,
        inference_time_grid_power: float = 1.0,
        readout_step: Optional[int] = None,
        ray_readout_alpha: float = 0.0,
        depth_readout_alpha: float = 0.0,
        depth_readout_norm_match: bool = False,
        depth_readout_adaptive_gamma: float = 0.0,
        global_kv_ratio: float = 1.0,
        global_kv_selection: str = "uniform",
        global_kv_prune_fraction: float = 1.0,
        global_kv_rgb_variance_threshold: float = 0.0,
        global_kv_redundancy_threshold: float = 0.0,
        global_kv_redundancy_invert: bool = False,
        global_kv_crossview_weight: float = 1.0,
        coarse_grid_steps: Optional[Any] = None,
        global_kv_pool_steps: Optional[Any] = None,
        global_kv_pool_size: int = 2,
        branch_cache_branch: Optional[str] = None,
        branch_cache_start_step: Optional[int] = None,
        branch_cache_end_step: Optional[int] = None,
        branch_cache_calibration_dir: Optional[str] = None,
        branch_cache_correction_path: Optional[str] = None,
        token_cache_ratio: Optional[float] = None,
        token_gate_mode: str = "none",
        decoder_head_type: str = "linear",
        depth_head_type: Optional[str] = "conv",
        depth_decoder_depth: Optional[int] = None,
        depth_decoder_embed_dim: Optional[int] = None,
        depth_decoder_num_heads: Optional[int] = None,
        decoder_init_values: Optional[float] = None,
        decode_chunk_size: Optional[int] = 128,
    ):
        """
        Args:
            num_steps: Number of discrete steps. Training budget.
            min_steps: Minimum steps to always execute during training (lower bound
                for stochastic depth).
            stochastic_depth: Fraction of steps to drop during training.
            stochastic_depth_mode: "random" or "prefix".
            sync_stochastic_depth: If True, all DDP ranks execute the same number of steps.
            recurrence_mode: Controls gating structure.
                "gated"          — s_attn + s_mlp + s_out (multiplicative state gating)
                "no_sout"        — s_attn + s_mlp (residual-preserving, no state gating)
                "no_depthscale"  — shared blocks, no depth scaling (fixed-point iteration)
                "none"           — distinct block per step, no depth scaling
            time_conditioning: Controls depth embedding type (for gated / no_sout).
                "continuous" — sinusoidal embedding of t ∈ [0, 1] per step
                "interval"   — sinusoidal embeddings of (t_now, t_next) concatenated;
                    uses a global t mapping so the model sees both where it is and
                    where the next step lands. Requires k_sampling="linspace".
                Ignored for no_depthscale / none modes.
            k_sampling: Training t-grid strategy for continuous / interval modes.
                None — use stochastic-depth path (integer steps).
                "linspace" — variable-K uniform linspace grid on [0, 1]; K drawn per
                    batch from Beta(k_sampler_beta_a, k_sampler_beta_b) scaled to
                    [min_steps, num_steps].
            k_sampler_beta_a, k_sampler_beta_b: Positive-integer shape parameters of
                the Beta distribution used to sample K when k_sampling="linspace".
                E[K] = min_steps + a/(a+b) * (num_steps - min_steps).
            inference_steps: Number of steps at inference when k_sampling is set.
                Defaults to num_steps. May exceed num_steps for finer-grained inference.
            inference_time_grid_power: Positive exponent applied to the normalized inference
                grid; 1.0 keeps the released uniform linspace schedule.
            decoder_head_type: "linear" (per-patch linear + pixel_shuffle) or
                "conv" (Pi3X/MoGe progressive ConvTranspose2d upsample).
            depth_head_type: If set, overrides ``decoder_head_type`` for the depth
                decoder only. Same choices as ``decoder_head_type``.
            depth_decoder_depth: If set, overrides ``decoder_depth`` for the depth
                decoder only. Useful for widening only the depth path without
                breaking checkpoint loading for the other heads.
            depth_decoder_embed_dim: If set, overrides ``decoder_embed_dim`` for the
                depth decoder only.
            depth_decoder_num_heads: If set, overrides ``decoder_num_heads`` for the
                depth decoder only.
            decoder_init_values: LayerScale init for the ray and depth decoder
                transformer blocks. ``None`` or ``0`` disables LayerScale (Pi3X-style).
                Any positive value keeps LayerScale active; the exact magnitude only
                matters at init time and is overwritten when loading a checkpoint.
            decode_chunk_size: If set, the ray/depth decoders are run on slices of
                size ``decode_chunk_size`` along the ``B*S`` (flattened batch x
                frames) dimension and the outputs are concatenated. The decoders
                are fully per-frame (no cross-frame attention), so this is
                mathematically equivalent to a single pass but avoids cuDNN's
                32-bit indexing overflow on very large dense inputs.
        """
        super().__init__(gradient_checkpointing_config=gradient_checkpointing_config)
        assert stochastic_depth_mode in (
            "random",
            "prefix",
        ), f"stochastic_depth_mode must be 'random' or 'prefix', got '{stochastic_depth_mode}'"
        assert recurrence_mode in (
            "gated",
            "no_sout",
            "no_depthscale",
            "none",
        ), f"recurrence_mode must be gated/no_sout/no_depthscale/none, got '{recurrence_mode}'"
        assert time_conditioning in (
            "continuous",
            "interval",
        ), f"time_conditioning must be continuous/interval, got '{time_conditioning}'"
        assert k_sampling in (
            None,
            "linspace",
        ), f"k_sampling must be None or 'linspace', got '{k_sampling}'"
        # time_conditioning only feeds the depth-scaling module, which exists
        # solely for gated / no_sout. The interval embedding consumes a (t_now,
        # t_next) pair produced only by the linspace solver, so guard that
        # pairing — but skip it entirely when no depth scaling is built.
        if recurrence_mode in ("gated", "no_sout") and time_conditioning == "interval":
            assert k_sampling == "linspace", "time_conditioning='interval' requires k_sampling='linspace'"
        assert (
            isinstance(k_sampler_beta_a, int) and k_sampler_beta_a >= 1
        ), f"k_sampler_beta_a must be a positive int, got {k_sampler_beta_a}"
        assert (
            isinstance(k_sampler_beta_b, int) and k_sampler_beta_b >= 1
        ), f"k_sampler_beta_b must be a positive int, got {k_sampler_beta_b}"
        if inference_steps is not None:
            assert inference_steps > 0, f"inference_steps must be > 0, got {inference_steps}"
        if not (inference_time_grid_power > 0.0 and inference_time_grid_power < float("inf")):
            raise ValueError(
                f"inference_time_grid_power must be finite and positive, got {inference_time_grid_power}"
            )
        if inference_time_grid_power != 1.0 and k_sampling != "linspace":
            raise ValueError("inference_time_grid_power requires k_sampling='linspace'")
        assert decoder_head_type in (
            "linear",
            "conv",
        ), f"decoder_head_type must be 'linear' or 'conv', got '{decoder_head_type}'"
        if depth_head_type is not None:
            assert depth_head_type in (
                "linear",
                "conv",
            ), f"depth_head_type must be 'linear' or 'conv', got '{depth_head_type}'"

        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_steps = num_steps
        self.min_steps = min_steps
        self.has_camera_head = camera_head
        self.stochastic_depth = stochastic_depth
        self.stochastic_depth_mode = stochastic_depth_mode
        self.sync_stochastic_depth = sync_stochastic_depth
        self.recurrence_mode = recurrence_mode
        self.time_conditioning = time_conditioning
        self.k_sampling = k_sampling
        self.k_sampler_beta_a = k_sampler_beta_a
        self.k_sampler_beta_b = k_sampler_beta_b
        self.inference_steps = inference_steps if inference_steps is not None else num_steps
        if isinstance(coarse_grid_steps, int):
            coarse_grid_steps = (coarse_grid_steps,)
        self.coarse_grid_steps = tuple(sorted({int(step) for step in (coarse_grid_steps or ())}))
        if any(step < 0 or step >= self.inference_steps for step in self.coarse_grid_steps):
            raise ValueError(
                f"coarse_grid_steps must be within [0, {self.inference_steps}), got {self.coarse_grid_steps}"
            )
        if self.coarse_grid_steps and k_sampling != "linspace":
            raise ValueError("coarse_grid_steps currently requires k_sampling='linspace'")
        if isinstance(global_kv_pool_steps, int):
            global_kv_pool_steps = (global_kv_pool_steps,)
        self.global_kv_pool_steps = tuple(sorted({int(step) for step in (global_kv_pool_steps or ())}))
        if any(step < 0 or step >= self.inference_steps for step in self.global_kv_pool_steps):
            raise ValueError(
                f"global_kv_pool_steps must be within [0, {self.inference_steps}), got {self.global_kv_pool_steps}"
            )
        if self.global_kv_pool_steps and k_sampling != "linspace":
            raise ValueError("global_kv_pool_steps currently requires k_sampling='linspace'")
        self.global_kv_pool_size = int(global_kv_pool_size)
        if self.global_kv_pool_size not in (1, 2):
            raise ValueError("global_kv_pool_size must be 1 (identity) or 2")
        if set(self.coarse_grid_steps) & set(self.global_kv_pool_steps):
            raise ValueError("full-block coarse steps and Global K/V pool steps must be disjoint")
        self.inference_time_grid_power = float(inference_time_grid_power)
        # Optional runtime-only explicit grid for geometry-guided schedule screens.
        self.inference_time_grid_nodes = None
        # Runtime-only correction fitted from paired K12/K16 RGB hidden states.
        # Kept outside state_dict so released checkpoints remain strictly loadable.
        self._terminal_residual_correction = None
        self.readout_step = readout_step
        self.ray_readout_alpha = float(ray_readout_alpha)
        self.depth_readout_alpha = float(depth_readout_alpha)
        self.depth_readout_norm_match = bool(depth_readout_norm_match)
        self.depth_readout_adaptive_gamma = float(depth_readout_adaptive_gamma)
        if self.depth_readout_adaptive_gamma < 0:
            raise ValueError("depth_readout_adaptive_gamma must be >= 0")
        if self.depth_readout_adaptive_gamma > 0 and self.inference_steps < 3:
            raise ValueError("adaptive readout requires at least three inference steps")
        self.global_kv_ratio = float(global_kv_ratio)
        self.global_kv_selection = str(global_kv_selection)
        self.global_kv_prune_fraction = float(global_kv_prune_fraction)
        self.global_kv_rgb_variance_threshold = float(global_kv_rgb_variance_threshold)
        self.global_kv_redundancy_threshold = float(global_kv_redundancy_threshold)
        self.global_kv_redundancy_invert = bool(global_kv_redundancy_invert)
        self.global_kv_redundancy_last = None
        self.global_kv_crossview_weight = float(global_kv_crossview_weight)
        self.token_gate_mode = token_gate_mode
        if not 0.0 < self.global_kv_ratio <= 1.0:
            raise ValueError("global_kv_ratio must be in (0, 1]")
        if self.global_kv_selection not in ("uniform", "feature_variance", "feature_variance_multiview", "feature_variance_view_adaptive", "feature_variance_redundancy_gate"):
            raise ValueError("global_kv_selection must be uniform or feature_variance")
        if not 0.0 <= self.global_kv_prune_fraction <= 1.0:
            raise ValueError("global_kv_prune_fraction must be in [0, 1]")
        if self.global_kv_rgb_variance_threshold < 0.0:
            raise ValueError("global_kv_rgb_variance_threshold must be nonnegative")
        if not 0.0 <= self.global_kv_redundancy_threshold <= 1.0:
            raise ValueError("global_kv_redundancy_threshold must be in [0, 1]")
        if self.global_kv_crossview_weight < 0.0:
            raise ValueError("global_kv_crossview_weight must be nonnegative")
        if self.global_kv_pool_steps and (
            self.global_kv_ratio != 1.0
            or branch_cache_branch is not None
            or token_cache_ratio is not None
            or token_gate_mode != "none"
        ):
            raise ValueError("Global K/V pooling requires full, uncached global attention and no token gate")
        cache_branches = (None, "frame_attn", "global_attn", "frame_mlp", "global_mlp", "both_attn", "all_branches")
        if branch_cache_branch not in cache_branches:
            raise ValueError(f"Unsupported branch_cache_branch={branch_cache_branch}")
        if branch_cache_branch is not None and (branch_cache_start_step is None or branch_cache_end_step is None):
            raise ValueError("branch_cache_start_step and branch_cache_end_step are required for branch caching")
        if branch_cache_start_step is not None:
            if not 1 <= branch_cache_start_step <= branch_cache_end_step < self.inference_steps - 1:
                raise ValueError("branch cache range must be ordered and leave the final step uncached")
        self.branch_cache_branch = branch_cache_branch
        self.branch_cache_start_step = branch_cache_start_step
        self.branch_cache_end_step = branch_cache_end_step
        self.branch_cache_calibration_dir = branch_cache_calibration_dir
        self.branch_cache_correction_path = branch_cache_correction_path
        self._branch_cache_calibration_counter = 0
        if token_cache_ratio is not None and not 0.0 < token_cache_ratio <= 1.0:
            raise ValueError("token_cache_ratio must be in (0, 1]")
        self.token_cache_ratio = token_cache_ratio
        self.token_cache_selection_mode = os.environ.get("DVLT_TOKEN_CACHE_SELECTION", "delta")
        if self.token_cache_selection_mode not in {"delta", "confidence"}:
            raise ValueError(f"Unsupported DVLT_TOKEN_CACHE_SELECTION={self.token_cache_selection_mode}")
        if self.token_cache_selection_mode == "confidence" and not (
            self.branch_cache_branch == "global_attn" and self.token_cache_ratio is not None
        ):
            raise ValueError("confidence selection requires global_attn caching and token_cache_ratio")
        assert readout_step is not None or (ray_readout_alpha == 0 and depth_readout_alpha == 0), (
            "readout_step is required when a nonzero readout coefficient is used"
        )
        if readout_step is not None:
            assert 0 <= readout_step < self.inference_steps, (
                f"readout_step must be in [0, {self.inference_steps}), got {readout_step}"
            )
        if decode_chunk_size is not None:
            assert decode_chunk_size > 0, f"decode_chunk_size must be > 0, got {decode_chunk_size}"
        self.decode_chunk_size = decode_chunk_size

        self._gate_mode = recurrence_mode if recurrence_mode in ("gated", "no_sout") else "none"
        self._shared_blocks = recurrence_mode != "none"

        self._sd_rng = torch.Generator(device="cpu")

        if self._shared_blocks:
            self._block_ranges = [(0, num_steps)]
            self._min_steps_per_block = [min_steps]
        else:
            self._block_ranges = [(k, k + 1) for k in range(num_steps)]
            self._min_steps_per_block = [1] * num_steps

        # ==================== Patch Embedder ====================
        self._build_patch_embed(patch_embed, img_size, patch_size, num_register_tokens, load_patch_embed_weights)

        # ==================== Positional Encoding ====================
        self.rope = RotaryPositionEmbedding2D(frequency=100)
        self.position_getter = PositionGetter()

        # ==================== Special Tokens ====================
        self.num_register_tokens = num_register_tokens
        self.patch_start_idx = 1 + num_register_tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        nn.init.normal_(self.camera_token, std=1e-6)
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)

        # ==================== DINOv2 Feature Normalization ====================
        self.patch_embed_encoder.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

        # ==================== Recurrent AA Blocks ====================
        block_kw = dict(
            dim=embed_dim,
            num_heads=num_heads,
            ffn_ratio=mlp_ratio,
            qkv_bias=True,
            proj_bias=True,
            ffn_bias=True,
            init_values=0.01,
            qk_norm=True,
            rope=self.rope,
            drop_path=drop_path,
            gate_mode=self._gate_mode,
            time_mode=self.time_conditioning,
            token_gate_mode=token_gate_mode,
            num_special_tokens=1 + num_register_tokens,
        )
        if self._shared_blocks:
            self.recurrent_blocks = nn.ModuleList([LoopedAABlock(**block_kw) for _ in self._block_ranges])
        else:
            self.recurrent_blocks = nn.ModuleList([LoopedAABlock(**block_kw) for _ in range(num_steps)])
        cache_correction = None
        if branch_cache_correction_path:
            cache_correction = torch.load(branch_cache_correction_path, map_location="cpu", weights_only=True)
        for block in self.recurrent_blocks:
            block.cache_calibration_enabled = bool(branch_cache_calibration_dir)
            block.cache_correction = cache_correction

        # ==================== Decoder Heads ====================
        _decoder_kw = dict(
            in_dim=embed_dim,
            embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            patch_size=patch_size,
            rope=self.rope,
        )
        # ``decoder_init_values`` controls LayerScale for both ray and depth decoder
        # transformer blocks. ``None`` or ``0`` -> ``Identity`` (Pi3-style shallow-head
        # convention); any positive value keeps LayerScale active at that init.
        self.ray_decoder = DecoderHead(
            out_dim=6, head_type=decoder_head_type, init_values=decoder_init_values, **_decoder_kw
        )
        _depth_decoder_kw = {
            **_decoder_kw,
            "embed_dim": depth_decoder_embed_dim if depth_decoder_embed_dim is not None else decoder_embed_dim,
            "depth": depth_decoder_depth if depth_decoder_depth is not None else decoder_depth,
            "num_heads": depth_decoder_num_heads if depth_decoder_num_heads is not None else decoder_num_heads,
            "init_values": decoder_init_values,
        }
        self.depth_decoder = DecoderHead(out_dim=2, head_type=depth_head_type or decoder_head_type, **_depth_decoder_kw)
        self.camera_head = (
            SimpleCameraHead(in_dim=decoder_embed_dim, hidden_dim=decoder_embed_dim, pose_dim=9)
            if self.has_camera_head
            else None
        )

        # ==================== Normalization Constants ====================
        self.register_buffer("_resnet_mean", torch.FloatTensor(_RESNET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("_resnet_std", torch.FloatTensor(_RESNET_STD).view(1, 1, 3, 1, 1), persistent=False)

        self.gradient_checkpointing_config = gradient_checkpointing_config or {
            "use_reentrant": False,
            "modules": ["recurrent_blocks", "ray_decoder", "depth_decoder"],
        }

    # ==================== Helpers ====================

    def _build_patch_embed(self, patch_embed, img_size, patch_size, num_register_tokens, load_weights):
        self.patch_embed_encoder = _PATCH_EMBED_BUILDERS[patch_embed](
            img_size=518,
            patch_size=patch_size,
            num_register_tokens=num_register_tokens,
            interpolate_antialias=True,
            interpolate_offset=0.0,
            block_chunks=0,
            init_values=1.0,
        )
        if load_weights:
            self.patch_embed_encoder.load_state_dict(
                torch.hub.load_state_dict_from_url(_PATCH_EMBED_URLS[patch_embed], map_location="cpu"),
                strict=False,
            )
        if hasattr(self.patch_embed_encoder, "mask_token"):
            self.patch_embed_encoder.mask_token.requires_grad_(False)

    def _normalize_images(self, images: Tensor) -> Tensor:
        return (images - self._resnet_mean) / self._resnet_std

    def _encode_images(self, images: Tensor) -> Tensor:
        B, S, C, H, W = images.shape
        images = self._normalize_images(images).view(B * S, C, H, W)
        return self.patch_embed_encoder(images, is_training=True)["x_norm_patchtokens"]

    def _get_rope_positions(self, BS, H, W, device):
        pos = self.position_getter(BS, H // self.patch_size, W // self.patch_size, device) + 1
        special = torch.zeros(BS, self.patch_start_idx, 2, device=device, dtype=pos.dtype)
        return torch.cat([special, pos], dim=1)

    def _get_block_idx_for_step(self, k: int) -> int:
        return 0 if self._shared_blocks else k

    def _sample_K(self, rng) -> int:
        """Sample K from Beta(a, b) scaled to [min_steps, num_steps] with round-to-bin.

        E[K] = min_steps + a/(a+b) * (num_steps - min_steps). Uses the gamma-ratio
        identity Beta(a, b) = Gamma(a) / (Gamma(a) + Gamma(b)) with integer shapes
        (sum of Exp(1) samples), so the call can be piped through ``rng`` to sync
        K across DDP ranks when desired.
        """
        a, b = self.k_sampler_beta_a, self.k_sampler_beta_b
        e = torch.empty(a + b).exponential_(generator=rng)
        ga = e[:a].sum()
        gb = e[a:].sum()
        m = (ga / (ga + gb)).item()
        span = self.num_steps - self.min_steps
        return self.min_steps + min(int(round(m * span)), span)

    def _interval_step(
        self, x, t_now: float, t_next: float, rope_pos, B, S, step_idx: Optional[int] = None,
        global_kv_indices=None, token_confidence=None, solv3r_anchor=None,
        global_kv_pool_size=None, global_kv_pool_grid=None, loop_anchor_state=None,
    ):
        """One step at global (t_now, t_next) ∈ [0, 1]^2.

        The per-step conditioning tensor is shaped by self.time_conditioning:
          "continuous": scalar t_now broadcast to (B,) / (B*S,)
          "interval":   pair (t_now, t_next) broadcast to (B, 2) / (B*S, 2)
        """
        block = self.recurrent_blocks[0]
        solv3r_adapter = getattr(self, "solv3r_state_adapter", None)
        if solv3r_adapter is not None:
            if solv3r_anchor is None:
                solv3r_anchor = getattr(self, "_solv3r_anchor_override", None)
            if solv3r_anchor is None:
                raise RuntimeError("Solv3R adapter requires the original solver input as its anchor")
            x = solv3r_adapter.inject(x, solv3r_anchor)
        if self.time_conditioning == "continuous":
            t_batch = torch.full((B,), t_now, device=x.device, dtype=torch.float32)
            t_frame = t_batch.unsqueeze(1).expand(-1, S).reshape(B * S)
            x = block(
                x,
                t_frame,
                t_batch,
                rope_pos,
                B,
                S,
                step_idx=step_idx,
                cache_branch=self.branch_cache_branch,
                cache_start_step=self.branch_cache_start_step,
                cache_end_step=self.branch_cache_end_step,
                token_cache_ratio=self.token_cache_ratio,
                global_kv_indices=global_kv_indices,
                token_confidence=token_confidence,
                global_kv_pool_size=global_kv_pool_size,
                global_kv_pool_grid=global_kv_pool_grid,
                loop_anchor_state=loop_anchor_state,
            )
        else:
            t_pair = torch.tensor([[t_now, t_next]], device=x.device, dtype=torch.float32)
            x = block(
                x,
                t_pair.expand(B * S, -1),
                t_pair.expand(B, -1),
                rope_pos,
                B,
                S,
                step_idx=step_idx,
                cache_branch=self.branch_cache_branch,
                cache_start_step=self.branch_cache_start_step,
                cache_end_step=self.branch_cache_end_step,
                token_cache_ratio=self.token_cache_ratio,
                global_kv_indices=global_kv_indices,
                token_confidence=token_confidence,
                global_kv_pool_size=global_kv_pool_size,
                global_kv_pool_grid=global_kv_pool_grid,
                loop_anchor_state=loop_anchor_state,
            )
        if solv3r_adapter is not None:
            x = solv3r_adapter.normalize(x, B, S)
        return x

    def _coarse_grid_interval_step(self, x, t_now, t_next, rope_pos, B, S, step_idx, grid_h, grid_w):
        """Apply one full recurrent block on 2x2-pooled per-view patches.

        Special camera/register tokens stay unpooled. The coarse block's patch
        residual is bilinearly lifted and added to the original full-resolution
        hidden state, matching the coarse-update interpretation used in looped
        transformer approximation schedules.
        """
        if self.branch_cache_branch is not None or self.token_cache_ratio is not None:
            raise ValueError("coarse-grid steps cannot be combined with branch/token caching")
        if self.token_gate_mode != "none" or self.global_kv_ratio != 1.0:
            raise ValueError("coarse-grid steps require the native token gate and full global K/V")
        if getattr(self, "solv3r_state_adapter", None) is not None:
            raise ValueError("coarse-grid steps cannot be combined with Solv3R state adaptation")
        if grid_h < 2 or grid_w < 2 or grid_h % 2 or grid_w % 2:
            raise ValueError(f"2x2 coarse pooling requires positive even patch grids, got {(grid_h, grid_w)}")

        batch_views, token_count, channels = x.shape
        if batch_views != B * S:
            raise ValueError(f"Expected {B * S} flattened views, got {batch_views}")
        special_count = self.patch_start_idx
        expected_tokens = special_count + grid_h * grid_w
        if token_count != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} tokens for grid {(grid_h, grid_w)}, got {token_count}")

        coarse_h, coarse_w = grid_h // 2, grid_w // 2
        x_views = x.reshape(B, S, token_count, channels)
        special = x_views[:, :, :special_count].reshape(B * S, special_count, channels)
        patches = x_views[:, :, special_count:].reshape(B * S, grid_h, grid_w, channels)
        pooled = torch.nn.functional.avg_pool2d(
            patches.permute(0, 3, 1, 2).contiguous(), kernel_size=2, stride=2
        )
        coarse_patches = pooled.flatten(2).transpose(1, 2)
        coarse_x = torch.cat((special, coarse_patches), dim=1)

        special_pos = rope_pos[:, :special_count].float()
        patch_pos = rope_pos[:, special_count:].float().reshape(B * S, grid_h, grid_w, 2)
        pooled_pos = torch.nn.functional.avg_pool2d(
            patch_pos.permute(0, 3, 1, 2).contiguous(), kernel_size=2, stride=2
        )
        coarse_pos = torch.cat((special_pos, pooled_pos.flatten(2).transpose(1, 2)), dim=1)

        coarse_out = self._interval_step(
            coarse_x, t_now, t_next, coarse_pos, B, S, step_idx=step_idx,
            global_kv_indices=None, token_confidence=None, solv3r_anchor=None,
        )
        coarse_delta = coarse_out.float() - coarse_x.float()
        special_delta = coarse_delta[:, :special_count]
        patch_delta = coarse_delta[:, special_count:].reshape(B * S, coarse_h, coarse_w, channels)
        patch_delta = torch.nn.functional.interpolate(
            patch_delta.permute(0, 3, 1, 2),
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
        )
        full_delta = torch.cat((special_delta, patch_delta.flatten(2).transpose(1, 2)), dim=1)
        return (x.float() + full_delta).to(dtype=x.dtype)

    @torch.no_grad()
    def _compute_voxel_patch_support(self, world_points, H, W, B, S, voxel_size,
                                    phase_average=False, patch_spacing_multiplier=0.0,
                                    normal_consistency_power=0.0, trilinear=False,
                                    dispersion_scale=0.0, normal_dispersion_scale=0.0):
        patch_size = int(self.patch_size)
        if H % patch_size or W % patch_size:
            raise ValueError(f"image size {(H, W)} must be divisible by patch size {patch_size}")
        if (patch_spacing_multiplier < 0.0 or normal_consistency_power < 0.0
                or dispersion_scale < 0.0 or normal_dispersion_scale < 0.0):
            raise ValueError("voxel support adaptation powers must be nonnegative")
        if dispersion_scale > 0.0 and normal_dispersion_scale > 0.0:
            raise ValueError("choose full-vector or normal-direction dispersion, not both")
        if trilinear and (phase_average or patch_spacing_multiplier > 0.0 or normal_consistency_power > 0.0
                           or dispersion_scale > 0.0 or normal_dispersion_scale > 0.0):
            raise ValueError("trilinear support cannot be combined with phase averaging or other support gates")
        grid_h, grid_w = H // patch_size, W // patch_size
        points = world_points.permute(0, 1, 4, 2, 3).reshape(B * S, 3, H, W)
        points = torch.nn.functional.avg_pool2d(points, kernel_size=patch_size, stride=patch_size)
        points = points.reshape(B, S, 3, grid_h * grid_w).permute(0, 1, 3, 2)
        patches = grid_h * grid_w
        batch_support = []
        selected_sizes = []
        base_voxel_size = float(voxel_size)
        for batch_idx in range(B):
            flat_points = points[batch_idx].reshape(S * patches, 3)
            valid = torch.isfinite(flat_points).all(dim=-1) & (flat_points.abs().amax(dim=-1) < 1e4)
            patch_grid = points[batch_idx].reshape(S, grid_h, grid_w, 3).float()
            current_voxel_size = base_voxel_size
            if patch_spacing_multiplier > 0.0:
                spacing_values = []
                for first, second in (
                    (patch_grid[:, :, 1:, :], patch_grid[:, :, :-1, :]),
                    (patch_grid[:, 1:, :, :], patch_grid[:, :-1, :, :]),
                ):
                    distance = torch.linalg.vector_norm(first - second, dim=-1)
                    pair_valid = (torch.isfinite(first).all(dim=-1) & torch.isfinite(second).all(dim=-1)
                                  & (first.abs().amax(dim=-1) < 1e4) & (second.abs().amax(dim=-1) < 1e4)
                                  & torch.isfinite(distance) & (distance > 1e-6) & (distance < 5.0))
                    if pair_valid.any():
                        spacing_values.append(distance[pair_valid])
                if spacing_values:
                    median_spacing = torch.cat(spacing_values).median()
                    current_voxel_size = float((median_spacing * float(patch_spacing_multiplier))
                                               .clamp(min=0.15, max=0.60).item())
            selected_sizes.append(current_voxel_size)
            half = current_voxel_size * 0.5
            offsets = ((0.0, 0.0, 0.0),)
            if phase_average:
                offsets = tuple(
                    (ox, oy, oz)
                    for ox in (0.0, half)
                    for oy in (0.0, half)
                    for oz in (0.0, half)
                )

            normals = normal_valid = None
            if normal_consistency_power > 0.0 or normal_dispersion_scale > 0.0:
                dx = torch.zeros_like(patch_grid)
                dy = torch.zeros_like(patch_grid)
                if grid_w > 1:
                    dx[:, :, 0, :] = patch_grid[:, :, 1, :] - patch_grid[:, :, 0, :]
                    dx[:, :, -1, :] = patch_grid[:, :, -1, :] - patch_grid[:, :, -2, :]
                    if grid_w > 2:
                        dx[:, :, 1:-1, :] = 0.5 * (patch_grid[:, :, 2:, :] - patch_grid[:, :, :-2, :])
                if grid_h > 1:
                    dy[:, 0, :, :] = patch_grid[:, 1, :, :] - patch_grid[:, 0, :, :]
                    dy[:, -1, :, :] = patch_grid[:, -1, :, :] - patch_grid[:, -2, :, :]
                    if grid_h > 2:
                        dy[:, 1:-1, :, :] = 0.5 * (patch_grid[:, 2:, :, :] - patch_grid[:, :-2, :, :])
                raw_normals = torch.cross(dx, dy, dim=-1)
                normal_length = torch.linalg.vector_norm(raw_normals, dim=-1, keepdim=True)
                normal_valid = (torch.isfinite(raw_normals).all(dim=-1) & (normal_length.squeeze(-1) > 1e-8)
                                & torch.isfinite(patch_grid).all(dim=-1)
                                & (patch_grid.abs().amax(dim=-1) < 1e4))
                normals = raw_normals / normal_length.clamp_min(1e-8)
                dominant = normals.abs().argmax(dim=-1, keepdim=True)
                pivot = normals.gather(-1, dominant)
                normals = torch.where(pivot < 0.0, -normals, normals)

            support = torch.zeros(S * patches, device=points.device, dtype=torch.float32)
            if valid.any():
                view_ids = torch.arange(S, device=points.device).unsqueeze(1).expand(S, patches).reshape(-1)[valid]
                if trilinear:
                    grid_coordinates = flat_points[valid].float() / current_voxel_size
                    base_cells = torch.floor(grid_coordinates).to(torch.int64)
                    fractional = grid_coordinates - base_cells.float()
                    corners = torch.tensor(
                        [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                        device=points.device, dtype=torch.int64,
                    )
                    corner_cells = base_cells.unsqueeze(1) + corners.unsqueeze(0)
                    axis_weights = torch.where(
                        corners.unsqueeze(0).bool(), fractional.unsqueeze(1), 1.0 - fractional.unsqueeze(1)
                    )
                    corner_weights = axis_weights.prod(dim=-1)
                    corner_cells_flat = corner_cells.reshape(-1, 3)
                    corner_weights_flat = corner_weights.reshape(-1)
                    corner_views = view_ids.unsqueeze(1).expand(-1, 8).reshape(-1)
                    _, cell_inverse = torch.unique(
                        corner_cells_flat, dim=0, sorted=True, return_inverse=True
                    )
                    corner_view_keys = cell_inverse * S + corner_views
                    unique_cell_views, corner_view_inverse = torch.unique(
                        corner_view_keys, sorted=True, return_inverse=True
                    )
                    cell_view_occupancy = torch.zeros(
                        unique_cell_views.shape[0], device=points.device, dtype=torch.float32
                    )
                    cell_view_occupancy.scatter_reduce_(
                        0, corner_view_inverse, corner_weights_flat, reduce='amax', include_self=True
                    )
                    cell_occupancy = torch.zeros(
                        int(cell_inverse.max()) + 1, device=points.device, dtype=torch.float32
                    )
                    cell_occupancy.index_add_(
                        0, torch.div(unique_cell_views, S, rounding_mode='floor'), cell_view_occupancy
                    )
                    own_occupancy = cell_view_occupancy[torch.searchsorted(unique_cell_views, corner_view_keys)]
                    other_view_occupancy = (
                        cell_occupancy[cell_inverse] - own_occupancy
                    ).clamp_min_(0.0).reshape(-1, 8)
                    self_overlap = corner_weights.square().sum(dim=-1).clamp_min_(1e-8)
                    cross_view_count = (corner_weights * other_view_occupancy).sum(dim=-1) / self_overlap
                    support[valid] = cross_view_count.clamp_(0.0, 2.0) * 0.5
                else:
                    flat_normals = normals.reshape(S * patches, 3)[valid] if normals is not None else None
                    flat_normal_valid = normal_valid.reshape(S * patches)[valid] if normal_valid is not None else None
                    for offset in offsets:
                        shift = torch.as_tensor(offset, device=points.device, dtype=torch.float32)
                        voxel = torch.floor((flat_points[valid].float() + shift) / current_voxel_size).to(torch.int64)
                        _, inverse = torch.unique(voxel, dim=0, sorted=False, return_inverse=True)
                        voxel_view = torch.unique(inverse * S + view_ids, sorted=False)
                        voxel_ids = torch.div(voxel_view, S, rounding_mode="floor")
                        num_voxels = int(inverse.max()) + 1
                        view_count = torch.bincount(voxel_ids, minlength=num_voxels)
                        confidence = ((view_count[inverse].float() - 1.0).clamp_(0.0, 2.0) / 2.0)
                        if normal_consistency_power > 0.0 and flat_normal_valid.any():
                            normals_in_cells = flat_normals[flat_normal_valid]
                            inverse_in_cells = inverse[flat_normal_valid]
                            views_in_cells = view_ids[flat_normal_valid]
                            voxel_view_key = inverse_in_cells * S + views_in_cells
                            unique_voxel_views, view_inverse = torch.unique(
                                voxel_view_key, sorted=False, return_inverse=True
                            )
                            view_normal_sum = torch.zeros(
                                unique_voxel_views.shape[0], 3, device=points.device, dtype=torch.float32
                            )
                            view_normal_sum.index_add_(0, view_inverse, normals_in_cells)
                            view_normal_count = torch.bincount(view_inverse, minlength=unique_voxel_views.shape[0])
                            view_normals = torch.nn.functional.normalize(
                                view_normal_sum / view_normal_count.clamp_min(1).unsqueeze(-1), dim=-1, eps=1e-8
                            )
                            normal_voxel_ids = torch.div(unique_voxel_views, S, rounding_mode="floor")
                            voxel_normal_sum = torch.zeros(num_voxels, 3, device=points.device, dtype=torch.float32)
                            voxel_normal_sum.index_add_(0, normal_voxel_ids, view_normals)
                            voxel_normal_count = torch.bincount(normal_voxel_ids, minlength=num_voxels)
                            coherence = torch.ones(num_voxels, device=points.device, dtype=torch.float32)
                            has_normals = voxel_normal_count > 0
                            coherence[has_normals] = (
                                torch.linalg.vector_norm(voxel_normal_sum[has_normals], dim=-1)
                                / voxel_normal_count[has_normals].float()
                            ).clamp_(0.0, 1.0)
                            confidence = confidence * coherence[inverse].pow(float(normal_consistency_power))
                        if dispersion_scale > 0.0 or normal_dispersion_scale > 0.0:
                            # Fuse evidence per view, then score each view against the other views.
                            # Repeated patches from one camera must not masquerade as independent support.
                            voxel_view_key = inverse * S + view_ids
                            unique_voxel_views, point_view_inverse = torch.unique(
                                voxel_view_key, sorted=False, return_inverse=True
                            )
                            point_values = flat_points[valid].float()
                            view_sum = torch.zeros(
                                unique_voxel_views.shape[0], 3, device=points.device, dtype=torch.float32
                            )
                            view_sum.index_add_(0, point_view_inverse, point_values)
                            view_patch_count = torch.bincount(
                                point_view_inverse, minlength=unique_voxel_views.shape[0]
                            ).float()
                            view_centroids = view_sum / view_patch_count.clamp_min(1.0).unsqueeze(-1)
                            view_voxel_ids = torch.div(unique_voxel_views, S, rounding_mode="floor")
                            voxel_centroid_sum = torch.zeros(num_voxels, 3, device=points.device, dtype=torch.float32)
                            voxel_centroid_sum.index_add_(0, view_voxel_ids, view_centroids)
                            voxel_centroid_sq_sum = torch.zeros(num_voxels, device=points.device, dtype=torch.float32)
                            voxel_centroid_sq_sum.index_add_(0, view_voxel_ids, view_centroids.square().sum(dim=-1))
                            other_view_count = (view_count[inverse] - 1).clamp_min(1).float()
                            own_centroid = view_centroids[point_view_inverse]
                            other_mean = (voxel_centroid_sum[inverse] - own_centroid) / other_view_count.unsqueeze(-1)
                            if dispersion_scale > 0.0:
                                own_sq = own_centroid.square().sum(dim=-1)
                                other_sq_mean = (voxel_centroid_sq_sum[inverse] - own_sq) / other_view_count
                                other_variance = (other_sq_mean - other_mean.square().sum(dim=-1)).clamp_min(0.0)
                                cross_view_dispersion_sq = (
                                    (own_centroid - other_mean).square().sum(dim=-1) + other_variance
                                )
                                sigma = max(current_voxel_size * float(dispersion_scale), 1e-6)
                                consistency = torch.exp(-0.5 * cross_view_dispersion_sq / (sigma * sigma))
                                consistency = torch.where(
                                    view_count[inverse] > 1, consistency, torch.zeros_like(consistency)
                                )
                                confidence = confidence * consistency
                            elif flat_normals is not None and flat_normal_valid is not None:
                                # Only normal-direction disagreement is treated as depth uncertainty.
                                # Tangential offsets can come from valid sampling on a slanted surface.
                                point_normals = torch.nn.functional.normalize(
                                    flat_normals.float(), dim=-1, eps=1e-8
                                )
                                voxel_centroid_outer_sum = torch.zeros(
                                    num_voxels, 3, 3, device=points.device, dtype=torch.float32
                                )
                                view_outer = view_centroids.unsqueeze(-1) * view_centroids.unsqueeze(-2)
                                voxel_centroid_outer_sum.index_add_(0, view_voxel_ids, view_outer)
                                own_outer = own_centroid.unsqueeze(-1) * own_centroid.unsqueeze(-2)
                                other_outer_mean = (
                                    voxel_centroid_outer_sum[inverse] - own_outer
                                ) / other_view_count[:, None, None]
                                other_mean_projection = (point_normals * other_mean).sum(dim=-1)
                                own_projection = (point_normals * own_centroid).sum(dim=-1)
                                other_second_moment = torch.bmm(
                                    torch.bmm(point_normals.unsqueeze(1), other_outer_mean),
                                    point_normals.unsqueeze(-1),
                                ).reshape(-1)
                                other_projection_variance = (
                                    other_second_moment - other_mean_projection.square()
                                ).clamp_min(0.0)
                                normal_dispersion_sq = (
                                    (own_projection - other_mean_projection).square()
                                    + other_projection_variance
                                )
                                sigma = max(current_voxel_size * float(normal_dispersion_scale), 1e-6)
                                consistency = torch.exp(-0.5 * normal_dispersion_sq / (sigma * sigma))
                                has_normal_support = (view_count[inverse] > 1) & flat_normal_valid
                                consistency = torch.where(
                                    has_normal_support, consistency, torch.ones_like(consistency)
                                )
                                confidence = confidence * consistency
                        support[valid] += confidence / float(len(offsets))
            batch_support.append(support.reshape(S, patches))
        self._last_voxel_support_sizes = tuple(selected_sizes)
        if not hasattr(self, "_voxel_support_size_history"):
            self._voxel_support_size_history = []
        self._voxel_support_size_history.extend(selected_sizes)
        return torch.stack(batch_support, dim=0).reshape(B * S, patches).detach()

    def _apply_update_memory(self, previous, candidate, history=None, memory_scale=1.0,
                             patch_support=None, initial_state=None, step_idx=None, total_steps=None):
        adapter = getattr(self.recurrent_blocks[0], "solv3r_update_memory", None)
        if adapter is None:
            return candidate, history
        global_token_count = 1 + int(self.num_register_tokens)
        return adapter(previous, candidate, history, global_token_count, mix_scale=memory_scale,
                       patch_support=patch_support, initial_state=initial_state, step_idx=step_idx,
                       total_steps=total_steps)

    def _step(self, x, k: int, rope_pos, B, S, global_kv_indices=None):
        """One step: select block by k, apply with continuous-t conditioning.

        Used by the non-linspace solvers (``k_sampling=None``); the linspace path
        goes through ``_interval_step`` instead.
        """
        block_idx = self._get_block_idx_for_step(k)
        block = self.recurrent_blocks[block_idx]
        if self._gate_mode == "none":
            return block(
                x,
                None,
                None,
                rope_pos,
                B,
                S,
                step_idx=k,
                cache_branch=self.branch_cache_branch,
                cache_start_step=self.branch_cache_start_step,
                cache_end_step=self.branch_cache_end_step,
                token_cache_ratio=self.token_cache_ratio,
                global_kv_indices=global_kv_indices,
            )
        start, end = self._block_ranges[block_idx] if self._shared_blocks else (k, k + 1)
        local_k = k - start
        t_val = local_k / max(end - start - 1, 1)
        t_batch = torch.full((B,), t_val, device=x.device, dtype=torch.float32)
        t_frame = t_batch.unsqueeze(1).expand(-1, S).reshape(B * S)
        return block(
            x,
            t_frame,
            t_batch,
            rope_pos,
            B,
            S,
            step_idx=k,
            cache_branch=self.branch_cache_branch,
            cache_start_step=self.branch_cache_start_step,
            cache_end_step=self.branch_cache_end_step,
            token_cache_ratio=self.token_cache_ratio,
            global_kv_indices=global_kv_indices,
        )

    def _make_global_kv_indices(self, grid_h, grid_w, views, device):
        """Keep all special tokens and a near-uniform 2D coreset of patch keys."""
        if self.global_kv_ratio >= 1.0:
            return None
        patch_count = grid_h * grid_w
        keep_count = max(1, min(patch_count, int(round(patch_count * self.global_kv_ratio))))
        if keep_count == patch_count:
            return None

        keep_h = max(1, min(grid_h, int(math.floor(math.sqrt(keep_count * grid_h / grid_w)))))
        keep_w = max(1, min(grid_w, keep_count // keep_h))
        rows = torch.linspace(0, grid_h - 1, keep_h, device=device).round().long()
        cols = torch.linspace(0, grid_w - 1, keep_w, device=device).round().long()
        selected = (rows[:, None] * grid_w + cols[None, :]).reshape(-1).unique(sorted=True)
        if selected.numel() < keep_count:
            mask = torch.ones(patch_count, dtype=torch.bool, device=device)
            mask[selected] = False
            remaining = mask.nonzero(as_tuple=True)[0]
            fill = torch.linspace(0, remaining.numel() - 1, keep_count - selected.numel(), device=device)
            selected = torch.cat((selected, remaining[fill.round().long()])).sort().values
        elif selected.numel() > keep_count:
            pick = torch.linspace(0, selected.numel() - 1, keep_count, device=device).round().long()
            selected = selected[pick]

        local = torch.cat(
            (
                torch.arange(self.patch_start_idx, device=device),
                selected + self.patch_start_idx,
            )
        )
        tokens_per_view = self.patch_start_idx + patch_count
        return torch.cat([local + view * tokens_per_view for view in range(views)]).sort().values

    def _make_feature_global_kv_indices(self, patch_features, images):
        """Build one cached per-view K/V map from initial patch and RGB variance."""
        if self.global_kv_ratio >= 1.0:
            return None
        batch, views, _, image_h, image_w = images.shape
        grid_h, grid_w = image_h // self.patch_size, image_w // self.patch_size
        patch_count = grid_h * grid_w
        if patch_features.shape[0] != batch * views or patch_features.shape[1] != patch_count:
            raise ValueError(
                f"feature K/V selector expected [{batch * views},{patch_count},C], "
                f"got {tuple(patch_features.shape)}"
            )
        h2, w2 = grid_h // 2, grid_w // 2
        if h2 == 0 or w2 == 0:
            return self._make_global_kv_indices(grid_h, grid_w, views, images.device)
        features = patch_features.reshape(batch, views, grid_h, grid_w, -1).float()
        feature_blocks = features[:, :, :2*h2, :2*w2].reshape(
            batch, views, h2, 2, w2, 2, features.shape[-1]
        ).permute(0, 1, 2, 4, 3, 5, 6)
        feature_var = (feature_blocks - feature_blocks.mean(dim=(4, 5), keepdim=True)).square().mean(dim=(4, 5, 6))
        rgb = F.avg_pool2d(
            images.reshape(batch * views, 3, image_h, image_w).float(),
            self.patch_size, self.patch_size,
        ).reshape(batch, views, 3, grid_h, grid_w).mean(dim=2)
        rgb_blocks = rgb[:, :, :2*h2, :2*w2].reshape(
            batch, views, h2, 2, w2, 2
        ).permute(0, 1, 2, 4, 3, 5)
        rgb_var = (rgb_blocks - rgb_blocks.mean(dim=(4, 5), keepdim=True)).square().mean(dim=(4, 5))
        feature_var = feature_var.flatten(2)
        rgb_var = rgb_var.flatten(2)
        if (
            self.global_kv_rgb_variance_threshold > 0.0
            and float(rgb_var.mean()) < self.global_kv_rgb_variance_threshold
        ):
            return None
        self.global_kv_redundancy_last = None
        if self.global_kv_selection == "feature_variance_redundancy_gate":
            view_features = F.normalize(features.flatten(2, 3).mean(dim=2), dim=-1, eps=1e-6)
            view_similarity = torch.matmul(view_features, view_features.transpose(1, 2))
            diagonal = torch.eye(views, device=images.device, dtype=torch.bool)[None]
            nearest_similarity = view_similarity.masked_fill(diagonal, -1.0).max(dim=-1).values.mean(dim=-1)
            self.global_kv_redundancy_last = float(nearest_similarity.mean())
            compress = (
                self.global_kv_redundancy_last < self.global_kv_redundancy_threshold
                if self.global_kv_redundancy_invert
                else self.global_kv_redundancy_last >= self.global_kv_redundancy_threshold
            )
            if os.environ.get("DVLT_DEBUG_KV_SELECTION", "0") == "1":
                print(
                    f"DVLT_REDUNDANCY score={self.global_kv_redundancy_last:.6f} "
                    f"threshold={self.global_kv_redundancy_threshold:.6f} "
                    f"invert={self.global_kv_redundancy_invert} compress={compress}",
                    flush=True,
                )
            if not compress:
                return None
        feature_score = (feature_var - feature_var.mean(dim=2, keepdim=True)) / (
            feature_var.std(dim=2, keepdim=True, unbiased=False) + 1e-6
        )
        rgb_score = (rgb_var - rgb_var.mean(dim=2, keepdim=True)) / (
            rgb_var.std(dim=2, keepdim=True, unbiased=False) + 1e-6
        )
        score = (feature_score + rgb_score).mean(dim=0)
        if self.global_kv_selection == "feature_variance_multiview":
            # Preserve spatial tiles whose encoded content changes across camera views.
            tile_features = feature_blocks.mean(dim=(4, 5))
            cross_view_var = tile_features.var(dim=1, unbiased=False).mean(dim=-1).flatten(1)
            cross_view_score = (cross_view_var - cross_view_var.mean(dim=1, keepdim=True)) / (
                cross_view_var.std(dim=1, unbiased=False, keepdim=True) + 1e-6
            )
            score = score + self.global_kv_crossview_weight * cross_view_score.mean(dim=0, keepdim=True)
        tile_count = h2 * w2
        tokens_per_view = self.patch_start_idx + patch_count
        merge_count = max(1, min(tile_count, int(round(tokens_per_view * (1.0-self.global_kv_ratio) / 3.0))))
        chosen = torch.zeros((views, tile_count), device=images.device, dtype=torch.bool)
        if self.global_kv_selection == "feature_variance_view_adaptive":
            # Keep total merge budget fixed, but allocate more merges to redundant views.
            view_features = F.normalize(features.flatten(2, 3).mean(dim=2), dim=-1, eps=1e-6)
            similarity = torch.matmul(view_features, view_features.transpose(1, 2))
            diagonal = torch.eye(views, device=images.device, dtype=torch.bool)[None]
            redundancy = similarity.masked_fill(diagonal, -1.0).max(dim=-1).values.mean(dim=0)
            ranks = torch.argsort(torch.argsort(redundancy)).float() / max(views - 1, 1)
            allocation_weights = 0.5 + ranks
            total_merges = merge_count * views
            raw_counts = allocation_weights / allocation_weights.sum() * total_merges
            merge_counts = torch.floor(raw_counts).long().clamp_(min=1, max=tile_count - 1)
            remainder = total_merges - int(merge_counts.sum().item())
            if remainder > 0:
                fractions = raw_counts - torch.floor(raw_counts)
                merge_counts[torch.topk(fractions, min(remainder, views)).indices] += 1
            elif remainder < 0:
                fractions = raw_counts - torch.floor(raw_counts)
                merge_counts[torch.topk(fractions, min(-remainder, views), largest=False).indices] -= 1
            for view in range(views):
                selected = score[view].topk(int(merge_counts[view].item()), largest=False).indices
                chosen[view, selected] = True
        else:
            selected = score.topk(merge_count, dim=1, largest=False).indices
            if (
                self.global_kv_selection == "feature_variance_multiview"
                and os.environ.get("DVLT_DEBUG_KV_SELECTION", "0") == "1"
            ):
                baseline_score = score - self.global_kv_crossview_weight * cross_view_score.mean(dim=0, keepdim=True)
                baseline_selected = baseline_score.topk(merge_count, dim=1, largest=False).indices
                changed = torch.stack([
                    1.0 - torch.isin(selected[v], baseline_selected[v]).float().mean()
                    for v in range(views)
                ]).mean()
                print(
                    f"GATM_MULTIVIEW_SELECTOR weight={self.global_kv_crossview_weight:.3f} "
                    f"tile_rank_change={float(changed):.6f} cross_view_std={float(cross_view_score.std(unbiased=False)):.6f}",
                    flush=True,
                )
            chosen.scatter_(1, selected, True)
        patch_ids = torch.arange(patch_count, device=images.device)
        rows, cols = patch_ids // grid_w, patch_ids % grid_w
        tile_ids = (rows // 2) * w2 + (cols // 2)
        complete = (rows < 2*h2) & (cols < 2*w2)
        merged = chosen.index_select(1, tile_ids.clamp_max(tile_count-1)) & complete[None, :]
        representatives = (rows // 2 * 2) * grid_w + (cols // 2 * 2)
        keep_patch = (~merged) | (patch_ids[None, :] == representatives[None, :])
        view_offsets = torch.arange(views, device=images.device)[:, None] * tokens_per_view
        special = view_offsets + torch.arange(self.patch_start_idx, device=images.device)[None, :]
        patches = view_offsets + self.patch_start_idx + patch_ids[None, :]
        return torch.cat((special.reshape(-1), patches[keep_patch])).sort().values

    def _global_kv_indices_for_step(self, indices, step_idx):
        if indices is None:
            return None
        prune_steps = int(round(self.inference_steps * self.global_kv_prune_fraction))
        return indices if int(step_idx) < prune_steps else None

    def _save_branch_cache_calibration_stats(self):
        if not self.branch_cache_calibration_dir:
            return
        stats = getattr(self.recurrent_blocks[0], "_cache_calibration_stats", None)
        if not stats:
            return
        os.makedirs(self.branch_cache_calibration_dir, exist_ok=True)
        path = os.path.join(
            self.branch_cache_calibration_dir,
            f"sample_{self._branch_cache_calibration_counter:05d}.pt",
        )
        torch.save(stats, path)
        self._branch_cache_calibration_counter += 1

    # ==================== Solvers ====================

    def _get_sd_rng(self, step: int):
        """Return the generator for stochastic depth coin flips.

        When sync_stochastic_depth is True, returns _sd_rng seeded with a rank-
        independent key so all GPUs agree on step counts. Otherwise returns None
        (global RNG, already per-rank via set_seed and resume-safe via accelerator
        checkpoint).
        """
        if self.sync_stochastic_depth:
            self._sd_rng.manual_seed(42 + step)
            return self._sd_rng
        return None

    def _solve_train(self, x, rope_pos, B, S, step: int = 0):
        """Training dispatcher: delegates to mode-specific solver."""
        rng = self._get_sd_rng(step)
        if self.k_sampling == "linspace":
            return self._solve_train_linspace_k(x, rope_pos, B, S, rng)
        if self.stochastic_depth_mode == "prefix":
            return self._solve_train_prefix(x, rope_pos, B, S, rng)
        return self._solve_train_random(x, rope_pos, B, S, rng)

    def _solve_train_linspace_k(self, x, rope_pos, B, S, rng):
        """Training with uniform linspace grid and variable step count.

        K ~ Beta(k_sampler_beta_a, k_sampler_beta_b) scaled to [min_steps, num_steps].
        The K positions on [0, 1] are passed to _interval_step as consecutive
        (t_now, t_next) pairs; the final pair sets t_next = 1.0 as a terminal-step
        sentinel (delta_t = 0 for the interval-conditioned module).
        """
        K = self._sample_K(rng)
        ts = torch.linspace(0.0, 1.0, K).tolist()
        loop_anchor_state = x
        solv3r_anchor = getattr(self, "_solv3r_anchor_override", None)
        if getattr(self, "solv3r_state_adapter", None) is not None and solv3r_anchor is None:
            solv3r_anchor = x
        for i in range(K):
            t_now = ts[i]
            t_next = ts[i + 1] if i + 1 < K else 1.0
            x = self._interval_step(
                x, t_now, t_next, rope_pos, B, S, step_idx=i, solv3r_anchor=solv3r_anchor,
                loop_anchor_state=loop_anchor_state,
            )
        return x

    def _solve_train_random(self, x, rope_pos, B, S, rng):
        """Random dropping: each step independently kept/dropped.

        When rng is _sd_rng (synced mode), the coin-flip count is shared across
        ranks but selection uses the global RNG for per-rank diversity. When rng
        is None, everything uses the global RNG.
        """
        N = self.num_steps
        if self.stochastic_depth > 0:
            keep = torch.zeros(N, dtype=torch.bool)

            for (start, end), min_count in zip(self._block_ranges, self._min_steps_per_block, strict=False):
                forced = torch.linspace(start, end - 1, min_count).long()
                keep[forced] = True
            keep[0] = True
            keep[N - 1] = True

            if rng is not None:
                optional = (~keep).nonzero(as_tuple=True)[0]
                n_optional = len(optional)
                if n_optional > 0:
                    n_extra = (torch.rand(n_optional, generator=rng) >= self.stochastic_depth).sum().item()
                    perm = torch.randperm(n_optional)
                    keep[optional[perm[:n_extra]]] = True
            else:
                extra_mask = torch.rand(N) >= self.stochastic_depth
                keep = keep | extra_mask

            active = keep.nonzero(as_tuple=True)[0].tolist()
        else:
            active = list(range(N))

        for k in active:
            x = self._step(x, k, rope_pos, B, S)
        return x

    def _solve_train_prefix(self, x, rope_pos, B, S, rng):
        """Contiguous prefix per block with geometric stopping.

        Runs a contiguous prefix of steps. After ``min_steps``, each additional step
        has ``stochastic_depth`` probability of being the last.
        """
        if self.stochastic_depth <= 0:
            for k in range(self.num_steps):
                x = self._step(x, k, rope_pos, B, S)
            return x

        for (start, end), min_count in zip(self._block_ranges, self._min_steps_per_block, strict=False):
            block_size = end - start
            cutoff = min_count
            if min_count < block_size:
                extra_coins = torch.rand(block_size - min_count, generator=rng)
                for i, coin in enumerate(extra_coins):
                    if coin < self.stochastic_depth:
                        break
                    cutoff = min_count + i + 1

            for k in range(start, start + cutoff):
                x = self._step(x, k, rope_pos, B, S)

        return x

    def _solve_inference_linspace_k(
        self, x, rope_pos, B, S, readout_step=None, history_steps=None, global_kv_indices=None, image_size=None
    ):
        """Inference on an explicit monotone grid or a power-warped linspace grid."""
        K = self.inference_steps
        if self.inference_time_grid_nodes is None:
            time_grid = torch.linspace(0.0, 1.0, K)
            if self.inference_time_grid_power != 1.0:
                time_grid = time_grid.pow(self.inference_time_grid_power)
        else:
            if self.inference_time_grid_power != 1.0:
                raise ValueError("explicit inference_time_grid_nodes cannot be combined with a power warp")
            time_grid = torch.as_tensor(self.inference_time_grid_nodes, dtype=torch.float32)
            if time_grid.ndim != 1 or time_grid.numel() != K:
                raise ValueError(f"explicit inference grid must contain {K} nodes, got shape {tuple(time_grid.shape)}")
            if not torch.isfinite(time_grid).all():
                raise ValueError("explicit inference grid contains non-finite nodes")
            if abs(float(time_grid[0]) - 0.0) > 1e-7 or abs(float(time_grid[-1]) - 1.0) > 1e-7:
                raise ValueError("explicit inference grid must start at 0 and end at 1")
            if not torch.all(time_grid[1:] > time_grid[:-1]):
                raise ValueError("explicit inference grid nodes must be strictly increasing")
        ts = time_grid.tolist()
        initial_state = x
        loop_anchor_state = initial_state
        solv3r_anchor = getattr(self, "_solv3r_anchor_override", None)
        if getattr(self, "solv3r_state_adapter", None) is not None and solv3r_anchor is None:
            solv3r_anchor = x
        readout = None
        history = {} if history_steps is not None else None
        token_confidence = None
        update_history = None
        patch_support = None
        support_refresh_steps = []
        support_drift_history = []
        support_drift_ema = None
        support_drift_since_refresh = 0.0
        support_refresh_count = 0
        support_last_refresh_index = None
        memory_adapter = getattr(self.recurrent_blocks[0], "solv3r_update_memory", None)
        for i in range(K):
            t_now = ts[i]
            t_next = ts[i + 1] if i + 1 < K else 1.0
            if self.token_cache_selection_mode == "confidence" and i == self.branch_cache_start_step:
                if image_size is None:
                    raise ValueError("image_size is required for confidence query selection")
                token_confidence = self._decode_patch_confidence(x, *image_size, B, S, rope_pos)
            previous_x = x
            if i in self.coarse_grid_steps:
                if image_size is None:
                    raise ValueError("image_size is required for coarse-grid inference steps")
                grid_h, grid_w = image_size[0] // self.patch_size, image_size[1] // self.patch_size
                x = self._coarse_grid_interval_step(
                    x, t_now, t_next, rope_pos, B, S, step_idx=i,
                    grid_h=grid_h, grid_w=grid_w,
                )
            else:
                pool_size = None
                pool_grid = None
                if i in self.global_kv_pool_steps:
                    if image_size is None:
                        raise ValueError("image_size is required for Global K/V pooling steps")
                    pool_size = self.global_kv_pool_size
                    pool_grid = (
                        image_size[0] // self.patch_size,
                        image_size[1] // self.patch_size,
                    )
                x = self._interval_step(
                    x, t_now, t_next, rope_pos, B, S, step_idx=i,
                    global_kv_indices=self._global_kv_indices_for_step(global_kv_indices, i), token_confidence=token_confidence,
                    solv3r_anchor=solv3r_anchor,
                    global_kv_pool_size=pool_size, global_kv_pool_grid=pool_grid,
                    loop_anchor_state=loop_anchor_state,
                )
            memory_adapter = getattr(self.recurrent_blocks[0], "solv3r_update_memory", None)
            voxel_support_power = getattr(memory_adapter, "voxel_support_power", 0.0)
            voxel_support_interval = max(1, int(getattr(memory_adapter, "voxel_support_refresh_interval", 4)))
            voxel_support_start = max(1, int(getattr(memory_adapter, "voxel_support_refresh_start_step", 1)))
            support_refresh_due = False
            if voxel_support_power > 0.0 and 12 < K < 24:
                if bool(getattr(memory_adapter, "voxel_support_refresh_adaptive_drift", False)):
                    delta = x.float() - previous_x.float()
                    state_rms = delta.square().mean().sqrt()
                    previous_rms = previous_x.float().square().mean().sqrt().clamp_min(1e-6)
                    relative_drift = float((state_rms / previous_rms).detach().item())
                    support_drift_history.append(relative_drift)
                    if i >= voxel_support_start:
                        if support_refresh_count == 0:
                            support_refresh_due = True
                        else:
                            support_drift_since_refresh += relative_drift
                            drift_window = max(1e-6, float(getattr(memory_adapter, "voxel_support_refresh_drift_window", 4.0)))
                            min_interval = max(1, int(getattr(memory_adapter, "voxel_support_refresh_min_interval", 2)))
                            max_refreshes = max(1, int(getattr(memory_adapter, "voxel_support_refresh_max_count", 4)))
                            drift_threshold = drift_window * max(support_drift_ema or relative_drift, 1e-8)
                            support_refresh_due = (
                                support_refresh_count < max_refreshes
                                and support_last_refresh_index is not None
                                and i - support_last_refresh_index >= min_interval
                                and support_drift_since_refresh >= drift_threshold
                            )
                    if support_refresh_due:
                        support_refresh_steps.append(int(i))
                        support_refresh_count += 1
                        support_last_refresh_index = int(i)
                        support_drift_since_refresh = 0.0
                    ema_decay = min(0.99, max(0.0, float(getattr(memory_adapter, "voxel_support_refresh_drift_ema_decay", 0.8))))
                    support_drift_ema = relative_drift if support_drift_ema is None else (
                        ema_decay * support_drift_ema + (1.0 - ema_decay) * relative_drift
                    )
                else:
                    support_refresh_due = (
                        i >= voxel_support_start
                        and (i - voxel_support_start) % voxel_support_interval == 0
                    )
                    if support_refresh_due:
                        support_refresh_steps.append(int(i))
            if support_refresh_due:
                if image_size is None:
                    raise ValueError("image_size is required for voxel-supported update memory")
                image_h, image_w = int(image_size[0]), int(image_size[1])
                current_geometry = self._decode(x, image_h, image_w, B, S, rope_pos)
                support_kwargs = {
                    "phase_average": bool(getattr(memory_adapter, "voxel_support_phase_average", False)),
                    "patch_spacing_multiplier": float(getattr(memory_adapter, "voxel_support_patch_spacing_multiplier", 0.0)),
                    "normal_consistency_power": float(getattr(memory_adapter, "voxel_support_normal_consistency_power", 0.0)),
                    "trilinear": bool(getattr(memory_adapter, "voxel_support_trilinear", False)),
                    "dispersion_scale": float(getattr(memory_adapter, "voxel_support_dispersion_scale", 0.0)),
                    "normal_dispersion_scale": float(
                        getattr(memory_adapter, "voxel_support_normal_dispersion_scale", 0.0)
                    ),
                }
                primary_size = float(getattr(memory_adapter, "voxel_support_size", 0.2))
                patch_support = self._compute_voxel_patch_support(
                    current_geometry["world_points"], image_h, image_w, B, S, primary_size,
                    **support_kwargs,
                )
                secondary_size = float(getattr(memory_adapter, "voxel_support_secondary_size", 0.0))
                if secondary_size > 0.0 and abs(secondary_size - primary_size) > 1e-8:
                    secondary_support = self._compute_voxel_patch_support(
                        current_geometry["world_points"], image_h, image_w, B, S, secondary_size,
                        **support_kwargs,
                    )
                    secondary_weight = float(getattr(memory_adapter, "voxel_support_secondary_weight", 0.5))
                    patch_support = torch.lerp(patch_support, secondary_support, secondary_weight)
                if bool(getattr(memory_adapter, "voxel_support_spatial_shuffle", False)):
                    grid_h, grid_w = image_h // self.patch_size, image_w // self.patch_size
                    support_map = patch_support.reshape(B, S, grid_h, grid_w)
                    support_map = torch.stack([
                        torch.roll(
                            support_map[:, view_idx],
                            shifts=((1 + 7 * view_idx) % grid_h, (1 + 11 * view_idx) % grid_w),
                            dims=(-2, -1),
                        )
                        for view_idx in range(S)
                    ], dim=1)
                    patch_support = support_map.reshape(B * S, grid_h * grid_w).detach()
            memory_scale_at_k12 = getattr(memory_adapter, "memory_scale_at_k12", None)
            global_scale_at_k24 = getattr(memory_adapter, "global_scale_at_k24", None)
            if memory_scale_at_k12 is not None and K <= 16:
                progress = max(0.0, min(1.0, (K - 12.0) / 4.0))
                memory_scale = memory_scale_at_k12 + (1.0 - memory_scale_at_k12) * progress
            elif global_scale_at_k24 is None:
                memory_scale = max(0.0, min(1.0, (24.0 - K) / 8.0))
            else:
                progress = max(0.0, min(1.0, (K - 16.0) / 8.0))
                global_scale = 1.0 - (1.0 - global_scale_at_k24) * progress
                memory_scale = (global_scale, 1.0)
            voxel_apply_start = max(0, int(getattr(memory_adapter, "voxel_support_apply_start_step", 0)))
            if voxel_support_power > 0.0 and 12 < K < 24 and i < voxel_apply_start:
                # Delay patch-memory injection while retaining the update history;
                # geometry support can then refine the later recurrent iterations.
                if isinstance(memory_scale, (tuple, list)):
                    memory_scale = (memory_scale[0], 0.0)
                else:
                    memory_scale = 0.0
            x, update_history = self._apply_update_memory(
                previous_x, x, update_history, memory_scale=memory_scale, patch_support=patch_support,
                initial_state=initial_state, step_idx=i, total_steps=int(K),
            )
            if i == readout_step:
                readout = x
            if history is not None and i in history_steps:
                history[i] = x
        trace_history = getattr(memory_adapter, "voxel_support_refresh_history", None) if memory_adapter is not None else None
        if trace_history is not None:
            trace_history.append({
                "refresh_indices": list(support_refresh_steps),
                "relative_state_drift": list(support_drift_history),
            })
        if history is not None:
            return x, readout, tuple(history[i] for i in history_steps)
        return (x, readout) if readout_step is not None else x

    def _solve_inference(
        self, x, rope_pos, B, S, readout_step=None, history_steps=None, global_kv_indices=None, image_size=None
    ):
        """Inference: run each block's full step range."""
        if self.k_sampling == "linspace":
            return self._solve_inference_linspace_k(
                x, rope_pos, B, S, readout_step, history_steps, global_kv_indices, image_size
            )
        readout = None
        history = {} if history_steps is not None else None
        step_idx = 0
        for start, end in self._block_ranges:
            for k in range(start, end):
                x = self._step(
                    x, k, rope_pos, B, S,
                    global_kv_indices=self._global_kv_indices_for_step(global_kv_indices, step_idx),
                )
                if step_idx == readout_step:
                    readout = x
                if history is not None and step_idx in history_steps:
                    history[step_idx] = x
                step_idx += 1
        if history is not None:
            return x, readout, tuple(history[i] for i in history_steps)
        return (x, readout) if readout_step is not None else x

    # ==================== Decode ====================

    def _decode_patch_confidence(self, features, H, W, B, S, rope_pos):
        BS = B * S
        chunk = self.decode_chunk_size if self.decode_chunk_size is not None else BS
        chunks = []
        for start in range(0, BS, chunk):
            end = min(start + chunk, BS)
            depth_out, _ = self.depth_decoder(
                features[start:end], H=H, W=W, patch_start_idx=self.patch_start_idx,
                pos=rope_pos[start:end],
            )
            _, confidence = activate_head(depth_out, activation="exp_clamped", conf_activation="exp_plus_one")
            chunks.append(confidence)
        confidence = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        confidence = confidence.reshape(B * S, 1, H, W)
        confidence = torch.nn.functional.avg_pool2d(
            confidence, kernel_size=self.patch_size, stride=self.patch_size
        )
        return confidence.flatten(2).reshape(B, S, -1).detach()

    def _decode(self, features, H, W, B, S, rope_pos, depth_features=None):
        BS = B * S
        chunk = self.decode_chunk_size if self.decode_chunk_size is not None else BS
        need_cam_tokens = self.has_camera_head

        ray_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        cam_token_chunks: list[Tensor] = [] if need_cam_tokens else []
        for start in range(0, BS, chunk):
            end = min(start + chunk, BS)
            f = features[start:end]
            p = rope_pos[start:end]
            _dec_kw = dict(H=H, W=W, patch_start_idx=self.patch_start_idx, pos=p)
            ray_out_c, ray_features_c = self.ray_decoder(f, **_dec_kw)
            depth_f = f if depth_features is None else depth_features[start:end]
            depth_out_c, _ = self.depth_decoder(depth_f, **_dec_kw)
            ray_chunks.append(ray_out_c)
            depth_chunks.append(depth_out_c)
            if need_cam_tokens:
                cam_token_chunks.append(ray_features_c[:, 0])

        ray_out = ray_chunks[0] if len(ray_chunks) == 1 else torch.cat(ray_chunks, dim=0)
        depth_out = depth_chunks[0] if len(depth_chunks) == 1 else torch.cat(depth_chunks, dim=0)

        pred_rays, _ = activate_head(ray_out, activation="identity", conf_activation=None)
        pred_rays = pred_rays.view(B, S, H, W, 6)

        pred_depth, depth_conf = activate_head(depth_out, activation="exp_clamped", conf_activation="exp_plus_one")
        pred_depth = pred_depth.view(B, S, H, W, 1)
        depth_conf = depth_conf.view(B, S, H, W)

        # World points derived from depth + ray (origin + direction * depth).
        pred_points = pred_rays[..., 3:6] + pred_rays[..., :3] * pred_depth

        predictions = {
            "world_points": pred_points,
            "world_points_conf": depth_conf,
            "depth": pred_depth,
            "depth_conf": depth_conf,
            "rays": pred_rays,
        }
        if need_cam_tokens:
            cam_tokens = cam_token_chunks[0] if len(cam_token_chunks) == 1 else torch.cat(cam_token_chunks, dim=0)
            predictions["pose_enc"] = self.camera_head(cam_tokens, B, S)
        return predictions

    def set_terminal_residual_correction(self, correction):
        """Attach a runtime-only map implementing H_hat = H + H @ M."""
        if correction is None:
            self._terminal_residual_correction = None
            return

        kind = correction.get("kind")
        dim = int(self.camera_token.shape[-1])
        device = self.camera_token.device
        stored = {"kind": kind}
        if kind == "scalar":
            alpha = float(correction["alpha"])
            if not torch.isfinite(torch.tensor(alpha)):
                raise ValueError("terminal residual scalar must be finite")
            stored["alpha"] = alpha
        elif kind == "diagonal":
            values = torch.as_tensor(correction["values"], dtype=torch.float32, device=device)
            if values.shape != (dim,) or not torch.isfinite(values).all():
                raise ValueError(f"terminal residual diagonal must be finite with shape ({dim},)")
            stored["values"] = values
        elif kind == "token_diagonal":
            values = torch.as_tensor(correction["values"], dtype=torch.float32, device=device)
            if values.shape != (3, dim) or not torch.isfinite(values).all():
                raise ValueError(f"terminal residual token diagonal must be finite with shape (3, {dim})")
            stored["values"] = values
        elif kind in ("matrix", "patch_matrix"):
            matrix = torch.as_tensor(correction["matrix"], dtype=torch.float32, device=device)
            if matrix.shape != (dim, dim) or not torch.isfinite(matrix).all():
                raise ValueError(f"terminal residual matrix must be finite with shape ({dim}, {dim})")
            stored["matrix"] = matrix
        elif kind == "lowrank":
            left = torch.as_tensor(correction["left"], dtype=torch.float32, device=device)
            right = torch.as_tensor(correction["right"], dtype=torch.float32, device=device)
            if (
                left.ndim != 2 or right.ndim != 2
                or left.shape[0] != dim or right.shape[1] != dim
                or left.shape[1] != right.shape[0]
                or not torch.isfinite(left).all() or not torch.isfinite(right).all()
            ):
                raise ValueError("terminal residual low-rank factors have incompatible or non-finite shapes")
            stored["left"] = left
            stored["right"] = right
        else:
            raise ValueError(f"unknown terminal residual correction kind: {kind}")
        self._terminal_residual_correction = stored

    def _apply_terminal_residual_correction(self, features):
        correction = self._terminal_residual_correction
        if correction is None:
            return features
        source = features.float()
        kind = correction["kind"]
        if kind == "scalar":
            delta = source * correction["alpha"]
        elif kind == "diagonal":
            delta = source * correction["values"]
        elif kind == "token_diagonal":
            if source.ndim != 3:
                raise ValueError("token-diagonal correction expects [batch, tokens, channels] features")
            patch_start = int(self.patch_start_idx)
            values = correction["values"]
            delta = torch.empty_like(source)
            delta[:, :1] = source[:, :1] * values[0]
            delta[:, 1:patch_start] = source[:, 1:patch_start] * values[1]
            delta[:, patch_start:] = source[:, patch_start:] * values[2]
        elif kind == "matrix":
            delta = source @ correction["matrix"]
        elif kind == "patch_matrix":
            delta = torch.zeros_like(source)
            patch_start = int(self.patch_start_idx)
            delta[:, patch_start:] = source[:, patch_start:] @ correction["matrix"]
        else:
            delta = (source @ correction["left"]) @ correction["right"]
        return (source + delta).to(dtype=features.dtype)

    # ==================== Forward ====================

    def forward_train(self, images, step: int = 0):
        B, S, _, H, W = images.shape
        z_0 = self._encode_images(images)
        register_token = self.register_token.expand(B, S, -1, -1).reshape(B * S, self.num_register_tokens, -1)
        camera_token = _slice_expand_flatten(self.camera_token, B, S)
        x = torch.cat([camera_token, register_token, z_0], dim=1)
        rope_pos = self._get_rope_positions(B * S, H, W, images.device)
        side_adapter = getattr(self, "trajectory_side_adapter", None)
        if side_adapter is None:
            features = self._solve_train(x, rope_pos, B, S, step=step)
        else:
            global_kv_indices = (
                self._make_feature_global_kv_indices(z_0, images)
                if self.global_kv_selection in ("feature_variance", "feature_variance_multiview", "feature_variance_view_adaptive", "feature_variance_redundancy_gate")
                else self._make_global_kv_indices(H // self.patch_size, W // self.patch_size, S, images.device)
            )
            features, _, trajectory = self._solve_inference(
                x, rope_pos, B, S, history_steps=side_adapter.history_steps,
                global_kv_indices=global_kv_indices, image_size=(H, W),
            )
            features = side_adapter(trajectory, features)
        return self._decode(features, H, W, B, S, rope_pos)

    @torch.no_grad()
    def forward_inference(self, images):
        if os.environ.get("DVLT_DEBUG_KV_SELECTION", "0") == "1":
            print(
                f"DVLT_DEBUG_KV mode={self.global_kv_selection} ratio={self.global_kv_ratio:.4f} "
                f"crossview_weight={self.global_kv_crossview_weight:.3f}",
                flush=True,
            )
        if self._terminal_residual_correction is not None and (
            self.readout_step is not None
            or self.ray_readout_alpha != 0
            or self.depth_readout_alpha != 0
        ):
            raise RuntimeError("terminal residual correction requires the standard final-feature readout")
        B, S, _, H, W = images.shape
        z_0 = self._encode_images(images)
        register_token = self.register_token.expand(B, S, -1, -1).reshape(B * S, self.num_register_tokens, -1)
        camera_token = _slice_expand_flatten(self.camera_token, B, S)
        x = torch.cat([camera_token, register_token, z_0], dim=1)
        rope_pos = self._get_rope_positions(B * S, H, W, images.device)
        global_kv_indices = (
            self._make_feature_global_kv_indices(z_0, images)
            if self.global_kv_selection in ("feature_variance", "feature_variance_multiview", "feature_variance_view_adaptive", "feature_variance_redundancy_gate")
            else self._make_global_kv_indices(H // self.patch_size, W // self.patch_size, S, images.device)
        )
        side_adapter = getattr(self, "trajectory_side_adapter", None)
        if side_adapter is not None:
            if self.readout_step is not None or self.ray_readout_alpha != 0 or self.depth_readout_alpha != 0:
                raise RuntimeError("trajectory side adapter currently requires the standard final-feature readout")
            features, _, trajectory = self._solve_inference(
                x, rope_pos, B, S, history_steps=side_adapter.history_steps,
                global_kv_indices=global_kv_indices, image_size=(H, W),
            )
            features = side_adapter(trajectory, features)
            features = self._apply_terminal_residual_correction(features)
            self._save_branch_cache_calibration_stats()
            return self._decode(features, H, W, B, S, rope_pos)
        adaptive = self.depth_readout_adaptive_gamma > 0 and self.depth_readout_alpha != 0
        if self.readout_step is None or (self.ray_readout_alpha == 0 and self.depth_readout_alpha == 0):
            features = self._solve_inference(
                x, rope_pos, B, S, global_kv_indices=global_kv_indices, image_size=(H, W)
            )
            features = self._apply_terminal_residual_correction(features)
            self._save_branch_cache_calibration_stats()
            return self._decode(features, H, W, B, S, rope_pos)

        history_steps = (self.inference_steps - 3, self.inference_steps - 2) if adaptive else None
        if adaptive:
            features, earlier, trajectory = self._solve_inference(
                x,
                rope_pos,
                B,
                S,
                self.readout_step,
                history_steps=history_steps,
                global_kv_indices=global_kv_indices,
                image_size=(H, W),
            )
        else:
            features, earlier = self._solve_inference(
                x, rope_pos, B, S, self.readout_step,
                global_kv_indices=global_kv_indices, image_size=(H, W)
            )
        ray_features = (
            features if self.ray_readout_alpha == 0 else features + self.ray_readout_alpha * (features - earlier)
        )
        if self.depth_readout_alpha == 0:
            depth_features = features
        elif adaptive:
            prev2, prev1 = trajectory
            delta_prev = prev1.float() - prev2.float()
            delta_last = features.float() - prev1.float()
            curvature = torch.linalg.vector_norm(delta_last - delta_prev, dim=-1, keepdim=True)
            scale = (torch.linalg.vector_norm(delta_last, dim=-1, keepdim=True)
                     + torch.linalg.vector_norm(delta_prev, dim=-1, keepdim=True)).clamp_min(1e-6)
            reliability = (1.0 - (curvature / scale).clamp(0.0, 1.0)).pow(self.depth_readout_adaptive_gamma)
            local_alpha = self.depth_readout_alpha * reliability.to(features.dtype)
            depth_features = features + local_alpha * (features - earlier)
        else:
            depth_features = features + self.depth_readout_alpha * (features - earlier)
        if self.depth_readout_norm_match and self.depth_readout_alpha != 0:
            final_norm = torch.linalg.vector_norm(features.float(), dim=-1, keepdim=True)
            readout_norm = torch.linalg.vector_norm(depth_features.float(), dim=-1, keepdim=True).clamp_min(1e-6)
            depth_features = (depth_features.float() * (final_norm / readout_norm)).to(features.dtype)
        self._save_branch_cache_calibration_stats()
        predictions = self._decode(ray_features, H, W, B, S, rope_pos, depth_features=depth_features)
        return predictions

    def forward(self, batch, step: int = 0):
        images = batch[DataField.IMAGES]
        if self.training:
            return self.forward_train(images, step=step)
        return self.forward_inference(images)


# ==================== Module Wrapper ====================


class DVLT(Module):

    DEFAULT_LOSS_CONFIG = {
        "losses": {
            "pmap": LossConfig(PointLoss, weight=1.0, kwargs={"grad_loss": None, "disable_conf": True}),
            "depth": LossConfig(DepthLoss, weight=1.0, kwargs={"grad_loss": "edge", "disable_conf": True}),
            "ray": LossConfig(RayLoss, weight=1.0),
            "cam": LossConfig(CameraLoss, weight=1.0),
        },
        "normalize": True,
    }

    def __init__(
        self,
        img_size: int = 518,
        patch_size: int = 14,
        embed_dim: int = 768,
        num_steps: int = 16,
        min_steps: int = 8,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 4,
        patch_embed: str = "dinov2_vitb14_reg",
        load_patch_embed_weights: bool = True,
        decoder_depth: int = 2,
        decoder_embed_dim: int = 384,
        decoder_num_heads: int = 6,
        gradient_checkpointing_config: Optional[Dict[str, Any]] = None,
        loss: Optional[Dict[str, Any]] = None,
        camera_head: bool = True,
        drop_path: float = 0.1,
        stochastic_depth: float = 0.3,
        stochastic_depth_mode: str = "random",
        sync_stochastic_depth: bool = True,
        recurrence_mode: str = "gated",
        time_conditioning: str = "interval",
        k_sampling: Optional[str] = "linspace",
        k_sampler_beta_a: int = 2,
        k_sampler_beta_b: int = 1,
        inference_steps: Optional[int] = 12,
        inference_time_grid_power: float = 1.0,
        readout_step: Optional[int] = None,
        ray_readout_alpha: float = 0.0,
        depth_readout_alpha: float = 0.0,
        depth_readout_norm_match: bool = False,
        depth_readout_adaptive_gamma: float = 0.0,
        global_kv_ratio: float = 1.0,
        coarse_grid_steps: Optional[Any] = None,
        global_kv_pool_steps: Optional[Any] = None,
        global_kv_pool_size: int = 2,
        branch_cache_branch: Optional[str] = None,
        branch_cache_start_step: Optional[int] = None,
        branch_cache_end_step: Optional[int] = None,
        branch_cache_calibration_dir: Optional[str] = None,
        branch_cache_correction_path: Optional[str] = None,
        token_cache_ratio: Optional[float] = None,
        token_gate_mode: str = "none",
        decoder_head_type: str = "linear",
        depth_head_type: Optional[str] = "conv",
        finetune_mode: Optional[str] = None,
        reset_depth_decoder_transformer: bool = False,
        depth_decoder_depth: Optional[int] = None,
        depth_decoder_embed_dim: Optional[int] = None,
        depth_decoder_num_heads: Optional[int] = None,
        decoder_init_values: Optional[float] = None,
        decode_chunk_size: Optional[int] = None,
        use_depth_conf_for_pose: bool = False,
        world_points_from_rays: bool = False,
        loop_deep_supervision_weight: float = 0.0,
        loop_deep_supervision_fraction: float = 0.75,
        loop_deep_supervision_decay_start_step: Optional[int] = None,
        loop_deep_supervision_decay_end_step: Optional[int] = None,
        loop_deep_supervision_pmap_only: bool = False,
        loop_view_subset_consistency_weight: float = 0.0,
        loop_view_subset_consistency_fraction: float = 0.75,
        loop_view_subset_consistency_sim3_align: bool = False,
        *args,
        **kwargs,
    ):
        """
        Args:
            use_depth_conf_for_pose: If True, use ``depth_conf`` to weight the
                RANSAC/homography fit in ``rays_to_pose``. If False (default),
                treat every pixel as equally trustworthy (uniform weights).
            world_points_from_rays: If True, override ``WORLD_POINTS`` to be the
                training-style direct compose ``ray_origin + ray_direction *
                depth`` (the same value already exposed under
                ``WORLD_POINTS_DIRECT``), and skip the depth + fitted-pose
                unprojection entirely. Default ``False`` keeps the current
                behavior (``WORLD_POINTS`` = depth unprojected via fitted pose;
                ``WORLD_POINTS_DIRECT`` = rays+depth, unchanged either way).
            finetune_mode: Selective unfreezing after loading a pretrained checkpoint.
                None — normal training, everything trainable.
                "depth_output" — freeze all, unfreeze only depth decoder output stage
                    (conv/linear head). Backbone, recurrent blocks, ray decoder,
                    camera head, and depth decoder front-end stay frozen.
                "depth_output_final" — freeze all, unfreeze only the final 1x1
                    depth decoder readout convolution.
                "depth_decoder" — freeze backbone + recurrent blocks + ray/camera;
                    train the full ``depth_decoder`` (transformer + output stage).
                "depth_decoder_recurrent" — like ``depth_decoder`` but also unfreeze
                    ``recurrent_blocks`` (AA stack). Use ``trainer.lr_param_group_multipliers``
                    (e.g. ``recurrent_blocks: 0.01``) to give the AA path a lower LR.
                "all_heads" — freeze backbone + recurrent blocks, unfreeze all
                    decoder heads (ray, depth, camera) in full.
            reset_depth_decoder_transformer: If True, after ``load_pretrained``,
                reinitialize ``depth_decoder`` transformer front-end (``proj_in``,
                ``blocks``, ``norm``) so only the output stage keeps checkpoint
                weights (until you train). Ignored when no checkpoint is loaded.
        """
        assert finetune_mode in (
            None,
            "depth_output",
            "depth_output_final",
            "depth_decoder",
            "depth_decoder_recurrent",
            "token_gate",
            "all_heads",
        ), (
            "finetune_mode must be None, 'depth_output', 'depth_output_final', 'depth_decoder', "
            f"'depth_decoder_recurrent', 'token_gate', or 'all_heads', got '{finetune_mode}'"
        )
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_steps = num_steps
        self.min_steps = min_steps
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.num_register_tokens = num_register_tokens
        self.patch_embed = patch_embed
        self.load_patch_embed_weights = load_patch_embed_weights
        self.decoder_depth = decoder_depth
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_num_heads = decoder_num_heads
        self.gradient_checkpointing_config = gradient_checkpointing_config
        self.camera_head = camera_head
        self.drop_path = drop_path
        self.stochastic_depth = stochastic_depth
        self.stochastic_depth_mode = stochastic_depth_mode
        self.sync_stochastic_depth = sync_stochastic_depth
        self.recurrence_mode = recurrence_mode
        self.time_conditioning = time_conditioning
        self.k_sampling = k_sampling
        self.k_sampler_beta_a = k_sampler_beta_a
        self.k_sampler_beta_b = k_sampler_beta_b
        self.inference_steps = inference_steps
        self.inference_time_grid_power = float(inference_time_grid_power)
        self.readout_step = readout_step
        self.ray_readout_alpha = ray_readout_alpha
        self.depth_readout_alpha = depth_readout_alpha
        self.depth_readout_norm_match = depth_readout_norm_match
        self.depth_readout_adaptive_gamma = depth_readout_adaptive_gamma
        self.global_kv_ratio = global_kv_ratio
        self.coarse_grid_steps = coarse_grid_steps
        self.global_kv_pool_steps = global_kv_pool_steps
        self.global_kv_pool_size = global_kv_pool_size
        self.branch_cache_branch = branch_cache_branch
        self.branch_cache_start_step = branch_cache_start_step
        self.branch_cache_end_step = branch_cache_end_step
        self.branch_cache_calibration_dir = branch_cache_calibration_dir
        self.branch_cache_correction_path = branch_cache_correction_path
        self.token_cache_ratio = token_cache_ratio
        self.token_gate_mode = token_gate_mode
        self.decoder_head_type = decoder_head_type
        self.depth_head_type = depth_head_type
        self.finetune_mode = finetune_mode
        self.reset_depth_decoder_transformer = reset_depth_decoder_transformer
        self.depth_decoder_depth = depth_decoder_depth
        self.depth_decoder_embed_dim = depth_decoder_embed_dim
        self.depth_decoder_num_heads = depth_decoder_num_heads
        self.decoder_init_values = decoder_init_values
        self.decode_chunk_size = decode_chunk_size
        self.use_depth_conf_for_pose = use_depth_conf_for_pose
        self.world_points_from_rays = world_points_from_rays
        self.loop_deep_supervision_weight = float(loop_deep_supervision_weight)
        self.loop_deep_supervision_fraction = float(loop_deep_supervision_fraction)
        self.loop_deep_supervision_pmap_only = bool(loop_deep_supervision_pmap_only)
        self.loop_view_subset_consistency_weight = float(loop_view_subset_consistency_weight)
        self.loop_view_subset_consistency_fraction = float(loop_view_subset_consistency_fraction)
        self.loop_view_subset_consistency_sim3_align = bool(loop_view_subset_consistency_sim3_align)
        self.loop_deep_supervision_decay_start_step = (
            None if loop_deep_supervision_decay_start_step is None
            else int(loop_deep_supervision_decay_start_step)
        )
        self.loop_deep_supervision_decay_end_step = (
            None if loop_deep_supervision_decay_end_step is None
            else int(loop_deep_supervision_decay_end_step)
        )
        if self.loop_deep_supervision_weight < 0:
            raise ValueError("loop_deep_supervision_weight must be non-negative")
        if self.loop_view_subset_consistency_weight < 0:
            raise ValueError("loop_view_subset_consistency_weight must be non-negative")
        if not 0.0 < self.loop_view_subset_consistency_fraction < 1.0:
            raise ValueError("loop_view_subset_consistency_fraction must be between 0 and 1")
        if not 0.0 < self.loop_deep_supervision_fraction < 1.0:
            raise ValueError("loop_deep_supervision_fraction must be between 0 and 1")
        if (self.loop_deep_supervision_decay_start_step is None) != (self.loop_deep_supervision_decay_end_step is None):
            raise ValueError("deep-supervision decay start and end steps must be set together")
        if self.loop_deep_supervision_decay_start_step is not None:
            if self.loop_deep_supervision_weight <= 0:
                raise ValueError("deep-supervision decay requires a positive initial weight")
            if self.loop_deep_supervision_decay_start_step < 0 or self.loop_deep_supervision_decay_end_step <= self.loop_deep_supervision_decay_start_step:
                raise ValueError("deep-supervision decay end must exceed a non-negative start")

        # When finetuning, restrict gradient checkpointing to the modules that
        # are actually being trained. Checkpointing frozen modules (no backward)
        # is pure recompute overhead with no memory win.
        if self.finetune_mode is not None and gradient_checkpointing_config is None:
            _ft_ckpt_modules = {
                "depth_output": ["depth_decoder"],
                "depth_decoder": ["depth_decoder"],
                "depth_decoder_recurrent": ["depth_decoder", "recurrent_blocks"],
                "token_gate": ["recurrent_blocks"],
                "all_heads": ["ray_decoder", "depth_decoder"],
            }.get(self.finetune_mode, ["depth_decoder"])
            self.gradient_checkpointing_config = {
                "use_reentrant": False,
                "modules": _ft_ckpt_modules,
            }

        loss_cfg = loss or self.DEFAULT_LOSS_CONFIG
        self.loss_fn = MultiTaskLoss(**loss_cfg)
        super().__init__(*args, **kwargs)
        self.model_file = "model.safetensors"

        if self.finetune_mode is not None:
            self._setup_finetune()

    def build_model(self):
        return DVLTModel(
            img_size=self.img_size,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            num_steps=self.num_steps,
            min_steps=self.min_steps,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            num_register_tokens=self.num_register_tokens,
            patch_embed=self.patch_embed,
            load_patch_embed_weights=self.load_patch_embed_weights,
            decoder_depth=self.decoder_depth,
            decoder_embed_dim=self.decoder_embed_dim,
            decoder_num_heads=self.decoder_num_heads,
            gradient_checkpointing_config=self.gradient_checkpointing_config,
            camera_head=self.camera_head,
            drop_path=self.drop_path,
            stochastic_depth=self.stochastic_depth,
            stochastic_depth_mode=self.stochastic_depth_mode,
            sync_stochastic_depth=self.sync_stochastic_depth,
            recurrence_mode=self.recurrence_mode,
            time_conditioning=self.time_conditioning,
            k_sampling=self.k_sampling,
            k_sampler_beta_a=self.k_sampler_beta_a,
            k_sampler_beta_b=self.k_sampler_beta_b,
            inference_steps=self.inference_steps,
            inference_time_grid_power=self.inference_time_grid_power,
            readout_step=self.readout_step,
            ray_readout_alpha=self.ray_readout_alpha,
            depth_readout_alpha=self.depth_readout_alpha,
            depth_readout_norm_match=self.depth_readout_norm_match,
            depth_readout_adaptive_gamma=self.depth_readout_adaptive_gamma,
            global_kv_ratio=self.global_kv_ratio,
            coarse_grid_steps=self.coarse_grid_steps,
            global_kv_pool_steps=self.global_kv_pool_steps,
            global_kv_pool_size=self.global_kv_pool_size,
            branch_cache_branch=self.branch_cache_branch,
            branch_cache_start_step=self.branch_cache_start_step,
            branch_cache_end_step=self.branch_cache_end_step,
            branch_cache_calibration_dir=self.branch_cache_calibration_dir,
            branch_cache_correction_path=self.branch_cache_correction_path,
            token_cache_ratio=self.token_cache_ratio,
            token_gate_mode=self.token_gate_mode,
            decoder_head_type=self.decoder_head_type,
            depth_head_type=self.depth_head_type,
            depth_decoder_depth=self.depth_decoder_depth,
            depth_decoder_embed_dim=self.depth_decoder_embed_dim,
            depth_decoder_num_heads=self.depth_decoder_num_heads,
            decoder_init_values=self.decoder_init_values,
            decode_chunk_size=self.decode_chunk_size,
        )

    def _setup_finetune(self):
        """Freeze parameters according to ``finetune_mode``."""
        for param in self.model.parameters():
            param.requires_grad = False

        if self.finetune_mode == "depth_output":
            for param in self.model.depth_decoder.output_stage_parameters():
                param.requires_grad = True
        elif self.finetune_mode == "depth_output_final":
            if not isinstance(self.model.depth_decoder, DecoderHead) or self.model.depth_decoder.head_type != "conv":
                raise ValueError("depth_output_final requires a convolutional depth decoder")
            for param in self.model.depth_decoder.output_block[-1].parameters():
                param.requires_grad = True
        elif self.finetune_mode == "depth_decoder":
            for param in self.model.depth_decoder.parameters():
                param.requires_grad = True
        elif self.finetune_mode == "depth_decoder_recurrent":
            for param in self.model.depth_decoder.parameters():
                param.requires_grad = True
            for param in self.model.recurrent_blocks.parameters():
                param.requires_grad = True
        elif self.finetune_mode == "token_gate":
            if self.model.token_gate_mode == "none":
                raise ValueError("finetune_mode='token_gate' requires model.token_gate_mode='token' or 'scalar'")
            for block in self.model.recurrent_blocks:
                if block.global_token_gate is None:
                    raise ValueError("A recurrent block has no configured global_token_gate")
                for param in block.global_token_gate.parameters():
                    param.requires_grad = True
        elif self.finetune_mode == "all_heads":
            for module in self._head_modules():
                for param in module.parameters():
                    param.requires_grad = True

        n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"finetune_mode='{self.finetune_mode}': {n_trainable:,} / {n_total:,} params trainable "
            f"({100 * n_trainable / n_total:.1f}%)"
        )

    def _head_modules(self):
        """Yield all decoder head modules (ray, depth, camera)."""
        yield self.model.ray_decoder
        yield self.model.depth_decoder
        if self.model.camera_head is not None:
            yield self.model.camera_head

    def load_pretrained(self, *args, **kwargs):
        missing_keys, unexpected_keys = super().load_pretrained(*args, **kwargs)
        if self.finetune_mode is not None:
            logger.info(
                f"finetune_mode='{self.finetune_mode}': checkpoint loaded, "
                "mismatched head keys (if any) left randomly initialized"
            )
        if self.reset_depth_decoder_transformer:
            depth_output_missing = any(
                k.startswith("depth_decoder.upsample_blocks.") or k.startswith("depth_decoder.output_block.")
                for k in missing_keys
            )
            if not depth_output_missing:
                logger.info(
                    "reset_depth_decoder_transformer=True: checkpoint already contains "
                    "depth decoder output stage weights, skipping front-end reinit."
                )
            elif isinstance(self.model.depth_decoder, DecoderHead):
                self.model.depth_decoder.reinit_transformer_front_end()
                logger.info(
                    "reset_depth_decoder_transformer=True: reinitialized depth_decoder "
                    "proj_in / blocks / norm (output stage unchanged from checkpoint load)."
                )
            else:
                logger.warning(
                    "reset_depth_decoder_transformer=True ignored: depth_decoder is a "
                    f"{type(self.model.depth_decoder).__name__}, not a DecoderHead."
                )
        return missing_keys, unexpected_keys

    def _get_param_groups(self):
        if self.finetune_mode == "depth_output":
            return {
                "depth_decoder_output": list(self.model.depth_decoder.output_stage_parameters()),
            }
        if self.finetune_mode == "depth_decoder":
            return {"depth_decoder": list(self.model.depth_decoder.parameters())}
        if self.finetune_mode == "depth_decoder_recurrent":
            return {
                "depth_decoder": list(self.model.depth_decoder.parameters()),
                "recurrent_blocks": list(self.model.recurrent_blocks.parameters()),
            }
        if self.finetune_mode == "token_gate":
            return {
                "token_gate": [
                    param
                    for block in self.model.recurrent_blocks
                    for param in block.global_token_gate.parameters()
                ]
            }
        if self.finetune_mode == "all_heads":
            pg = {
                "ray_decoder": list(self.model.ray_decoder.parameters()),
                "depth_decoder": list(self.model.depth_decoder.parameters()),
            }
            if self.model.camera_head is not None:
                pg["camera_head"] = list(self.model.camera_head.parameters())
            return pg
        pg = {
            "patch_embed": list(self.model.patch_embed_encoder.parameters()),
            "recurrent_blocks": list(self.model.recurrent_blocks.parameters()),
            "camera_token": [self.model.camera_token],
            "register_token": [self.model.register_token],
            "ray_decoder": list(self.model.ray_decoder.parameters()),
            "depth_decoder": list(self.model.depth_decoder.parameters()),
        }
        if self.model.camera_head is not None:
            pg["camera_head"] = list(self.model.camera_head.parameters())
        return pg

    def train_step(self, batch, step, accelerator):
        H, W = batch[DataField.IMAGES].shape[-2:]
        batch[DataField.WORLD_RAYS] = compute_world_rays(
            batch[DataField.EXTRINSICS_C2W],
            batch[DataField.INTRINSICS],
            H,
            W,
        )
        aux_weight = self.loop_deep_supervision_weight
        view_consistency_weight = self.loop_view_subset_consistency_weight
        if self.loop_deep_supervision_decay_start_step is not None:
            decay_start = self.loop_deep_supervision_decay_start_step
            decay_end = self.loop_deep_supervision_decay_end_step
            current_step = int(step)
            if current_step >= decay_end:
                aux_weight = 0.0
            elif current_step > decay_start:
                progress = (current_step - decay_start) / (decay_end - decay_start)
                aux_weight *= 1.0 - progress
        core = self.model
        captured = {}
        hooks = []
        original_sample_k = None
        sampled_k = {}
        if aux_weight > 0:
            if core.k_sampling != "linspace":
                raise ValueError("loop deep supervision currently requires k_sampling='linspace'")
            if getattr(core, "solv3r_state_adapter", None) is not None:
                raise ValueError("loop deep supervision is not yet combined with Solv3R state adapters")
        if aux_weight > 0 or view_consistency_weight > 0:
            original_sample_k = core._sample_K

            def sample_k_with_targets(rng):
                sampled = int(original_sample_k(rng))
                sampled_k["value"] = sampled
                if aux_weight > 0:
                    target = int(round((sampled - 1) * self.loop_deep_supervision_fraction))
                    core._loop_deep_supervision_target_step = min(max(target, 0), sampled - 1)
                return sampled

            core._sample_K = sample_k_with_targets
            if aux_weight > 0:
                def capture_loop_state(module, args, kwargs, output):
                    if (kwargs.get("step_idx") == getattr(core, "_loop_deep_supervision_target_step", None)
                            and "features" not in captured):
                        captured["features"] = output

                hooks = [
                    block.register_forward_hook(capture_loop_state, with_kwargs=True)
                    for block in core.recurrent_blocks
                ]
        try:
            predictions = core(batch, step=step)
        finally:
            for hook in hooks:
                hook.remove()
            if original_sample_k is not None:
                core._sample_K = original_sample_k

        total_loss, pbar_logs, tracker_logs = self.loss_fn(predictions, batch)
        if aux_weight > 0:
            if "features" not in captured:
                raise RuntimeError("loop deep supervision failed to capture its requested recurrent state")
            B, S = batch[DataField.IMAGES].shape[:2]
            rope_pos = core._get_rope_positions(B * S, H, W, batch[DataField.IMAGES].device)
            aux_predictions = core._decode(captured["features"], H, W, B, S, rope_pos)
            if self.loop_deep_supervision_pmap_only:
                # Isolate the auxiliary gradient to the world-pointmap objective;
                # the terminal state still uses the complete native multi-task loss.
                enabled_losses = dict(self.loss_fn._enabled)
                try:
                    if "pmap" not in enabled_losses or not enabled_losses["pmap"]:
                        raise RuntimeError("pmap-only loop supervision requires an enabled 'pmap' loss")
                    for loss_name in enabled_losses:
                        self.loss_fn.set_enabled(loss_name, loss_name == "pmap")
                    aux_loss, aux_pbar, aux_tracker = self.loss_fn(aux_predictions, batch)
                finally:
                    for loss_name, is_enabled in enabled_losses.items():
                        self.loss_fn.set_enabled(loss_name, is_enabled)
            else:
                aux_loss, aux_pbar, aux_tracker = self.loss_fn(aux_predictions, batch)
            total_loss = total_loss + aux_weight * aux_loss
            pbar_logs["loss_loop_deep_supervision"] = aux_loss.mean()
            for name, value in aux_pbar.items():
                pbar_logs[f"loop_aux_{name}"] = value
            for name, value in aux_tracker.items():
                tracker_logs[f"loop_aux_{name}"] = value
        if view_consistency_weight > 0:
            B, S = batch[DataField.IMAGES].shape[:2]
            if S < 3 or "value" not in sampled_k:
                raise RuntimeError("view-subset consistency requires at least three views and a captured loop count")
            keep = min(S - 1, max(2, int(round(S * self.loop_view_subset_consistency_fraction))))
            subset_idx = torch.randperm(S, device=batch[DataField.IMAGES].device)[:keep].sort().values
            subset_batch = {
                name: value.index_select(1, subset_idx.to(value.device))
                if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] == S
                else value
                for name, value in batch.items()
            }
            current_sample_k = core._sample_K
            core._sample_K = lambda rng: sampled_k["value"]
            try:
                subset_predictions = core(subset_batch, step=step)
            finally:
                core._sample_K = current_sample_k
            full_points = predictions["world_points"].index_select(1, subset_idx).float()
            subset_points = subset_predictions["world_points"].float()
            common_mask = batch[DataField.POINT_MASKS].index_select(1, subset_idx).bool()
            common_mask = common_mask & torch.isfinite(full_points).all(dim=-1) & torch.isfinite(subset_points).all(dim=-1)
            if int(common_mask.sum().item()) < 64:
                raise RuntimeError(f"too few valid points for view-subset consistency: {int(common_mask.sum().item())}")
            if self.loop_view_subset_consistency_sim3_align:
                def align_to_prediction(source, target):
                    transforms = []
                    with torch.no_grad():
                        for batch_idx in range(source.shape[0]):
                            valid = common_mask[batch_idx]
                            x = source[batch_idx][valid].detach().float()
                            y = target[batch_idx][valid].detach().float()
                            if x.shape[0] < 3:
                                transforms.append(None)
                                continue
                            mx, my = x.mean(dim=0), y.mean(dim=0)
                            xc, yc = x - mx, y - my
                            u, singular, vh = torch.linalg.svd(xc.transpose(0, 1) @ yc, full_matrices=False)
                            det_sign = torch.where(torch.linalg.det(u @ vh) < 0, -1.0, 1.0)
                            correction = torch.diag(torch.stack((singular.new_ones(()), singular.new_ones(()), det_sign)))
                            rotation = u @ correction @ vh
                            scale = (singular * torch.diagonal(correction)).sum() / xc.square().sum().clamp_min(1e-8)
                            translation = my - scale * (mx @ rotation)
                            transforms.append((rotation, scale, translation))
                    aligned = []
                    for batch_idx, transform in enumerate(transforms):
                        if transform is None:
                            aligned.append(source[batch_idx].float())
                        else:
                            rotation, scale, translation = transform
                            aligned.append(scale * (source[batch_idx].float() @ rotation) + translation)
                    return torch.stack(aligned, dim=0)

                full_for_loss = align_to_prediction(full_points, subset_points)
                subset_for_loss = align_to_prediction(subset_points, full_points)
            else:
                full_for_loss, subset_for_loss = full_points, subset_points
            forward = torch.nn.functional.smooth_l1_loss(
                full_for_loss, subset_points.detach(), beta=0.01, reduction="none"
            ).mean(dim=-1)
            backward = torch.nn.functional.smooth_l1_loss(
                subset_for_loss, full_points.detach(), beta=0.01, reduction="none"
            ).mean(dim=-1)
            consistency_loss = 0.5 * (forward[common_mask].mean() + backward[common_mask].mean())
            total_loss = total_loss + view_consistency_weight * consistency_loss
            pbar_logs["loss_view_subset_consistency"] = consistency_loss.detach()
            pbar_logs["view_subset_consistency_weight"] = total_loss.new_tensor(view_consistency_weight)
            pbar_logs["view_subset_kept_views"] = total_loss.new_tensor(keep)
            pbar_logs["view_subset_sim3_aligned"] = total_loss.new_tensor(float(self.loop_view_subset_consistency_sim3_align))
        if self.loop_deep_supervision_decay_start_step is not None:
            pbar_logs["loop_deep_supervision_weight"] = total_loss.new_tensor(aux_weight)
        return total_loss, pbar_logs, tracker_logs, predictions

    @force_fp32
    def _postprocess_predictions(self, batch, predictions):
        H, W = batch[DataField.IMAGES].shape[-2:]
        rays = predictions["rays"]
        depth_conf = predictions["depth_conf"]
        pose_conf = depth_conf if self.use_depth_conf_for_pose else torch.ones_like(depth_conf)
        extrinsics_c2w, intrinsics = rays_to_pose(rays, pose_conf, H, W, self.patch_size)
        cameras = [extri_intri_to_cameras(e, i, (H, W)) for e, i in zip(extrinsics_c2w, intrinsics, strict=False)]
        preds = {
            PredictionField.CAMERAS: cameras,
            PredictionField.DEPTHS: predictions["depth"].squeeze(-1),
            PredictionField.DEPTHS_CONF: depth_conf,
        }
        preds["intrinsics"] = intrinsics
        # ``predictions["world_points"]`` is the training-style direct compose
        # ``ray_origin + ray_direction * depth`` (computed in the model decoder)
        # and is always exposed under ``WORLD_POINTS_DIRECT``. The default
        # ``WORLD_POINTS`` goes through the fitted pose; the
        # ``world_points_from_rays`` flag overrides ``WORLD_POINTS`` to use the
        # same rays+depth value (and skips the unprojection).
        rays_world_points = predictions["world_points"]
        if self.world_points_from_rays:
            preds[PredictionField.WORLD_POINTS] = rays_world_points
        else:
            unproj_world_points, _, _ = depth_to_world_coords_points(
                preds[PredictionField.DEPTHS], extrinsics_c2w, intrinsics
            )
            preds[PredictionField.WORLD_POINTS] = unproj_world_points
        preds[PredictionField.WORLD_POINTS_DIRECT] = rays_world_points
        preds[PredictionField.WORLD_POINTS_DIRECT_CONF] = predictions["world_points_conf"]
        return preds

    def predict(self, batch, accelerator):
        return self._postprocess_predictions(batch, self.model(batch))
