"""PVGT-style per-head RGB sub-patch cells for DVLT shared Global loops."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PVGTLoopCells(nn.Module):
    """RGB cell stream with per-head Q/K/V deltas and optional recurrent writeback."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        head_dim: int,
        mode: str,
        seed: int,
        cell_dim: int = 32,
        cell_rows: int = 3,
        cell_cols: int = 4,
        writeback_scale: float = 1.0,
        active_steps: tuple[int, ...] | None = None,
        use_pvgt_norms: bool = False,
        qkv_residual_budget: float | None = None,
        writeback_rule: str = "additive",
        memory_radius: float = 1.0,
        relaxation_lambda: float = 1.0,
        use_depth_readout: bool = False,
        depth_readout_residual_budget: float | None = None,
        use_local_geometry_aux: bool = False,
        use_patch_context: bool = False,
        context_residual_budget: float = 0.10,
        cell_input_mode: str = "pooled_rgb",
    ) -> None:
        super().__init__()
        if mode not in {"patch_only", "static", "recurrent", "shuffled_recurrent"}:
            raise ValueError(f"unknown PVGT cell mode {mode!r}")
        if num_heads != cell_rows * cell_cols:
            raise ValueError(f"PVGT cells require one cell per head: {num_heads=} != {cell_rows}x{cell_cols}")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.seed = int(seed)
        self.head_dim = int(head_dim)
        self.mode = mode
        self.cell_dim = int(cell_dim)
        self.cell_rows = int(cell_rows)
        self.cell_cols = int(cell_cols)
        self.writeback_scale = float(writeback_scale)
        if not 0.0 <= self.writeback_scale <= 1.0:
            raise ValueError(f"writeback_scale must lie in [0, 1], got {self.writeback_scale}")
        self.active_steps = None if active_steps is None else frozenset(int(x) for x in active_steps)
        self.use_pvgt_norms = bool(use_pvgt_norms)
        self.qkv_residual_budget = None if qkv_residual_budget is None else float(qkv_residual_budget)
        if self.qkv_residual_budget is not None and not 0.0 < self.qkv_residual_budget <= 1.0:
            raise ValueError(f"qkv_residual_budget must lie in (0, 1], got {self.qkv_residual_budget}")
        if writeback_rule not in {"additive", "anchored_relaxation", "normalized_additive"}:
            raise ValueError(f"unknown cell writeback rule {writeback_rule!r}")
        if writeback_rule in {"anchored_relaxation", "normalized_additive"} and (mode not in {"recurrent", "shuffled_recurrent"} or active_steps is None):
            raise ValueError(f"{writeback_rule} requires recurrent mode and explicit active_steps")
        self.writeback_rule = writeback_rule
        self.memory_radius = float(memory_radius)
        self.relaxation_lambda = float(relaxation_lambda)
        self.memory_intervention = "full"
        self.qkv_memory_intervention = "full"
        self.depth_memory_intervention = "full"
        self.memory_read_scale = 1.0
        if self.memory_radius <= 0.0 or self.relaxation_lambda <= 0.0:
            raise ValueError("memory_radius and relaxation_lambda must be positive")
        if cell_input_mode not in {"pooled_rgb", "subpixel_grid"}:
            raise ValueError(f"unknown cell input mode {cell_input_mode!r}")
        self.cell_input_mode = cell_input_mode
        pixel_input_dim = 5 if cell_input_mode == "pooled_rgb" else 50
        self.pixel_input_norm = nn.LayerNorm(pixel_input_dim) if self.use_pvgt_norms else nn.Identity()
        self.state_norm = nn.LayerNorm(cell_dim) if self.use_pvgt_norms else nn.Identity()
        self.condition_norm = nn.LayerNorm(2 * cell_dim) if self.use_pvgt_norms else nn.Identity()
        self.head_output_norm = nn.LayerNorm(head_dim) if self.use_pvgt_norms else nn.Identity()
        self.use_depth_readout = bool(use_depth_readout)
        self.depth_readout_residual_budget = (
            None if depth_readout_residual_budget is None else float(depth_readout_residual_budget)
        )
        if self.depth_readout_residual_budget is not None and not 0.0 < self.depth_readout_residual_budget <= 1.0:
            raise ValueError("depth_readout_residual_budget must lie in (0, 1]")
        self._depth_readout_budget_stats: dict[str, float] | None = None
        self.loop_depth_readout = None  # Optional zero-initialized residual head.
        self.loop_depth_gate = None  # Optional spatial gate for that head.
        self.loop_depth_mlp = None  # Optional direction-changing patchwise residual.
        self.loop_depth_mlp_source = "last"
        self.loop_depth_gate_source = "last"
        self.loop_depth_readout_source = "last"  # Matched static-anchor control uses "anchor".
        self.depth_readout = (
            nn.Linear(num_heads * cell_dim, embed_dim, bias=False)
            if self.use_depth_readout else None
        )
        if self.depth_readout is not None:
            nn.init.zeros_(self.depth_readout.weight)
        self.use_local_geometry_aux = bool(use_local_geometry_aux)
        self.local_geometry_head = (
            nn.Linear(cell_dim, 1, bias=True) if self.use_local_geometry_aux else None
        )
        if self.local_geometry_head is not None:
            nn.init.zeros_(self.local_geometry_head.weight)
            nn.init.zeros_(self.local_geometry_head.bias)
        self.pixel_encoder = nn.Sequential(
            nn.Linear(pixel_input_dim, 128 if cell_input_mode == "subpixel_grid" else cell_dim),
            nn.GELU(),
            nn.Linear(128 if cell_input_mode == "subpixel_grid" else cell_dim, cell_dim),
        )
        self.use_patch_context = bool(use_patch_context)
        self.context_residual_budget = float(context_residual_budget)
        if not 0.0 < self.context_residual_budget <= 1.0:
            raise ValueError('context residual budget must lie in (0, 1]')
        self.context_intervention = 'aligned'
        self.patch_context_projection = (
            nn.Sequential(nn.Linear(embed_dim, 32, bias=False), nn.GELU(),
                          nn.Linear(32, num_heads * cell_dim, bias=False))
            if self.use_patch_context else None
        )
        if self.patch_context_projection is not None:
            nn.init.zeros_(self.patch_context_projection[-1].weight)
        self.patch_to_head = nn.Linear(embed_dim, num_heads * cell_dim, bias=False)
        self.cell_projection = nn.Parameter(torch.eye(cell_dim).expand(num_heads, -1, -1).clone())
        self.qkv_projection = nn.Parameter(torch.zeros(num_heads, 2 * cell_dim, 3 * head_dim))
        self.register_buffer(
            "_qkv_axis_mask", torch.ones(num_heads, 3 * head_dim), persistent=False
        )
        self.qkv_axis_mode = "all"
        self.writeback_projection = nn.Parameter(torch.zeros(num_heads, head_dim, cell_dim))

        generator = torch.Generator(device="cpu").manual_seed(int(seed) + 17011)
        permutation = torch.arange(num_heads)
        if mode == "shuffled_recurrent":
            for _ in range(100):
                candidate = torch.randperm(num_heads, generator=generator)
                if bool((candidate != torch.arange(num_heads)).all()):
                    permutation = candidate
                    break
            else:
                raise RuntimeError("could not construct a cell/head derangement")
        self.register_buffer("cell_to_head_permutation", permutation, persistent=True)
        self._state: Tensor | None = None
        self._anchor: Tensor | None = None
        self._memory: Tensor | None = None
        self._initial_state: Tensor | None = None
        self._runtime_stats: dict[int, dict[str, Tensor]] = {}
        self._trace_enabled = False
        self._trace_records: list[dict] = []
        self._trace_current: dict | None = None
        self._spatial_shuffle_rollout = 0
        self._spatial_shuffle_indices: Tensor | None = None
        self._spatial_shuffle_shape: tuple[int, int, int] | None = None
        object.__setattr__(self, "_q_norm_ref", None)
        object.__setattr__(self, "_k_norm_ref", None)
        self._debug: dict = {}

    def start_trace(self) -> None:
        self._trace_enabled = True
        self._trace_records = []
        self._trace_current = None

    def finish_trace(self) -> list[dict]:
        self._finalize_trace_sample()
        self._trace_enabled = False
        return list(self._trace_records)

    @staticmethod
    def _trace_distribution(value: Tensor | None) -> dict:
        if value is None:
            return {}
        flat = value.detach().float().reshape(-1)
        flat = flat[torch.isfinite(flat)]
        if flat.numel() == 0:
            return {}
        q = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], device=flat.device))
        return {
            "mean": float(flat.mean().cpu()),
            "p10": float(q[0].cpu()),
            "p50": float(q[1].cpu()),
            "p90": float(q[2].cpu()),
        }

    def _trace_read_state(self, step: int, normalized_state: Tensor, patch_mask: Tensor) -> None:
        if not self._trace_enabled or self._trace_current is None or self._anchor is None:
            return
        normalized_anchor = self.state_norm(self._anchor.float())
        state = normalized_state[:, patch_mask].detach().float()
        anchor = normalized_anchor[:, patch_mask].detach().float()
        cosine = F.cosine_similarity(state, anchor, dim=-1).flatten().cpu()
        delta_ratio = (
            (state - anchor).norm(dim=-1) / anchor.norm(dim=-1).clamp_min(1e-8)
        ).flatten().cpu()
        self._trace_current.setdefault("ln_cell_anchor_cosine", {})[int(step)] = cosine
        self._trace_current.setdefault("ln_cell_anchor_delta_ratio", {})[int(step)] = delta_ratio

    def _trace_postnorm_qk(
        self, step: int, original: Tensor, updated: Tensor, patch_mask: Tensor
    ) -> None:
        if not self._trace_enabled or self._trace_current is None:
            return
        q_norm = self._q_norm_ref
        k_norm = self._k_norm_ref
        if q_norm is None or k_norm is None:
            return
        with torch.no_grad():
            for name, component, norm_layer in (("q", 0, q_norm), ("k", 1, k_norm)):
                base = norm_layer(original[component].detach().float())[:, :, patch_mask]
                changed = norm_layer(updated[component].detach().float())[:, :, patch_mask]
                cosine = F.cosine_similarity(changed, base, dim=-1).flatten().cpu()
                delta_ratio = (
                    (changed - base).norm(dim=-1) / base.norm(dim=-1).clamp_min(1e-8)
                ).flatten().cpu()
                self._trace_current.setdefault(f"postnorm_{name}_cosine", {})[int(step)] = cosine
                self._trace_current.setdefault(f"postnorm_{name}_delta_ratio", {})[int(step)] = delta_ratio

    def _trace_candidate(self, candidate: Tensor, patch_mask: Tensor) -> None:
        if not self._trace_enabled or self._trace_current is None or self._anchor is None:
            return
        current = self._trace_current
        values = candidate[:, patch_mask].detach().float()
        anchor = self._anchor[:, patch_mask].detach().float()
        norms = values.norm(dim=-1)
        if current.get("candidate_sum") is None:
            current["candidate_sum"] = torch.zeros_like(values)
            current["candidate_norm_sum"] = torch.zeros_like(norms)
            current["candidate_anchor_norm"] = anchor.norm(dim=-1)
        current["candidate_sum"] = current["candidate_sum"] + values
        current["candidate_norm_sum"] = current["candidate_norm_sum"] + norms
        previous = current.get("candidate_previous")
        if previous is not None:
            adjacent = F.cosine_similarity(values, previous, dim=-1).flatten().cpu()
            current.setdefault("candidate_adjacent_cosine", []).append(adjacent)
        current["candidate_previous"] = values
        current["candidate_writes"] = int(current.get("candidate_writes", 0)) + 1

    def _finalize_trace_sample(self) -> None:
        current = self._trace_current
        if not self._trace_enabled or current is None:
            return
        writes = int(current.get("candidate_writes", 0))
        result = {
            "effective_candidate_writes": writes,
            "runtime_stats": self.summary(),
        }
        candidate_sum = current.get("candidate_sum")
        candidate_norm_sum = current.get("candidate_norm_sum")
        anchor_norm = current.get("candidate_anchor_norm")
        if writes > 0 and candidate_sum is not None:
            amplitude = candidate_norm_sum / (writes * anchor_norm.clamp_min(1e-8))
            coherence = candidate_sum.norm(dim=-1) / candidate_norm_sum.clamp_min(1e-8)
            result["candidate_amplitude_A"] = self._trace_distribution(amplitude)
            result["candidate_direction_coherence_C"] = self._trace_distribution(coherence)
            last = current.get("candidate_previous")
            if last is not None:
                full = candidate_sum / writes
                full_norm = full.norm(dim=-1)
                last_norm = last.norm(dim=-1)
                result["last_to_full_norm_ratio"] = self._trace_distribution(
                    last_norm / full_norm.clamp_min(1e-8)
                )
                result["last_full_cosine"] = self._trace_distribution(
                    F.cosine_similarity(last, full, dim=-1)
                )
                result["last_to_anchor_norm_ratio"] = self._trace_distribution(
                    last_norm / anchor_norm.clamp_min(1e-8)
                )
            if current.get("candidate_adjacent_cosine"):
                result["candidate_adjacent_cosine"] = self._trace_distribution(
                    torch.cat(current["candidate_adjacent_cosine"])
                )
            if self._memory is not None and self._anchor is not None:
                memory = self._memory[:, self._patch_mask].detach().float()
                anchor = self._anchor[:, self._patch_mask].detach().float()
                memory_ratio = memory.norm(dim=-1) / anchor.norm(dim=-1).clamp_min(1e-8)
                result["final_memory_to_anchor_ratio"] = self._trace_distribution(memory_ratio)
        for key in (
            "ln_cell_anchor_cosine", "ln_cell_anchor_delta_ratio",
            "postnorm_q_cosine", "postnorm_q_delta_ratio",
            "postnorm_k_cosine", "postnorm_k_delta_ratio",
        ):
            if key in current:
                result[key] = {
                    str(step): self._trace_distribution(values)
                    for step, values in sorted(current[key].items())
                }
        self._trace_records.append(result)
        self._trace_current = None

    def reset_runtime(self) -> None:
        self._finalize_trace_sample()
        self._spatial_shuffle_rollout += 1
        self._spatial_shuffle_indices = None
        self._spatial_shuffle_shape = None
        self._state = None
        self._anchor = None
        self._memory = None
        self._last_candidate = None
        self._previous_candidate = None
        self._initial_state = None
        self._runtime_stats = {}
        self._depth_readout_budget_stats = None
        self._debug = {"add_qkv_calls": 0, "writeback_calls": 0}

    def clear_state(self) -> None:
        self._state = None
        self._anchor = None
        self._memory = None
        self._last_candidate = None
        self._previous_candidate = None
        self._initial_state = None

    @staticmethod
    def _validate_memory_intervention(mode: str) -> None:
        if mode not in {"full", "reset", "last", "last_equal_norm", "full_last_norm", "spatial_roll", "spatial_shuffle", "last_shuffle", "previous", "blend_half", "extrap_half", "extrap_one"}:
            raise ValueError(f"unknown memory intervention {mode!r}")

    def set_qkv_axis_mode(self, mode: str) -> None:
        """Select which projected Q/K/V components may receive PVGT cell deltas."""
        if mode not in {"all", "qk_only", "v_only"}:
            raise ValueError(f"unknown QKV axis mode {mode!r}")
        with torch.no_grad():
            self._qkv_axis_mask.zero_()
            if mode == "all":
                self._qkv_axis_mask.fill_(1.0)
            elif mode == "qk_only":
                self._qkv_axis_mask[..., :2 * self.head_dim] = 1.0
            else:
                self._qkv_axis_mask[..., 2 * self.head_dim:] = 1.0
        self.qkv_axis_mode = mode

    def set_memory_intervention(self, mode: str) -> None:
        """Apply the same frozen cell-memory intervention to QKV and decoder reads."""
        self.set_memory_path_interventions(mode, mode)
        self.memory_intervention = mode

    def set_memory_path_interventions(self, qkv_mode: str, depth_mode: str) -> None:
        """Control recurrent QKV reads and final depth-decoder reads independently."""
        self._validate_memory_intervention(qkv_mode)
        self._validate_memory_intervention(depth_mode)
        if any(mode != "full" for mode in (qkv_mode, depth_mode)) and self.writeback_rule not in {
            "anchored_relaxation", "normalized_additive"
        }:
            raise RuntimeError("memory interventions require an anchored recurrent state rule")
        self.qkv_memory_intervention = qkv_mode
        self.depth_memory_intervention = depth_mode
        self.memory_intervention = (
            qkv_mode if qkv_mode == depth_mode else f"qkv={qkv_mode},depth={depth_mode}"
        )

    def set_memory_read_scale(self, scale: float) -> None:
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError(f"memory read scale must lie in [0, 1], got {scale}")
        self.memory_read_scale = scale

    def _state_for_read(
        self, tokens_per_view: int, special_tokens: int, intervention: str | None = None
    ) -> Tensor:
        mode = self.memory_intervention if intervention is None else intervention
        self._validate_memory_intervention(mode)
        if self._state is None:
            raise RuntimeError("PVGT cells were not initialized from the current input images")
        if self._memory is None:
            return self._state
        if self._anchor is None:
            raise RuntimeError("memory intervention requires an RGB anchor")
        if mode == "reset":
            return self._anchor
        if mode == "full":
            if self.memory_read_scale == 1.0:
                return self._state
            return self._anchor + self.memory_read_scale * self._memory
        if mode == "last":
            if self._last_candidate is None:
                return self._anchor
            return self._anchor + self.memory_read_scale * self._last_candidate
        if mode in {"previous", "blend_half", "extrap_half", "extrap_one"}:
            if self._last_candidate is None or self._previous_candidate is None:
                return self._anchor
            previous = self._previous_candidate
            last = self._last_candidate
            if mode == "previous":
                candidate = previous
            elif mode == "blend_half":
                candidate = 0.5 * (last + previous)
            elif mode == "extrap_half":
                candidate = last + 0.5 * (last - previous)
            else:
                candidate = last + (last - previous)
            return self._anchor + self.memory_read_scale * candidate
        if mode == "last_equal_norm":
            if self._last_candidate is None:
                return self._anchor
            last = self._last_candidate.float()
            full = self._memory.float()
            ratio = full.norm(dim=-1, keepdim=True) / last.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            matched = (last * ratio).to(self._anchor.dtype)
            return self._anchor + self.memory_read_scale * matched
        if mode == "full_last_norm":
            if self._last_candidate is None:
                return self._anchor
            last = self._last_candidate.float()
            full = self._memory.float()
            ratio = last.norm(dim=-1, keepdim=True) / full.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            matched = (full * ratio).to(self._anchor.dtype)
            return self._anchor + self.memory_read_scale * matched
        source_memory = self._last_candidate if mode == "last_shuffle" else self._memory
        if source_memory is None:
            return self._anchor
        batch, token_count, heads, dim = source_memory.shape
        if token_count % tokens_per_view:
            raise ValueError(f"token count {token_count} is not divisible by {tokens_per_view=}")
        views = token_count // tokens_per_view
        if not 0 <= special_tokens < tokens_per_view:
            raise ValueError(f"invalid {special_tokens=} for {tokens_per_view=}")
        shaped = source_memory.reshape(batch, views, tokens_per_view, heads, dim)
        special = shaped[:, :, :special_tokens]
        patches = shaped[:, :, special_tokens:]
        if mode == "spatial_roll":
            changed_patches = patches.roll(shifts=1, dims=2)
        elif mode in {"spatial_shuffle", "last_shuffle", "previous", "blend_half", "extrap_half", "extrap_one"}:
            patch_count = patches.shape[2]
            cache_shape = (batch, views, patch_count)
            if self._spatial_shuffle_indices is None or self._spatial_shuffle_shape != cache_shape:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(
                    (self.seed + 1_000_003 * self._spatial_shuffle_rollout) % (2**63 - 1)
                )
                permutation = torch.stack([
                    torch.randperm(patch_count, generator=generator)
                    for _ in range(batch * views)
                ]).reshape(batch, views, patch_count)
                self._spatial_shuffle_indices = permutation.to(device=source_memory.device)
                self._spatial_shuffle_shape = cache_shape
            gather_index = self._spatial_shuffle_indices[..., None, None].expand_as(patches)
            changed_patches = patches.gather(dim=2, index=gather_index)
        else:
            raise RuntimeError(f"unexpected memory intervention {mode!r}")
        changed_memory = torch.cat((special, changed_patches), dim=2).reshape_as(source_memory)
        return self._anchor + self.memory_read_scale * changed_memory

    def depth_features_for_decode(
        self, features: Tensor, batch_size: int, views: int, special_tokens: int
    ) -> Tensor:
        """Add the current cell state to patch features consumed by the depth decoder."""
        if self.depth_readout is None:
            raise RuntimeError("cell-to-depth readout is disabled")
        if features.ndim != 3 or features.shape[0] != batch_size * views:
            raise ValueError(
                f"depth features must be [B*S,N,D], got {tuple(features.shape)} for "
                f"{batch_size=} {views=}"
            )
        tokens_per_view, embed_dim = features.shape[1:]
        if embed_dim != self.embed_dim:
            raise ValueError(f"depth feature dim {embed_dim} != adapter dim {self.embed_dim}")
        state = self._state_for_read(
            tokens_per_view, special_tokens, intervention=self.depth_memory_intervention
        )
        if state.shape[:2] != (batch_size, views * tokens_per_view):
            raise ValueError(
                f"cell state {tuple(state.shape)} does not match decoder input "
                f"{batch_size=} {views=} {tokens_per_view=}"
            )
        state = state.reshape(
            batch_size * views, tokens_per_view, self.num_heads, self.cell_dim
        )
        patch_mask = (
            torch.arange(tokens_per_view, device=features.device) >= int(special_tokens)
        )
        with torch.autocast(device_type=features.device.type, enabled=False):
            normalized = self.state_norm(state.float())
            cell_features = normalized.reshape(batch_size * views, tokens_per_view, -1)
            delta = F.linear(cell_features, self.depth_readout.weight.float(), bias=None)
            delta = delta * patch_mask.view(1, tokens_per_view, 1)
            if self.loop_depth_readout is not None and self.depth_memory_intervention == "last":
                if self.loop_depth_readout_source == "last":
                    source = self._last_candidate
                elif self.loop_depth_readout_source == "anchor":
                    source = self._anchor
                else:
                    raise ValueError(self.loop_depth_readout_source)
                if source is None:
                    raise RuntimeError("extra depth readout source is unavailable")
                candidate = source.reshape(
                    batch_size * views, tokens_per_view, self.num_heads, self.cell_dim
                ).float()
                loop_features = self.state_norm(candidate).reshape(
                    batch_size * views, tokens_per_view, -1
                )
                loop_delta = F.linear(
                    loop_features, self.loop_depth_readout.weight.float(), bias=None
                )
                if self.loop_depth_gate is not None:
                    if self.loop_depth_gate_source == "last":
                        gate_input = loop_features
                    elif self.loop_depth_gate_source == "anchor":
                        if self._anchor is None:
                            raise RuntimeError("anchor unavailable for gate")
                        anchor = self._anchor.reshape(
                            batch_size * views, tokens_per_view, self.num_heads, self.cell_dim
                        ).float()
                        gate_input = self.state_norm(anchor).reshape(batch_size * views, tokens_per_view, -1)
                    else:
                        raise ValueError(self.loop_depth_gate_source)
                    gate = 1.0 + 0.5 * torch.tanh(self.loop_depth_gate(gate_input))
                    loop_delta = loop_delta * gate
                if self.loop_depth_mlp is not None:
                    if self.loop_depth_mlp_source == "last":
                        mlp_input = loop_features
                    elif self.loop_depth_mlp_source == "anchor":
                        if self._anchor is None:
                            raise RuntimeError("anchor unavailable for depth mlp")
                        anchor = self._anchor.reshape(
                            batch_size * views, tokens_per_view, self.num_heads, self.cell_dim
                        ).float()
                        mlp_input = self.state_norm(anchor).reshape(batch_size * views, tokens_per_view, -1)
                    else:
                        raise ValueError(self.loop_depth_mlp_source)
                    loop_delta = loop_delta + self.loop_depth_mlp(mlp_input)
                delta = delta + loop_delta * patch_mask.view(1, tokens_per_view, 1)
            if self.depth_readout_residual_budget is not None:
                base_norm = features.float().norm(dim=-1, keepdim=True)
                raw_norm = delta.norm(dim=-1, keepdim=True)
                limit = self.depth_readout_residual_budget * base_norm.detach()
                scale = (limit / raw_norm.detach().clamp_min(1e-8)).clamp(max=1.0)
                delta = delta * scale
                valid = patch_mask.view(1, tokens_per_view, 1).expand_as(raw_norm)
                valid_count = valid.sum().clamp_min(1)
                raw_ratio = raw_norm.detach() / base_norm.detach().clamp_min(1e-8)
                used_ratio = delta.detach().norm(dim=-1, keepdim=True) / base_norm.detach().clamp_min(1e-8)
                saturated = (raw_norm.detach() > limit) & valid
                self._depth_readout_budget_stats = {
                    "budget_fraction": float(self.depth_readout_residual_budget),
                    "saturated_fraction": float((saturated.sum() / valid_count).cpu()),
                    "raw_delta_ratio_mean": float(((raw_ratio * valid).sum() / valid_count).cpu()),
                    "used_delta_ratio_mean": float(((used_ratio * valid).sum() / valid_count).cpu()),
                    "used_delta_ratio_max": float((used_ratio * valid).amax().cpu()),
                }
        return features + delta.to(dtype=features.dtype)

    def _record(self, step: int, name: str, value: Tensor) -> None:
        values = self._runtime_stats.setdefault(int(step), {})
        values[name] = values.get(name, value.detach().new_zeros(())) + value.detach().float()
        count_name = f"{name}_count"
        values[count_name] = values.get(count_name, value.detach().new_zeros(())) + 1.0

    def set_context_intervention(self, mode: str) -> None:
        if mode not in {'aligned', 'spatial_roll', 'zero'}:
            raise ValueError(f'unknown patch-context intervention: {mode}')
        self.context_intervention = mode

    def initialize(self, images: Tensor, patch_size: int, special_tokens: int,
                   patch_tokens: Tensor | None = None) -> None:
        """Build [B, views*tokens_per_view, heads, cell_dim] from RGB sub-patches."""
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError(f"expected images [B,S,3,H,W], got {tuple(images.shape)}")
        batch, views, _, height, width = images.shape
        if height % patch_size or width % patch_size:
            raise ValueError(f"image {(height, width)} must divide by patch size {patch_size}")
        grid_h, grid_w = height // patch_size, width // patch_size
        patch_count = grid_h * grid_w
        patches = (
            images.unfold(-2, patch_size, patch_size)
            .unfold(-2, patch_size, patch_size)
            .permute(0, 1, 3, 4, 2, 5, 6)
            .reshape(batch * views * patch_count, 3, patch_size, patch_size)
        )
        if self.cell_input_mode == "pooled_rgb":
            cells = F.adaptive_avg_pool2d(
                patches.float(), output_size=(self.cell_rows, self.cell_cols)
            ).permute(0, 2, 3, 1).reshape(-1, self.num_heads, 3)
        else:
            # Preserve the ordered 4x4 RGB samples within each cell, adapting
            # PVGT's 16-pixel patch layout to DVLT's 14-pixel patch.
            sampled = F.adaptive_avg_pool2d(
                patches.float(), output_size=(self.cell_rows * 4, self.cell_cols * 4)
            )
            cells = sampled.reshape(
                -1, 3, self.cell_rows, 4, self.cell_cols, 4
            ).permute(0, 2, 4, 1, 3, 5).reshape(-1, self.num_heads, 48)
        y = torch.arange(self.cell_rows, device=images.device, dtype=torch.float32) + 0.5
        x = torch.arange(self.cell_cols, device=images.device, dtype=torch.float32) + 0.5
        y = (2.0 * y / self.cell_rows - 1.0)[:, None].expand(-1, self.cell_cols)
        x = (2.0 * x / self.cell_cols - 1.0)[None, :].expand(self.cell_rows, -1)
        xy = torch.stack((x, y), dim=-1).reshape(1, self.num_heads, 2).expand(cells.shape[0], -1, -1)
        with torch.autocast(device_type=images.device.type, enabled=False):
            cell_input = self.pixel_input_norm(torch.cat((cells, xy), dim=-1).float())
            encoded = self.pixel_encoder(cell_input)
        encoded = encoded.reshape(batch, views * patch_count, self.num_heads, self.cell_dim)
        if self.patch_context_projection is not None:
            expected = (batch * views, patch_count, self.embed_dim)
            if patch_tokens is None or tuple(patch_tokens.shape) != expected:
                raise ValueError(f'patch context expects {expected}, got '
                                 f'{None if patch_tokens is None else tuple(patch_tokens.shape)}')
            context = patch_tokens.detach().float().reshape(batch, views, patch_count, self.embed_dim)
            if self.context_intervention == 'spatial_roll':
                context = context.roll(shifts=1, dims=2)
            elif self.context_intervention == 'zero':
                context = torch.zeros_like(context)
            with torch.autocast(device_type=images.device.type, enabled=False):
                context_delta = self.patch_context_projection(context).reshape(
                    batch, views * patch_count, self.num_heads, self.cell_dim)
            base_norm = encoded.float().norm(dim=-1, keepdim=True).detach()
            delta_norm = context_delta.float().norm(dim=-1, keepdim=True).detach()
            scale = (self.context_residual_budget * base_norm /
                     delta_norm.clamp_min(1e-8)).clamp(max=1.0)
            encoded = encoded + (context_delta * scale).to(encoded.dtype)
        encoded = encoded.index_select(-2, self.cell_to_head_permutation)
        if self.mode == "patch_only":
            encoded = torch.zeros_like(encoded)
        per_view = patch_count + special_tokens
        patch_view = encoded.reshape(batch, views, patch_count, self.num_heads, self.cell_dim)
        special = encoded.new_zeros(batch, views, special_tokens, self.num_heads, self.cell_dim)
        self._state = torch.cat((special, patch_view), dim=2).reshape(
            batch, views * per_view, self.num_heads, self.cell_dim
        )
        self._anchor = self._state
        self._terminal_condition = None
        self._memory = torch.zeros_like(self._state) if self.writeback_rule in {"anchored_relaxation", "normalized_additive"} else None
        self._last_candidate = None
        if self._memory is not None:
            self._state = self._anchor + self._memory
        self._initial_state = self._state.detach()
        self._runtime_stats = {}
        if self._trace_enabled:
            self._trace_current = {}

    def add_qkv(self, x: Tensor, packed_qkv: Tensor, step: int, tokens_per_view: int, special_tokens: int) -> Tensor:
        if self._state is None:
            raise RuntimeError("PVGT cells were not initialized from the current input images")
        batch, token_count, channels = x.shape
        if channels != self.embed_dim or packed_qkv.shape != (batch, token_count, 3 * channels):
            raise ValueError(f"PVGT QKV layout mismatch: x={tuple(x.shape)}, packed={tuple(packed_qkv.shape)}")
        if self._state.shape[:2] != (batch, token_count):
            raise ValueError(f"PVGT state {tuple(self._state.shape)} does not match attention input {tuple(x.shape)}")
        patch_mask = torch.arange(token_count, device=x.device).remainder(tokens_per_view) >= special_tokens
        if self.active_steps is not None and int(step) not in self.active_steps:
            return packed_qkv
        with torch.autocast(device_type=x.device.type, enabled=False):
            token_condition = torch.nn.functional.linear(
                x.float(), self.patch_to_head.weight.float(), bias=None
            ).reshape(batch, token_count, self.num_heads, self.cell_dim)
            fast = getattr(self, "_terminal_inference", False)
            if fast:
                if (not torch.is_inference_mode_enabled() or self.training or self._trace_enabled
                        or self.qkv_memory_intervention != "reset" or self._memory is None):
                    raise RuntimeError("Invalid terminal inference mode")
            if fast and self._terminal_condition is not None:
                cell_condition = self._terminal_condition
            elif self.mode == "patch_only":
                cell_condition = torch.zeros_like(token_condition)
            else:
                state_for_read = self._state_for_read(
                    tokens_per_view, special_tokens, intervention=self.qkv_memory_intervention
                )
                normalized_state = self.state_norm(state_for_read.float())
                self._trace_read_state(step, normalized_state, patch_mask)
                cell_condition = torch.einsum(
                    "bnhd,hde->bnhe", normalized_state, self.cell_projection.float()
                )
            if fast:
                self._terminal_condition = cell_condition
            condition = self.condition_norm(torch.cat((token_condition, cell_condition), dim=-1))
            qkv_weight = self.qkv_projection.float()
            delta_by_head = torch.einsum("bnhc,hco->bnho", condition, qkv_weight)
            delta_by_head = delta_by_head * self._qkv_axis_mask.view(
                1, 1, self.num_heads, 3 * self.head_dim
            )
        delta = delta_by_head.reshape(
            batch, token_count, self.num_heads, 3, self.head_dim
        ).permute(3, 0, 2, 1, 4)
        delta = delta * patch_mask.view(1, 1, 1, token_count, 1)
        original = packed_qkv.reshape(
            batch, token_count, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        if not fast:
            self._record(
                step, "qkv_pre_budget_delta_ratio",
                delta.float().norm() / original.float().norm().clamp_min(1e-8),
            )
        if self.qkv_residual_budget is not None:
            delta_fp32 = delta.float()
            original_norm = original.detach().float().norm(dim=-1, keepdim=True)
            delta_norm = delta_fp32.norm(dim=-1, keepdim=True)
            budget_scale = (
                self.qkv_residual_budget * original_norm / delta_norm.clamp_min(1e-8)
            ).clamp(max=1.0)
            if not fast:
                for component, name in enumerate(("q", "k", "v")):
                    self._record(
                        step, f"{name}_budget_saturation",
                        (budget_scale[component] < 0.999).float().mean(),
                    )
            delta = (delta_fp32 * budget_scale).to(dtype=original.dtype)
        if not fast:
            self._record(
                step, "qkv_delta_ratio",
                delta.float().norm() / original.float().norm().clamp_min(1e-8),
            )
            for component, name in enumerate(("q", "k", "v")):
                self._record(
                    step, f"{name}_delta_ratio",
                    delta[component].float().norm() / original[component].float().norm().clamp_min(1e-8),
                )
        result = original + delta.to(dtype=original.dtype)
        self._trace_postnorm_qk(step, original, result, patch_mask)
        packed_result = result.permute(1, 3, 0, 2, 4).reshape(batch, token_count, 3 * channels)
        self._debug.update({
            "add_qkv_calls": self._debug.get("add_qkv_calls", 0) + 1,
            "last_step": int(step),
            "add_grad_enabled": torch.is_grad_enabled(),
            "add_state_inference": torch.is_inference(self._state),
            "add_parameter_inference": torch.is_inference(self.qkv_projection),
            "qkv_parameter_requires_grad": bool(self.qkv_projection.requires_grad),
            "qkv_weight_requires_grad": bool(qkv_weight.requires_grad),
            "qkv_parameter_is_leaf": bool(self.qkv_projection.is_leaf),
            "condition_requires_grad": bool(condition.requires_grad),
            "delta_by_head_requires_grad": bool(delta_by_head.requires_grad),
            "delta_requires_grad": bool(delta.requires_grad),
            "packed_result_requires_grad": bool(packed_result.requires_grad),
        })
        return packed_result

    def update_from_heads(self, head_output: Tensor, step: int, tokens_per_view: int, special_tokens: int) -> None:
        if self._state is None:
            raise RuntimeError("PVGT cells were not initialized before writeback")
        if self.mode not in {"recurrent", "shuffled_recurrent"}:
            return
        if self.active_steps is not None and int(step) not in self.active_steps:
            return
        batch, heads, token_count, head_dim = head_output.shape
        if heads != self.num_heads or head_dim != self.head_dim or self._state.shape[:2] != (batch, token_count):
            raise ValueError(f"PVGT head output layout mismatch: {tuple(head_output.shape)}")
        if self.writeback_rule in {"anchored_relaxation", "normalized_additive"} and int(step) == max(self.active_steps):
            self._debug["unused_final_writebacks"] = self._debug.get("unused_final_writebacks", 0) + 1
            return
        with torch.autocast(device_type=head_output.device.type, enabled=False):
            normalized_head_output = self.head_output_norm(head_output.float())
            raw_candidate = torch.einsum(
                "bhnd,hdk->bnhk", normalized_head_output, self.writeback_projection.float()
            )
        patch_mask = torch.arange(token_count, device=head_output.device).remainder(tokens_per_view) >= special_tokens
        raw_candidate = raw_candidate * patch_mask.view(1, token_count, 1, 1)
        if self.writeback_rule in {"anchored_relaxation", "normalized_additive"}:
            if self._anchor is None or self._memory is None:
                raise RuntimeError("anchored memory was not initialized")
            effective_writebacks = len(self.active_steps) - 1
            if effective_writebacks <= 0:
                return
            candidate = self.memory_radius * torch.tanh(raw_candidate)
            self._previous_candidate = self._last_candidate
            self._last_candidate = candidate
            self._patch_mask = patch_mask
            self._trace_candidate(candidate, patch_mask)
            previous = self._memory
            if self.writeback_rule == "anchored_relaxation":
                h = 1.0 / effective_writebacks
                eta = 1.0 - torch.exp(raw_candidate.new_tensor(-self.relaxation_lambda * h))
                self._memory = (1.0 - eta) * previous + eta * candidate
                self._record(step, "relaxation_eta", eta)
            else:
                writeback_fraction = 1.0 / effective_writebacks
                self._memory = previous + writeback_fraction * candidate
                self._record(step, "normalized_additive_fraction", raw_candidate.new_tensor(writeback_fraction))
            effective_delta = self._memory - previous
            self._state = self._anchor + self._memory
            self._record(step, "writeback_delta_ratio",
                         effective_delta.float().norm() / self._state.float().norm().clamp_min(1e-8))
            self._record(step, "memory_candidate_ratio",
                         candidate.float().norm() / self._anchor.float().norm().clamp_min(1e-8))
            self._record(step, "memory_norm_ratio",
                         self._memory.float().norm() / self._anchor.float().norm().clamp_min(1e-8))
            self._record(step, "memory_linf", self._memory.float().abs().amax())
        else:
            delta = raw_candidate * self.writeback_scale
            self._record(
                step, "writeback_delta_ratio",
                delta.float().norm() / self._state.float().norm().clamp_min(1e-8),
            )
            self._state = self._state + delta
        self._debug.update({
            "writeback_calls": self._debug.get("writeback_calls", 0) + 1,
            "writeback_grad_enabled": torch.is_grad_enabled(),
            "head_output_requires_grad": bool(head_output.requires_grad),
            "updated_state_requires_grad": bool(self._state.requires_grad),
        })

    def summary(self) -> dict:
        result = {}
        for step, values in sorted(self._runtime_stats.items()):
            result[str(step)] = {}
            for name, value in values.items():
                if name.endswith("_count"):
                    continue
                count = max(float(values[f"{name}_count"].detach().cpu()), 1.0)
                result[str(step)][name] = float((value / count).detach().cpu())
        if self._state is not None and self._initial_state is not None:
            result["state_change_ratio"] = float(
                ((self._state.float() - self._initial_state.float()).norm()
                 / self._initial_state.float().norm().clamp_min(1e-8)).detach().cpu()
            )
        if self._memory is not None:
            result["memory_linf_final"] = float(self._memory.float().abs().amax().detach().cpu())
            result["memory_norm_ratio_final"] = float(
                (self._memory.float().norm() / self._anchor.float().norm().clamp_min(1e-8)).detach().cpu()
            )
        if self._depth_readout_budget_stats is not None:
            for name, value in self._depth_readout_budget_stats.items():
                result[f"depth_readout_{name}"] = value
        return result
