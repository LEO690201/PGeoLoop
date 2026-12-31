# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Depth-scaled attention blocks and recurrent AA block for the DVLT model."""

import torch
from torch import Tensor, nn

from dvlt.model_components import Attention, DropPath, LayerScale, Mlp

from .depth_scaling import ContinuousDepthScaling, IntervalDepthScaling


class TokenResidualGate(nn.Module):
    """Zero-initialized, token-local modulation of a residual update.

    The gate reads the current state, the attention update, and the recurrent
    depth-scale vector. ``scalar`` pools these descriptors over patch tokens;
    ``token`` predicts one gate per token. Special tokens are always unchanged.
    """

    def __init__(self, dim: int, mode: str = "token", proj_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        if mode not in {"token", "scalar", "token_energy"}:
            raise ValueError(f"token residual gate mode must be 'token', 'scalar', or 'token_energy', got {mode!r}")
        self.energy_preserve = mode == "token_energy"
        self.mode = "token" if self.energy_preserve else mode
        self.norm_state = nn.LayerNorm(dim)
        self.norm_update = nn.LayerNorm(dim)
        self.norm_time = nn.LayerNorm(dim)
        self.state_proj = nn.Linear(dim, proj_dim, bias=False)
        self.update_proj = nn.Linear(dim, proj_dim, bias=False)
        self.time_proj = nn.Linear(dim, proj_dim, bias=False)
        self.fc1 = nn.Linear(3 * proj_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, state: Tensor, update: Tensor, time_scale: Tensor, tokens_per_view: int, special_tokens: int):
        batch, token_count, dim = state.shape
        if token_count % tokens_per_view:
            raise ValueError(f"{token_count=} must be divisible by {tokens_per_view=}")
        if time_scale is None:
            time_scale = torch.zeros((batch, 1, dim), device=state.device, dtype=state.dtype)
        time_scale = time_scale.expand(-1, token_count, -1)
        descriptor = torch.cat(
            (
                self.state_proj(self.norm_state(state)),
                self.update_proj(self.norm_update(update)),
                self.time_proj(self.norm_time(time_scale)),
            ),
            dim=-1,
        )
        patch_mask = (
            torch.arange(token_count, device=state.device).remainder(tokens_per_view) >= special_tokens
        ).view(1, token_count, 1)
        if self.mode == "scalar":
            pooled = (descriptor * patch_mask).sum(dim=1, keepdim=True) / patch_mask.sum().clamp_min(1)
            logits = self.fc2(torch.nn.functional.gelu(self.fc1(pooled))).expand(-1, token_count, -1)
        else:
            logits = self.fc2(torch.nn.functional.gelu(self.fc1(descriptor)))
        gate = 2.0 * torch.sigmoid(logits)
        if self.energy_preserve:
            # Keep the per-view patch attention-update L2 energy fixed. This
            # makes the learned gate redistribute update magnitude spatially,
            # while the recurrent depth-scale continues to control its global
            # step size. Special tokens remain unchanged below.
            update_views = update.reshape(batch, -1, tokens_per_view, dim)[:, :, special_tokens:, :].float()
            gate_views = gate.reshape(batch, -1, tokens_per_view, 1)
            patch_gate = gate_views[:, :, special_tokens:, :].float()
            reference_energy = update_views.square().sum(dim=(2, 3), keepdim=True)
            gated_energy = (update_views * patch_gate).square().sum(dim=(2, 3), keepdim=True)
            scale = torch.sqrt(reference_energy / gated_energy.clamp_min(1e-12)).to(gate.dtype)
            gate_views = gate_views.clone()
            gate_views[:, :, special_tokens:, :] = gate_views[:, :, special_tokens:, :] * scale
            gate = gate_views.reshape(batch, token_count, 1)
        return torch.where(patch_mask, gate, torch.ones_like(gate))


class DepthScaledAttentionBlock(nn.Module):
    """Pre-norm attention + MLP with optional depth scaling and drop_path.

    gate_mode controls depth scaling behavior:
      "gated":    x += s_attn * attn(...); x += s_mlp * mlp(...); x = s_out * x
      "no_sout":  x += s_attn * attn(...); x += s_mlp * mlp(...)
      "none":     x += attn(...); x += mlp(...)

    time_mode selects the depth-scaling module (ignored when gate_mode="none"):
      "continuous": sinusoidal embedding of scalar t ∈ [0, 1]
      "interval":   sinusoidal embeddings of (t_now, t_next) concatenated
    """

    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        init_values=0.01,
        qk_norm=True,
        rope=None,
        drop_path=0.0,
        gate_mode="gated",
        time_mode="interval",
    ):
        super().__init__()
        self.gate_mode = gate_mode
        self.time_mode = time_mode
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, qk_norm=qk_norm, rope=rope
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * ffn_ratio), bias=ffn_bias)
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if gate_mode != "none":
            num_gates = 3 if gate_mode == "gated" else 2
            if time_mode == "interval":
                self.depth_scale = IntervalDepthScaling(dim, num_gates=num_gates)
            else:
                self.depth_scale = ContinuousDepthScaling(dim, num_gates=num_gates)
        else:
            self.depth_scale = None

    def forward(
        self,
        x: Tensor,
        k: Tensor = None,
        pos=None,
        cached_attn: Tensor = None,
        cached_mlp: Tensor = None,
        return_branches: bool = False,
        query_indices: Tensor = None,
        cached_attn_raw: Tensor = None,
        kv_indices: Tensor = None,
        token_gate: nn.Module = None,
        gate_tokens_per_view: int = None,
        gate_special_tokens: int = 0,
        adapter_step: int = None,
        kv_pool_size: int = 1,
        tokens_per_view: int = None,
        num_views: int = None,
        special_tokens: int = 0,
        grid_h: int = None,
        grid_w: int = None,
        loop_anchor_state: Tensor = None,
    ) -> Tensor:
        """x: (B, N, C), k: step index / t / t_pair tensor (or None to skip scaling)."""
        if self.depth_scale is not None and k is not None:
            s = self.depth_scale(k).unsqueeze(1)
            if self.gate_mode == "gated":
                s_attn, s_mlp, s_out = s.chunk(3, dim=-1)
            else:
                s_attn, s_mlp = s.chunk(2, dim=-1)
                s_out = None
        else:
            s_attn = s_mlp = s_out = None

        if cached_attn is not None:
            if adapter_step is not None and getattr(self.attn, "phase_lora", None) is not None:
                raise RuntimeError("phase-LoRA cannot be combined with a cached attention branch")
            branch = cached_attn
            raw_attn_branch = None
        else:
            normed = self.norm1(x)
            anchor_value = None
            loop_gate = getattr(self.attn, "loop_anchor_value_gate", None)
            if loop_gate is not None and loop_gate.applies(adapter_step):
                if loop_anchor_state is None or loop_anchor_state.shape != x.shape:
                    got = None if loop_anchor_state is None else tuple(loop_anchor_state.shape)
                    raise ValueError(
                        f"active loop anchor shape {got} does not match attention input {tuple(x.shape)}"
                    )
                anchor_value = self.norm1(loop_anchor_state)
            raw = self.attn(
                normed,
                pos=pos,
                block_mask=getattr(self, "inference_block_mask", None),
                query_indices=query_indices,
                cached_output=cached_attn_raw,
                kv_indices=kv_indices,
                adapter_step=adapter_step,
                loop_anchor_value=anchor_value,
                kv_pool_size=kv_pool_size,
                tokens_per_view=tokens_per_view,
                num_views=num_views,
                special_tokens=special_tokens,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            raw_attn_branch = raw
            branch = self.ls1(raw)
        attn_branch = branch
        if token_gate is not None:
            branch = branch * token_gate(x, branch, s_attn, gate_tokens_per_view, gate_special_tokens)
        if s_attn is not None:
            branch = s_attn * branch
        x = x + self.drop1(branch)

        branch = cached_mlp if cached_mlp is not None else self.ls2(self.mlp(self.norm2(x)))
        mlp_branch = branch
        if s_mlp is not None:
            branch = s_mlp * branch
        x = x + self.drop2(branch)

        if s_out is not None:
            x = s_out * x
        return (x, attn_branch, mlp_branch, raw_attn_branch) if return_branches else x


class LoopedAABlock(nn.Module):
    """Frame attention + global attention pair with optional depth scaling.

    Alternates intra-frame attention over the ``P`` per-frame tokens with
    inter-frame ("global") attention over the ``S * P`` flattened sequence.
    Built on dvlt's :class:`DepthScaledAttentionBlock`, with a
    step-conditioned depth-scaling gate.
    """

    def __init__(
        self,
        dim,
        num_heads,
        ffn_ratio=4.0,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        init_values=0.01,
        qk_norm=True,
        rope=None,
        drop_path=0.0,
        gate_mode="gated",
        time_mode="interval",
        token_gate_mode="none",
        num_special_tokens=5,
    ):
        super().__init__()
        kw = dict(
            dim=dim,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            init_values=init_values,
            qk_norm=qk_norm,
            drop_path=drop_path,
            gate_mode=gate_mode,
            time_mode=time_mode,
        )
        self.frame_attn = DepthScaledAttentionBlock(**kw, rope=rope)
        self.global_attn = DepthScaledAttentionBlock(**kw, rope=None)
        if token_gate_mode not in {"none", "token", "scalar", "token_energy"}:
            raise ValueError(
                f"token_gate_mode must be 'none', 'token', 'scalar', or 'token_energy', got {token_gate_mode!r}"
            )
        self.global_token_gate = (
            TokenResidualGate(dim, mode=token_gate_mode) if token_gate_mode != "none" else None
        )
        self.num_special_tokens = num_special_tokens
        self.capture_loop_components = False
        self.capture_loop_components_with_grad = False
        self._last_loop_component_input = None
        self._last_frame_state = None
        self.cache_calibration_enabled = False
        self.cache_correction = None

    def forward(
        self,
        x,
        k_frame,
        k_batch,
        rope_pos,
        B,
        S,
        step_idx=None,
        cache_branch=None,
        cache_start_step=None,
        cache_end_step=None,
        token_cache_ratio=None,
        global_kv_indices=None,
        token_confidence=None,
        global_kv_pool_size=None,
        global_kv_pool_grid=None,
        loop_anchor_state=None,
    ):
        """k_frame, k_batch: int/float tensors or None depending on mode."""
        if step_idx == 0:
            self._branch_cache = {}
            self._cache_calibration_stats = {}
        targets = {
            "frame_attn": {"frame_attn"},
            "global_attn": {"global_attn"},
            "frame_mlp": {"frame_mlp"},
            "global_mlp": {"global_mlp"},
            "both_attn": {"frame_attn", "global_attn"},
            "all_branches": {"frame_attn", "global_attn", "frame_mlp", "global_mlp"},
        }.get(cache_branch, set())
        _, P, C = x.shape
        x = x.reshape(B * S, P, C)
        if self.capture_loop_components:
            self._last_loop_component_input = (
                x if self.capture_loop_components_with_grad else x.detach()
            )
        in_cache_range = cache_start_step <= step_idx <= cache_end_step if cache_branch is not None else False
        frame_use = "frame_attn" in targets and in_cache_range and token_cache_ratio is None
        frame_mlp_use = "frame_mlp" in targets and in_cache_range
        frame_query = frame_cached_raw = None
        frame_input = self.frame_attn.norm1(x)
        if token_cache_ratio is not None and "frame_attn" in targets and in_cache_range and "frame_input" in self._branch_cache:
            frame_query = self._select_changed_queries(frame_input, self._branch_cache["frame_input"], token_cache_ratio, P, force_per_view=True)
            frame_cached_raw = self._branch_cache.get("frame_raw")
        x, frame_attn_branch, frame_mlp_branch, frame_raw = self.frame_attn(
            x,
            k_frame,
            pos=rope_pos.reshape(B * S, P, 2),
            cached_attn=self._branch_cache.get("frame_attn") if frame_use else None,
            cached_mlp=self._branch_cache.get("frame_mlp") if frame_mlp_use else None,
            return_branches=True,
            query_indices=frame_query,
            cached_attn_raw=frame_cached_raw,
            adapter_step=step_idx,
        )
        if token_cache_ratio is not None and "frame_attn" in targets:
            self._branch_cache["frame_input"] = frame_input.detach()
            if frame_raw is not None:
                self._branch_cache["frame_raw"] = frame_raw.detach()
        if "frame_attn" in targets and step_idx < cache_start_step:
            self._branch_cache["frame_attn"] = frame_attn_branch.detach()
        if "frame_mlp" in targets and step_idx < cache_start_step:
            self._branch_cache["frame_mlp"] = frame_mlp_branch.detach()
        if self.capture_loop_components:
            self._last_frame_state = (
                x if self.capture_loop_components_with_grad else x.detach()
            )
        x = x.reshape(B, S * P, C)
        global_anchor_state = None
        anchor_gate = getattr(self.global_attn.attn, "loop_anchor_value_gate", None)
        if anchor_gate is not None and loop_anchor_state is not None:
            if loop_anchor_state.shape != (B * S, P, C):
                raise ValueError(
                    f"loop anchor shape {tuple(loop_anchor_state.shape)} does not match {(B * S, P, C)}"
                )
            global_anchor_state = loop_anchor_state.reshape(B, S * P, C)
        global_adapter = getattr(self.global_attn.attn, "phase_lora", None)
        if hasattr(global_adapter, "set_frame_context"):
            aligned_frame_update = frame_attn_branch.reshape(B, S * P, C)
            global_adapter.set_frame_context(aligned_frame_update, step_idx)
        global_use = "global_attn" in targets and in_cache_range and token_cache_ratio is None
        global_mlp_use = "global_mlp" in targets and in_cache_range
        global_query = global_cached_raw = None
        global_input = self.global_attn.norm1(x)
        cached_global_attn = self._branch_cache.get("global_attn") if global_use else None
        if global_use and self.cache_calibration_enabled:
            # Evaluate the exact branch on the cache-injected state, but keep
            # propagating the cached branch. This yields on-trajectory targets.
            exact = self.global_attn.ls1(self.global_attn.attn(global_input, kv_indices=global_kv_indices))
            source = cached_global_attn.float().reshape(-1, C)
            target = exact.float().reshape(-1, C)
            stats = {
                "n": source.shape[0],
                "sum_x": source.sum(dim=0).double().cpu(),
                "sum_y": target.sum(dim=0).double().cpu(),
                "sum_x2": source.square().sum(dim=0).double().cpu(),
                "sum_xy": (source * target).sum(dim=0).double().cpu(),
            }
            previous = self._cache_calibration_stats.get(step_idx)
            if previous is not None:
                stats["n"] += previous["n"]
                for key in ("sum_x", "sum_y", "sum_x2", "sum_xy"):
                    stats[key] += previous[key]
            self._cache_calibration_stats[step_idx] = stats
        if cached_global_attn is not None and self.cache_correction is not None:
            correction = self.cache_correction.get(int(step_idx))
            if correction is not None:
                scale = correction["scale"].to(device=x.device, dtype=cached_global_attn.dtype).view(1, 1, C)
                bias = correction["bias"].to(device=x.device, dtype=cached_global_attn.dtype).view(1, 1, C)
                cached_global_attn = cached_global_attn * scale + bias
        if token_cache_ratio is not None and "global_attn" in targets and in_cache_range and "global_input" in self._branch_cache:
            if token_confidence is not None:
                global_query = self._select_low_confidence_queries(token_confidence, token_cache_ratio, P, S)
            else:
                global_query = self._select_changed_queries(global_input, self._branch_cache["global_input"], token_cache_ratio, P, force_per_view=True, views=S)
            global_cached_raw = self._branch_cache.get("global_raw")
        phase_lora = getattr(self.global_attn.attn, "phase_lora", None)
        if phase_lora is not None and hasattr(phase_lora, "set_token_layout"):
            phase_lora.set_token_layout(P, self.num_special_tokens)
        x, global_attn_branch, global_mlp_branch, global_raw = self.global_attn(
            x,
            k_batch,
            cached_attn=cached_global_attn,
            cached_mlp=self._branch_cache.get("global_mlp") if global_mlp_use else None,
            return_branches=True,
            query_indices=global_query,
            cached_attn_raw=global_cached_raw,
            kv_indices=global_kv_indices,
            token_gate=self.global_token_gate,
            gate_tokens_per_view=P,
            gate_special_tokens=self.num_special_tokens,
            adapter_step=step_idx,
            kv_pool_size=1 if global_kv_pool_size is None else global_kv_pool_size,
            tokens_per_view=P,
            num_views=S,
            special_tokens=self.num_special_tokens,
            grid_h=None if global_kv_pool_grid is None else global_kv_pool_grid[0],
            grid_w=None if global_kv_pool_grid is None else global_kv_pool_grid[1],
            loop_anchor_state=global_anchor_state,
        )
        if token_cache_ratio is not None and "global_attn" in targets:
            self._branch_cache["global_input"] = global_input.detach()
            if global_raw is not None:
                self._branch_cache["global_raw"] = global_raw.detach()
        if "global_attn" in targets and step_idx < cache_start_step:
            self._branch_cache["global_attn"] = global_attn_branch.detach()
        if "global_mlp" in targets and step_idx < cache_start_step:
            self._branch_cache["global_mlp"] = global_mlp_branch.detach()
        return x.reshape(B * S, P, C)

    @staticmethod
    def _select_low_confidence_queries(confidence, ratio, tokens_per_view, views, special_tokens=5):
        """Refresh low-confidence patch queries while keeping camera/register queries active."""
        if confidence.ndim != 3 or confidence.shape[1] != views:
            raise ValueError(f"Expected confidence shaped (B,{views},Q), got {tuple(confidence.shape)}")
        patch_count = tokens_per_view - special_tokens
        if confidence.shape[-1] != patch_count:
            raise ValueError(f"Confidence has {confidence.shape[-1]} patches, expected {patch_count}")
        scores = confidence.float().mean(dim=0)
        count = max(1, min(patch_count, int(round(patch_count * ratio))))
        selected_per_view = []
        for view in range(views):
            patch_ids = torch.topk(scores[view], count, largest=False, sorted=False).indices
            selected_per_view.append(view * tokens_per_view + special_tokens + patch_ids)
        selected = torch.cat(selected_per_view)
        protected = torch.cat([
            torch.arange(v * tokens_per_view, v * tokens_per_view + special_tokens, device=confidence.device)
            for v in range(views)
        ])
        return torch.unique(torch.cat([selected, protected])).sort().values

    @staticmethod
    def _select_changed_queries(current, previous, ratio, tokens_per_view, force_per_view=False, views=1):
        """Select high-change query indices, protecting five camera/register tokens per view."""
        delta = (current.float() - previous.float()).square().mean(dim=-1).sqrt()
        scale = previous.float().square().mean(dim=-1).sqrt().clamp_min(1e-6)
        score = (delta / scale).mean(dim=0)
        n = current.shape[1]
        count = max(1, min(n, int(round(n * ratio))))
        selected = torch.topk(score, count, sorted=False).indices
        if force_per_view:
            protected = torch.cat([torch.arange(v * tokens_per_view, min(v * tokens_per_view + 5, n), device=current.device) for v in range(views)])
            selected = torch.unique(torch.cat([selected, protected]))
        return selected.sort().values
