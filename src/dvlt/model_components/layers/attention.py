# SPDX-License-Identifier: Apache-2.0
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Originally from DINOv2 (https://github.com/facebookresearch/dinov2),
# distributed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Modified for use in dvlt.
#
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import flex_attention


try:
    # Flash Attention 3 is Hopper-only; treated as an optional accelerator.
    from flash_attn_interface import flash_attn_func as _fa3_flash_attn_func
except ImportError:
    _fa3_flash_attn_func = None


flex_attention = torch.compile(flex_attention, dynamic=True)

XFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global attention backend selection
# ---------------------------------------------------------------------------
_SDPA_BACKEND_MAP = {
    "flash": SDPBackend.FLASH_ATTENTION,
}
_attn_state: dict = {"backend": "auto"}


def set_attn_backend(backend: str) -> None:
    """Set the global attention backend used by all ``Attention`` modules.

    Args:
        backend: One of ``"auto"``, ``"flash"``, ``"fa3"``.
    """
    valid = ("auto", "flash", "fa3")
    if backend not in valid:
        raise ValueError(f"attn_backend must be one of {valid}, got '{backend}'")
    if backend == "fa3" and _fa3_flash_attn_func is None:
        raise ImportError(
            "Flash Attention 3 backend selected but `flash_attn_interface` is not installed. "
            "Install it on a Hopper GPU or pick `attn_backend=auto|flash`."
        )
    _attn_state["backend"] = backend
    logger.info(f"Attention backend set to '{backend}'")


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = nn.LayerNorm,
        qk_norm: bool = False,
        fused_attn: bool = True,  # use F.scaled_dot_product_attention or not
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = fused_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope

    def _pool_spatial_kv(
        self, k, v, pool_size, tokens_per_view, num_views, special_tokens, grid_h, grid_w
    ):
        batch, heads, token_count, head_dim = k.shape
        if tokens_per_view * num_views != token_count:
            raise ValueError(
                f"K/V pooling expected {tokens_per_view * num_views} tokens, got {token_count}"
            )
        if grid_h * grid_w != tokens_per_view - special_tokens:
            raise ValueError(
                f"K/V pooling grid {(grid_h, grid_w)} does not match {tokens_per_view - special_tokens} patches"
            )
        out_h = (grid_h + pool_size - 1) // pool_size
        out_w = (grid_w + pool_size - 1) // pool_size

        def pool_one(tensor):
            views = tensor.reshape(batch, heads, num_views, tokens_per_view, head_dim)
            special = views[:, :, :, :special_tokens, :]
            patches = views[:, :, :, special_tokens:, :].reshape(
                batch, heads, num_views, grid_h, grid_w, head_dim
            )
            patches = patches.permute(0, 2, 1, 5, 3, 4).contiguous()
            patches = patches.reshape(batch * num_views * heads * head_dim, 1, grid_h, grid_w)
            pooled = F.avg_pool2d(
                patches.float(), kernel_size=pool_size, stride=pool_size,
                ceil_mode=True, count_include_pad=False,
            )
            pooled = pooled.reshape(batch, num_views, heads, head_dim, out_h, out_w)
            pooled = pooled.permute(0, 2, 1, 4, 5, 3).reshape(
                batch, heads, num_views, out_h * out_w, head_dim
            )
            pooled = pooled.to(dtype=tensor.dtype)
            return torch.cat((special, pooled), dim=3).reshape(
                batch, heads, num_views * (special_tokens + out_h * out_w), head_dim
            )

        pooled_k = pool_one(k)
        pooled_v = pool_one(v)
        device = k.device
        h_count = (grid_h - torch.arange(out_h, device=device) * pool_size).clamp(0, pool_size)
        w_count = (grid_w - torch.arange(out_w, device=device) * pool_size).clamp(0, pool_size)
        source_count = (h_count[:, None] * w_count[None, :]).float()
        pooled_mass = source_count.log().reshape(-1)
        per_view_bias = torch.cat(
            (torch.zeros(special_tokens, device=device), pooled_mass)
        )
        mass_bias = per_view_bias.repeat(num_views).reshape(1, 1, 1, -1)
        return pooled_k, pooled_v, mass_bias

    def forward(
        self,
        x: Tensor,
        pos=None,
        block_mask=None,
        query_indices=None,
        cached_output=None,
        kv_indices=None,
        adapter_step=None,
        loop_anchor_value=None,
        kv_pool_size: int = 1,
        tokens_per_view: int = None,
        num_views: int = None,
        special_tokens: int = 0,
        grid_h: int = None,
        grid_w: int = None,
    ) -> Tensor:
        B, N, C = x.shape
        replay_mode = getattr(self, "loop_kv_replay_mode", None)
        replay_step = None if adapter_step is None else int(adapter_step)
        replay_cache = None
        if replay_mode is not None:
            if replay_mode not in {"previous_kv", "anchor_kv", "terminal_previous_kv", "terminal_kv_key_consistency_gate", "terminal_current_key_previous_value", "terminal_previous_key_current_value", "terminal_previous_value_blend"}:
                raise ValueError(f"unknown loop K/V replay mode: {replay_mode}")
            if self.training or replay_step is None:
                raise RuntimeError("loop K/V replay is an inference-only recurrent intervention")
            if (pos is not None or block_mask is not None or query_indices is not None
                    or kv_indices is not None or cached_output is not None or kv_pool_size != 1):
                raise RuntimeError("loop K/V replay requires dense Global attention without positional or cache masks")
            if replay_step == 0:
                self._loop_kv_replay_previous = None
                self._loop_kv_replay_anchor = None
                if not hasattr(self, "_loop_kv_replay_stats"):
                    self._loop_kv_replay_stats = []
            if replay_mode == "previous_kv" and replay_step > 0:
                replay_cache = getattr(self, "_loop_kv_replay_previous", None)
            elif replay_mode == "anchor_kv" and replay_step > 0:
                replay_cache = getattr(self, "_loop_kv_replay_anchor", None)
            elif replay_mode in {"terminal_previous_kv", "terminal_kv_key_consistency_gate", "terminal_current_key_previous_value", "terminal_previous_key_current_value", "terminal_previous_value_blend"} and replay_step == 15:
                replay_cache = getattr(self, "_loop_kv_replay_previous", None)
        if query_indices is not None and kv_indices is not None:
            raise ValueError("query caching and K/V coreset cannot be combined in one attention call")
        pvgt_cells = getattr(self, "_pvgt_loop_cells_ref", None)
        use_pvgt_cells = pvgt_cells is not None and adapter_step is not None
        if use_pvgt_cells:
            if query_indices is not None or kv_indices is not None or cached_output is not None or kv_pool_size != 1:
                raise RuntimeError("PVGT loop cells require dense, uncached Global attention")
            if tokens_per_view is None or special_tokens is None:
                raise RuntimeError("PVGT loop cells require the per-view token layout")
        phase_lora = getattr(self, "phase_lora", None)
        use_phase_lora = phase_lora is not None and adapter_step is not None
        loop_gate = getattr(self, "loop_anchor_value_gate", None)
        use_loop_anchor_gate = loop_gate is not None and loop_gate.applies(adapter_step)
        if use_loop_anchor_gate:
            if use_phase_lora:
                raise RuntimeError("anchor-value gate and phase-LoRA are mutually exclusive in this screen")
            if loop_anchor_value is None:
                raise RuntimeError("anchor-value gate requires the initial normalized Global-attention state")
            if query_indices is not None or kv_indices is not None or cached_output is not None or kv_pool_size != 1:
                raise RuntimeError("anchor-value gate screen requires dense uncached Global attention")
        # Keep the input used to form K so an optional phase-LoRA K branch can
        # use the same pre-normalized attention input as the Q/V branches.
        k_delta_input = x
        if query_indices is None:
            if kv_indices is None:
                packed = self.qkv(x)
                if use_phase_lora:
                    if getattr(phase_lora, "requires_pvgt_cells", False):
                        packed = phase_lora.add_qv(
                            packed, x, int(adapter_step), pvgt_cells=pvgt_cells,
                            tokens_per_view=tokens_per_view, special_tokens=special_tokens,
                        )
                    else:
                        packed = phase_lora.add_qv(packed, x, int(adapter_step))
                if use_pvgt_cells:
                    packed = pvgt_cells.add_qkv(
                        x, packed, int(adapter_step), int(tokens_per_view), int(special_tokens)
                    )
                qkv = packed.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                if use_loop_anchor_gate:
                    mixed_value_input = loop_gate.mix_input(
                        loop_anchor_value, x, tokens_per_view, special_tokens
                    )
                    value_bias = self.qkv.bias[2 * C :] if self.qkv.bias is not None else None
                    v = F.linear(mixed_value_input, self.qkv.weight[2 * C :], value_bias)
                    v = v.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            else:
                q = F.linear(x, self.qkv.weight[:C], self.qkv.bias[:C] if self.qkv.bias is not None else None)
                if use_phase_lora:
                    q_delta = phase_lora.q_delta(x, int(adapter_step))
                    if q_delta is not None:
                        q = q + q_delta
                q = q.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
                kv_input = x.index_select(1, kv_indices)
                k_delta_input = kv_input
                kv = F.linear(
                    kv_input,
                    self.qkv.weight[C:],
                    self.qkv.bias[C:] if self.qkv.bias is not None else None,
                )
                kv = kv.reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                k, v = kv.unbind(0)
                if use_phase_lora:
                    v_delta = phase_lora.v_delta(kv_input, int(adapter_step))
                    if v_delta is not None:
                        v = v + v_delta.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            # Project queries only for refreshed tokens; K/V remain current for all tokens.
            active_x = x.index_select(1, query_indices)
            q = F.linear(active_x, self.qkv.weight[:C], self.qkv.bias[:C] if self.qkv.bias is not None else None)
            if use_phase_lora:
                q_delta = phase_lora.q_delta(active_x, int(adapter_step))
                if q_delta is not None:
                    q = q + q_delta
            q = q.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
            kv = F.linear(x, self.qkv.weight[C:], self.qkv.bias[C:] if self.qkv.bias is not None else None)
            kv = kv.reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
            if use_phase_lora:
                v_delta = phase_lora.v_delta(x, int(adapter_step))
                if v_delta is not None:
                    v = v + v_delta.reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        if use_phase_lora and adapter_step is not None:
            # Older adapters omit k_delta; in that case this path is a no-op.
            k_delta_fn = getattr(phase_lora, "k_delta", None)
            if k_delta_fn is not None:
                k_delta = k_delta_fn(k_delta_input, int(adapter_step))
                if k_delta is not None:
                    k_delta = k_delta.reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
                    if k_delta.shape != k.shape:
                        raise RuntimeError(
                            f"phase-LoRA K delta shape {tuple(k_delta.shape)} does not match K {tuple(k.shape)}"
                        )
                    k = k + k_delta

        geo_writer = getattr(self, "pvgt_geometry_recurrent_writer", None)
        if geo_writer is not None and adapter_step is not None:
            if query_indices is not None or kv_indices is not None or cached_output is not None or kv_pool_size != 1:
                raise RuntimeError("PVGT recurrent geometry requires dense uncached Global attention")
            query_modifier = getattr(geo_writer, "modify_query", None)
            if query_modifier is not None:
                q = query_modifier(q, int(adapter_step), int(tokens_per_view), int(special_tokens))
            v = geo_writer.modify_value(v, int(adapter_step), int(tokens_per_view), int(special_tokens))
        q, k = self.q_norm(q), self.k_norm(k)
        kv_mass_bias = None
        if kv_pool_size not in (1, 2):
            raise ValueError(f"global K/V pool size must be 1 or 2, got {kv_pool_size}")
        if kv_pool_size > 1:
            if query_indices is not None or kv_indices is not None or cached_output is not None:
                raise ValueError("global K/V pooling cannot be combined with query or K/V caching")
            if use_phase_lora or self.rope is not None or block_mask is not None:
                raise ValueError("global K/V pooling requires uncached, non-RoPE attention without a block mask")
            if None in (tokens_per_view, num_views, grid_h, grid_w):
                raise ValueError("global K/V pooling requires per-view token and grid dimensions")
            k, v, kv_mass_bias = self._pool_spatial_kv(
                k, v, kv_pool_size, tokens_per_view, num_views, special_tokens, grid_h, grid_w
            )

        if self.rope is not None and pos is not None:
            q_pos = pos if query_indices is None else pos.index_select(1, query_indices)
            k_pos = pos if kv_indices is None else pos.index_select(1, kv_indices)
            q = self.rope(q, q_pos)
            k = self.rope(k, k_pos)

        attention_probe = getattr(self, "loop_attention_probe", None)
        if attention_probe is not None and self.training and adapter_step is not None:
            if query_indices is not None or kv_indices is not None or kv_pool_size != 1:
                raise RuntimeError(
                    "loop attention probe requires full-resolution Q/K; select sparse queries inside the probe"
                )
            if q.shape != k.shape or q.shape[2] != N:
                raise RuntimeError(
                    f"loop attention probe expected dense Q/K [B,H,{N},Dh], "
                    f"got {tuple(q.shape)} and {tuple(k.shape)}"
                )
            # q/k are live post-norm, post-RoPE tensors [B,H,N,Dh]. The probe
            # must select sparse query rows itself; never build an N x N matrix.
            attention_probe(int(adapter_step), q, k)

        replay_logit_bias = None
        replay_gate_stats = None
        if replay_mode is not None:
            current_kv = (k.detach(), v.detach())
            if replay_cache is not None:
                historical_k, historical_v = replay_cache
                if historical_k.shape != k.shape or historical_v.shape != v.shape:
                    raise RuntimeError(
                        f"cached loop K/V layout changed: current={tuple(k.shape)}, "
                        f"cached={tuple(historical_k.shape)}"
                    )
                historical_k = historical_k.to(device=k.device, dtype=k.dtype)
                historical_v = historical_v.to(device=v.device, dtype=v.dtype)
                replay_key = historical_k
                replay_value = historical_v
                if replay_mode == "terminal_kv_key_consistency_gate":
                    cosine = F.cosine_similarity(k.float(), historical_k.float(), dim=-1, eps=1e-8)
                    confidence = ((cosine + 1.0) * 0.5).clamp(min=1e-4, max=1.0)
                    log_confidence = confidence.log().unsqueeze(2)
                    replay_logit_bias = torch.cat((torch.zeros_like(log_confidence), log_confidence), dim=-1)
                    replay_gate_stats = {
                        "mean_key_cosine": float(cosine.mean().detach().cpu()),
                        "mean_history_confidence": float(confidence.mean().detach().cpu()),
                        "fraction_history_confidence_below_half": float((confidence < 0.5).float().mean().detach().cpu()),
                    }
                elif replay_mode == "terminal_current_key_previous_value":
                    replay_key = k
                elif replay_mode == "terminal_previous_key_current_value":
                    replay_value = v
                elif replay_mode == "terminal_previous_value_blend":
                    v = (v + historical_v).mul(0.5)
                if replay_mode != "terminal_previous_value_blend":
                    k = torch.cat((k, replay_key), dim=2)
                    v = torch.cat((v, replay_value), dim=2)
            self._loop_kv_replay_previous = current_kv
            if replay_step == 0:
                self._loop_kv_replay_anchor = current_kv
            stats = {
                "step": replay_step,
                "mode": replay_mode,
                "replayed": replay_cache is not None,
                "current_tokens": int(N),
                "attention_key_tokens": int(k.shape[2]),
            }
            if replay_gate_stats is not None:
                stats.update(replay_gate_stats)
            self._loop_kv_replay_stats.append(stats)

        if replay_logit_bias is not None:
            x = F.scaled_dot_product_attention(
                q.to(v.dtype),
                k.to(v.dtype),
                v,
                attn_mask=replay_logit_bias.to(dtype=v.dtype),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        elif kv_mass_bias is not None:
            x = F.scaled_dot_product_attention(
                q.to(v.dtype),
                k.to(v.dtype),
                v,
                attn_mask=kv_mass_bias.to(dtype=v.dtype),
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        elif isinstance(block_mask, Tensor):
            # Experimental dense boolean visibility mask: True means this key is allowed.
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=block_mask,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        elif _attn_state["backend"] == "fa3":
            # FA3 expects (B, N, H, D); we have (B, H, N, D) from the permute above
            # Cast q/k back to v's dtype because LayerNorm (q_norm/k_norm) upcasts to fp32
            q, k, v = q.transpose(1, 2).to(v.dtype), k.transpose(1, 2).to(v.dtype), v.transpose(1, 2)
            out = _fa3_flash_attn_func(q, k, v)
            if isinstance(out, tuple):
                out = out[0]
            x = out.transpose(1, 2)
        elif block_mask is not None:
            x = flex_attention(
                q.to(v.dtype),
                k.to(v.dtype),
                v,
                block_mask=block_mask,
            )
        elif self.fused_attn:
            if _attn_state["backend"] in _SDPA_BACKEND_MAP:
                with sdpa_kernel(_SDPA_BACKEND_MAP[_attn_state["backend"]]):
                    x = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        dropout_p=self.attn_drop.p if self.training else 0.0,
                    )
            else:
                x = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        if use_pvgt_cells:
            pvgt_cells.update_from_heads(
                x, int(adapter_step), int(tokens_per_view), int(special_tokens)
            )
        if geo_writer is not None and adapter_step is not None:
            geo_writer.capture_head_output(x, int(adapter_step), int(tokens_per_view), int(special_tokens))
        x = x.transpose(1, 2).reshape(B, -1, C)
        projected = self.proj(x)
        if use_pvgt_cells:
            pvgt_cells._debug["attention_projected_requires_grad"] = bool(projected.requires_grad)
        if use_phase_lora:
            o_delta = phase_lora.o_delta(x, int(adapter_step))
            if o_delta is not None:
                projected = projected + o_delta
        x = self.proj_drop(projected)
        if query_indices is not None:
            if cached_output is None:
                raise ValueError("cached_output is required with query_indices")
            full = cached_output.clone()
            full.index_copy_(1, query_indices, x)
            x = full
        return x
