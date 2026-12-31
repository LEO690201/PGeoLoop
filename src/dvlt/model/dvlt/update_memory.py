from __future__ import annotations

import torch
from torch import nn


class TokenTypeUpdateMemory(nn.Module):
    """Bounded interpolation between the current interval update and recent updates."""

    def __init__(self, window: int = 4, max_mix: float = 0.25, initial_mix: float = 0.05,
                 initial_patch_mix: float | None = None, initial_global_mix: float | None = None,
                 agreement_power: float = 0.0, global_agreement_power: float | None = None,
                 patch_agreement_power: float | None = None, magnitude_agreement_power: float = 0.0,
                 patch_global_agreement_power: float = 0.0, voxel_support_power: float = 0.0,
                 voxel_support_size: float = 0.2, voxel_support_refresh_interval: int = 4,
                 voxel_support_refresh_start_step: int = 1,
                 voxel_support_phase_average: bool = False,
                 voxel_weak_support_extra_power: float = 0.0,
                 global_scale_at_k24: float | None = None, memory_scale_at_k12: float | None = None,
                 voxel_support_patch_spacing_multiplier: float = 0.0,
                 voxel_support_normal_consistency_power: float = 0.0,
                 voxel_support_trilinear: bool = False,
                 history_attention_temperature: float = 0.0,
                 voxel_support_adaptive_agreement_power: float = 0.0,
                 voxel_support_secondary_size: float = 0.0,
                 voxel_support_secondary_weight: float = 0.5):
        super().__init__()
        patch_mix = initial_mix if initial_patch_mix is None else initial_patch_mix
        global_mix = initial_mix if initial_global_mix is None else initial_global_mix
        if not (0.0 < patch_mix < max_mix < 1.0 and 0.0 < global_mix < max_mix):
            raise ValueError("require 0 < initial patch/global mix < max_mix < 1")
        self.window = int(window)
        self.max_mix = float(max_mix)
        self.agreement_power = float(agreement_power)
        self.global_agreement_power = float(agreement_power if global_agreement_power is None else global_agreement_power)
        self.patch_agreement_power = float(agreement_power if patch_agreement_power is None else patch_agreement_power)
        self.magnitude_agreement_power = float(magnitude_agreement_power)
        self.patch_global_agreement_power = float(patch_global_agreement_power)
        self.voxel_support_power = float(voxel_support_power)
        self.voxel_support_adaptive_agreement_power = float(voxel_support_adaptive_agreement_power)
        self.voxel_support_size = float(voxel_support_size)
        self.voxel_support_secondary_size = float(voxel_support_secondary_size)
        self.voxel_support_secondary_weight = float(voxel_support_secondary_weight)
        self.voxel_support_refresh_interval = int(voxel_support_refresh_interval)
        self.voxel_support_refresh_start_step = int(voxel_support_refresh_start_step)
        self.voxel_support_phase_average = bool(voxel_support_phase_average)
        self.voxel_support_patch_spacing_multiplier = float(voxel_support_patch_spacing_multiplier)
        self.voxel_support_normal_consistency_power = float(voxel_support_normal_consistency_power)
        self.voxel_support_trilinear = bool(voxel_support_trilinear)
        self.history_attention_temperature = float(history_attention_temperature)
        if self.history_attention_temperature < 0.0:
            raise ValueError("history_attention_temperature must be nonnegative")
        if self.voxel_support_patch_spacing_multiplier < 0.0:
            raise ValueError("voxel_support_patch_spacing_multiplier must be nonnegative")
        if self.voxel_support_normal_consistency_power < 0.0:
            raise ValueError("voxel_support_normal_consistency_power must be nonnegative")
        if self.voxel_support_refresh_interval <= 0:
            raise ValueError("voxel_support_refresh_interval must be positive")
        if self.voxel_support_refresh_start_step <= 0:
            raise ValueError("voxel_support_refresh_start_step must be positive")
        self.voxel_weak_support_extra_power = float(voxel_weak_support_extra_power)
        if self.voxel_support_size <= 0.0:
            raise ValueError("voxel_support_size must be positive")
        if self.voxel_support_secondary_size < 0.0:
            raise ValueError("secondary voxel support size must be nonnegative")
        if not 0.0 <= self.voxel_support_secondary_weight <= 1.0:
            raise ValueError("secondary voxel support weight must be in [0, 1]")
        self.global_scale_at_k24 = None if global_scale_at_k24 is None else float(global_scale_at_k24)
        self.memory_scale_at_k12 = None if memory_scale_at_k12 is None else float(memory_scale_at_k12)
        if self.memory_scale_at_k12 is not None and not (0.0 <= self.memory_scale_at_k12 <= 1.0):
            raise ValueError("memory_scale_at_k12 must be in [0, 1]")
        if self.global_scale_at_k24 is not None and not (0.0 <= self.global_scale_at_k24 <= 1.0):
            raise ValueError("global_scale_at_k24 must be in [0, 1]")
        if min(self.agreement_power, self.global_agreement_power, self.patch_agreement_power, self.magnitude_agreement_power, self.patch_global_agreement_power, self.voxel_support_power, self.voxel_weak_support_extra_power, self.voxel_support_adaptive_agreement_power) < 0.0:
            raise ValueError("agreement powers must be nonnegative")
        patch_logit = torch.logit(torch.tensor(patch_mix / max_mix))
        global_logit = torch.logit(torch.tensor(global_mix / max_mix))
        self.patch_mix_logit = nn.Parameter(patch_logit)
        self.global_mix_logit = nn.Parameter(global_logit)

    def forward(self, previous, candidate, history, global_token_count: int, mix_scale: float = 1.0, patch_support=None, initial_state=None, step_idx=None, total_steps=None):
        delta = candidate - previous
        recent = [] if history is None else history
        if recent:
            recent_updates = torch.stack(recent[-self.window:], dim=0)
            temperature = float(self.history_attention_temperature)
            if temperature > 0.0:
                # Each token queries the stored loop updates independently;
                # uniform averaging remains the default for old configs.
                query = torch.nn.functional.normalize(delta.float(), dim=-1, eps=1e-6)
                keys = torch.nn.functional.normalize(recent_updates.float(), dim=-1, eps=1e-6)
                scores = (keys * query.unsqueeze(0)).sum(dim=-1) / temperature
                weights = torch.softmax(scores, dim=0)
                memory = (recent_updates.float() * weights.unsqueeze(-1)).sum(dim=0).to(delta.dtype)
            else:
                memory = recent_updates.mean(dim=0)
            split = min(int(global_token_count), delta.shape[1])
            if isinstance(mix_scale, (tuple, list)):
                if len(mix_scale) != 2:
                    raise ValueError("mix_scale tuple must be (global_scale, patch_scale)")
                global_scale, patch_scale = float(mix_scale[0]), float(mix_scale[1])
            else:
                global_scale = patch_scale = float(mix_scale)
            alpha_global = self.max_mix * torch.sigmoid(self.global_mix_logit) * global_scale
            alpha_patch = self.max_mix * torch.sigmoid(self.patch_mix_logit) * patch_scale
            if self.global_agreement_power > 0.0 or self.patch_agreement_power > 0.0 or self.magnitude_agreement_power > 0.0 or self.patch_global_agreement_power > 0.0 or self.voxel_support_power > 0.0 or self.voxel_weak_support_extra_power > 0.0:
                similarity = torch.nn.functional.cosine_similarity(
                    delta.float(), memory.float(), dim=-1, eps=1e-6).unsqueeze(-1)
                agreement = ((similarity + 1.0) * 0.5).clamp(0.0, 1.0)
                if self.global_agreement_power > 0.0:
                    global_agreement = agreement.pow(self.global_agreement_power)
                    alpha_global = alpha_global * global_agreement[:, :split]
                support = None
                if self.voxel_support_power > 0.0 and patch_support is not None:
                    support = patch_support.to(device=alpha_patch.device, dtype=alpha_patch.dtype)
                    if support.ndim == 2:
                        support = support.unsqueeze(-1)
                    support = support.clamp(0.0, 1.0)
                if self.patch_agreement_power > 0.0:
                    patch_power = self.patch_agreement_power
                    if self.voxel_weak_support_extra_power > 0.0 and support is not None:
                        # Retain p1 on well-supported patches; increase the
                        # agreement exponent only for marginal (e.g. two-view)
                        # voxel support. Unsupported patches are zeroed below.
                        patch_power = patch_power + self.voxel_weak_support_extra_power * (1.0 - support)
                    patch_agreement = agreement[:, split:].pow(patch_power)
                    alpha_patch = alpha_patch * patch_agreement
                if self.patch_global_agreement_power > 0.0 and split > 0:
                    camera_consensus = agreement[:, :split].mean(dim=1, keepdim=True)
                    alpha_patch = alpha_patch * camera_consensus.pow(self.patch_global_agreement_power)
                if support is not None:
                    support_power = self.voxel_support_power
                    if self.voxel_support_adaptive_agreement_power > 0.0:
                        patch_agreement_score = agreement[:, split:]
                        support_power = support_power + self.voxel_support_adaptive_agreement_power * (1.0 - patch_agreement_score)
                    alpha_patch = alpha_patch * support.pow(support_power)
                if self.magnitude_agreement_power > 0.0:
                    delta_norm = torch.linalg.vector_norm(delta.float(), dim=-1, keepdim=True)
                    memory_norm = torch.linalg.vector_norm(memory.float(), dim=-1, keepdim=True)
                    magnitude_agreement = (2.0 * delta_norm * memory_norm / (delta_norm.square() + memory_norm.square() + 1e-12)).clamp(0.0, 1.0)
                    magnitude_agreement = magnitude_agreement.pow(self.magnitude_agreement_power)
                    alpha_global = alpha_global * magnitude_agreement[:, :split]
                    alpha_patch = alpha_patch * magnitude_agreement[:, split:]
                delta_f, memory_f = delta.float(), memory.float()
                global_delta = (1.0 - alpha_global) * delta_f[:, :split] + alpha_global * memory_f[:, :split]
                patch_delta = (1.0 - alpha_patch) * delta_f[:, split:] + alpha_patch * memory_f[:, split:]
                mixed = torch.cat((global_delta, patch_delta), dim=1).to(dtype=delta.dtype)
            else:
                global_delta = (1.0 - alpha_global) * delta[:, :split] + alpha_global * memory[:, :split]
                patch_delta = (1.0 - alpha_patch) * delta[:, split:] + alpha_patch * memory[:, split:]
                mixed = torch.cat((global_delta, patch_delta), dim=1)
            output = previous + mixed
        else:
            output = candidate
        next_history = (recent + [delta])[-self.window:]
        return output, next_history


class AnchoredUpdateReader(nn.Module):
    """Depth-query reader that reconstructs the state from its initial anchor and loop updates."""

    def __init__(self, hidden_dim: int, max_steps: int = 24, output_mix: float = 1.0, active_num_steps: int | None = None, global_output_mix: float | None = None, patch_output_mix: float | None = None, share_query_across_steps: bool = False):
        super().__init__()
        if hidden_dim <= 0 or max_steps <= 0:
            raise ValueError("hidden_dim and max_steps must be positive")
        self.hidden_dim = int(hidden_dim)
        self.max_steps = int(max_steps)
        self.share_query_across_steps = bool(share_query_across_steps)
        self.output_mix = float(output_mix)
        if not 0.0 <= self.output_mix <= 1.0:
            raise ValueError("output_mix must be between 0 and 1")
        self.active_num_steps = None if active_num_steps is None else int(active_num_steps)
        if self.active_num_steps is not None and self.active_num_steps <= 0:
            raise ValueError("active_num_steps must be positive")
        self.global_output_mix = None if global_output_mix is None else float(global_output_mix)
        self.patch_output_mix = None if patch_output_mix is None else float(patch_output_mix)
        for value in (self.global_output_mix, self.patch_output_mix):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError("token-type output mixes must be between 0 and 1")
        self.voxel_support_power = 0.0
        self.voxel_support_size = 0.3
        self.voxel_support_refresh_interval = 4
        self.voxel_support_refresh_start_step = 1
        self.voxel_support_phase_average = False
        # Zero queries produce uniform weights, exactly recovering residual accumulation.
        query_steps = 1 if self.share_query_across_steps else self.max_steps
        self.depth_queries = nn.Parameter(torch.zeros(query_steps, 2, self.hidden_dim))

    def forward(self, previous, candidate, history, global_token_count: int,
                mix_scale: float = 1.0, patch_support=None, initial_state=None, step_idx=None, total_steps=None):
        if initial_state is None or step_idx is None:
            raise ValueError("AnchoredUpdateReader requires initial_state and step_idx")
        step_idx = int(step_idx)
        if not 0 <= step_idx < self.max_steps:
            raise ValueError(f"step_idx {step_idx} exceeds reader capacity {self.max_steps}")
        delta = candidate - previous
        recent = [] if history is None else history
        updates = (recent + [delta])[-self.max_steps:]
        if self.active_num_steps is not None and int(total_steps or -1) != self.active_num_steps:
            return candidate, updates
        update_stack = torch.stack(updates, dim=0).float()
        anchor = initial_state.float()
        if update_stack.shape[-1] != self.hidden_dim or anchor.shape != candidate.shape:
            raise ValueError("anchored reader state dimensions do not match its configured hidden size")
        split = min(int(global_token_count), candidate.shape[1])
        count = float(len(updates))

        def read_token_type(start: int, stop: int, type_idx: int):
            if start == stop:
                return anchor[:, start:stop]
            values = update_stack[:, :, start:stop]
            normalized = torch.nn.functional.layer_norm(values, (self.hidden_dim,))
            query_idx = 0 if self.share_query_across_steps else step_idx
            query = self.depth_queries[query_idx, type_idx].float()
            scores = torch.einsum("ubtc,c->ubt", normalized, query) / (self.hidden_dim ** 0.5)
            weights = torch.softmax(scores, dim=0)
            aggregate = (values * weights.unsqueeze(-1)).sum(dim=0)
            return anchor[:, start:stop] + count * aggregate

        global_state = read_token_type(0, split, 0)
        patch_state = read_token_type(split, candidate.shape[1], 1)
        def interpolate(raw, read, mix):
            if mix == 1.0:
                return read
            if mix == 0.0:
                return raw
            return (raw.float() + mix * (read.float() - raw.float())).to(raw.dtype)

        global_mix = self.output_mix if self.global_output_mix is None else self.global_output_mix
        patch_mix = self.output_mix if self.patch_output_mix is None else self.patch_output_mix
        global_output = interpolate(candidate[:, :split], global_state, global_mix)
        patch_raw = candidate[:, split:]
        if self.voxel_support_power > 0.0 and patch_support is not None:
            support = patch_support.to(device=patch_raw.device, dtype=torch.float32)
            if support.ndim == 2:
                support = support.unsqueeze(-1)
            if support.shape[:2] != patch_raw.shape[:2]:
                raise ValueError(f"voxel support shape {tuple(support.shape)} does not match patch tokens {tuple(patch_raw.shape)}")
            patch_mix_map = patch_mix * support.clamp(0.0, 1.0).pow(float(self.voxel_support_power))
            patch_output = (patch_raw.float() + patch_mix_map * (patch_state.float() - patch_raw.float())).to(patch_raw.dtype)
        else:
            patch_output = interpolate(patch_raw, patch_state, patch_mix)
        output = torch.cat((global_output, patch_output), dim=1)
        next_history = updates
        return output, next_history
