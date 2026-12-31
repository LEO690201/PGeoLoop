"""Runtime blockwise conformal transition and source-write adapter for DVLT."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import torch
from torch import nn

class RotateLoopTransition(nn.Module):
    """Grouped diagonal/conformal channel transition with a shared source-write scale."""
    def __init__(self, embed_dim: int, mode: str, group_count: int = 2):
        super().__init__()
        if mode not in {"source_only", "diagonal", "conformal"}:
            raise ValueError(f"Unsupported rotate-loop mode: {mode}")
        if group_count <= 0 or embed_dim % group_count or (embed_dim // group_count) % 2:
            raise ValueError("group_count must divide embed_dim into even-width groups")
        self.embed_dim = int(embed_dim)
        self.mode = mode
        self.num_groups = int(group_count)
        self.group_size = self.embed_dim // self.num_groups
        self.planes_per_group = self.group_size // 2
        self.source_scale = nn.Parameter(torch.zeros(()))
        if mode == "source_only":
            self.register_parameter("log_group_scale", None)
            self.register_parameter("pair_parameter", None)
        else:
            self.log_group_scale = nn.Parameter(torch.zeros(self.num_groups))
            self.pair_parameter = nn.Parameter(torch.zeros(self.embed_dim // 2))

    def transition(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "source_only":
            return x
        leading = x.shape[:-1]
        pairs = x.float().reshape(*leading, self.num_groups, self.planes_per_group, 2)
        scale_shape = [1] * len(leading) + [self.num_groups, 1, 1]
        scale = self.log_group_scale.float().clamp(-0.5, 0.0).exp().view(*scale_shape).squeeze(-1)
        first, second = pairs.unbind(dim=-1)
        if self.mode == "conformal":
            angle_shape = [1] * len(leading) + [self.num_groups, self.planes_per_group]
            angle = self.pair_parameter.float().reshape(
                self.num_groups, self.planes_per_group
            ).clamp(-3.14159265, 3.14159265).view(*angle_shape)
            c, s = torch.cos(angle), torch.sin(angle)
            out = torch.stack((scale * (c * first - s * second),
                               scale * (s * first + c * second)), dim=-1)
        else:
            pair_shape = [1] * len(leading) + [self.num_groups, self.planes_per_group]
            a = self.pair_parameter.float().reshape(
                self.num_groups, self.planes_per_group
            ).clamp(-0.25, 0.25).view(*pair_shape)
            out = torch.stack((scale * torch.exp(a) * first,
                               scale * torch.exp(-a) * second), dim=-1)
        return out.reshape_as(x).to(dtype=x.dtype)

    @torch.no_grad()
    def constrain_(self):
        self.source_scale.clamp_(-2.0, 2.0)
        if self.log_group_scale is not None:
            self.log_group_scale.clamp_(-0.5, 0.0)
        if self.pair_parameter is not None:
            bound = 3.14159265 if self.mode == "conformal" else 0.25
            self.pair_parameter.clamp_(-bound, bound)

    def parameter_summary(self) -> dict[str, Any]:
        out = {"mode": self.mode, "group_count": self.num_groups, "group_size": self.group_size,
               "trainable_parameters": sum(p.numel() for p in self.parameters()),
               "source_scale": float(self.source_scale.detach().float().cpu())}
        if self.log_group_scale is not None:
            out["group_scale_min"] = float(self.log_group_scale.detach().min().cpu())
            out["group_scale_max"] = float(self.log_group_scale.detach().max().cpu())
            out["pair_parameter_rms"] = float(
                self.pair_parameter.detach().float().square().mean().sqrt().cpu())
        return out


def install_rotate_loop_transition(core: nn.Module, mode: str,
                                   state_dict: dict[str, torch.Tensor] | None = None,
                                   group_count: int = 2) -> RotateLoopTransition:
    """Attach the transition to both DVLT train and inference recurrence paths."""
    if getattr(core, "_rotate_loop_transition_installed", False):
        raise RuntimeError("Rotate-loop transition is already installed")
    if getattr(core, "k_sampling", None) != "linspace":
        raise ValueError("source writes currently require k_sampling='linspace'")
    adapter = RotateLoopTransition(int(core.embed_dim), mode, group_count).to(core.camera_token.device)
    if state_dict is not None:
        adapter.load_state_dict(state_dict, strict=True)
    core.rotate_loop_transition = adapter
    core._rotate_loop_source_anchor = None
    solve_train = core._solve_train
    solve_inference = core._solve_inference
    interval_step_orig = core._interval_step
    step_orig = core._step

    def solve_train_with_source(x, *args, **kwargs):
        core._rotate_loop_source_anchor = x.detach()
        try:
            return solve_train(x, *args, **kwargs)
        finally:
            core._rotate_loop_source_anchor = None

    def solve_inference_with_source(x, *args, **kwargs):
        core._rotate_loop_source_anchor = x.detach()
        try:
            return solve_inference(x, *args, **kwargs)
        finally:
            core._rotate_loop_source_anchor = None

    def interval_step(x, t_now, t_next, rope_pos, B, S, *args, **kwargs):
        y = interval_step_orig(adapter.transition(x), t_now, t_next, rope_pos, B, S, *args, **kwargs)
        anchor = core._rotate_loop_source_anchor
        if anchor is None:
            return y
        source = interval_step_orig(anchor, t_now, t_next, rope_pos, B, S, *args, **kwargs)
        return y + (adapter.source_scale * (float(t_next) - float(t_now))).to(y.dtype) * source

    def discrete_step(x, k, rope_pos, B, S, *args, **kwargs):
        y = step_orig(adapter.transition(x), k, rope_pos, B, S, *args, **kwargs)
        anchor = core._rotate_loop_source_anchor
        if anchor is None:
            return y
        source = step_orig(anchor, k, rope_pos, B, S, *args, **kwargs)
        dt = 1.0 / max(int(core.num_steps) - 1, 1)
        return y + (adapter.source_scale * dt).to(y.dtype) * source

    core._solve_train = solve_train_with_source
    core._solve_inference = solve_inference_with_source
    core._interval_step = interval_step
    core._step = discrete_step
    core._rotate_loop_transition_installed = True
    return adapter


def load_and_install_rotate_loop_transition(core: nn.Module, checkpoint_path: str | Path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "adapter_state_dict" not in payload:
        raise ValueError(f"Invalid rotate-loop checkpoint: {checkpoint_path}")
    adapter = install_rotate_loop_transition(
        core, str(payload["mode"]), payload["adapter_state_dict"],
        int(payload.get("group_count", 2)))
    core._rotate_loop_checkpoint_metadata = payload.get("metadata", {})
    return adapter
