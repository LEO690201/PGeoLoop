"""Stage-specific or shared low-rank Q/V/O updates for recurrent global attention."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class LowRankUpdate(nn.Module):
    """A zero-output-initialized low-rank linear residual with alpha/rank = 1."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        if dim <= 0 or rank <= 0:
            raise ValueError(f"dim and rank must be positive, got dim={dim}, rank={rank}")
        self.A = nn.Linear(dim, rank, bias=False)
        self.B = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.B(self.A(x))


class QVOStage(nn.Module):
    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.q = LowRankUpdate(dim, rank)
        self.v = LowRankUpdate(dim, rank)
        self.o = LowRankUpdate(dim, rank)


class PhaseQVOAdapter(nn.Module):
    """Add Q/V deltas before attention and an O delta after attention.

    stage_rank8 assigns one rank-8 triplet to each active recurrent call.
    shared_rank24 reuses one rank-24 triplet for those same calls.
    """

    def __init__(
        self,
        dim: int,
        mode: str,
        active_steps: tuple[int, ...] = (9, 10, 11),
    ):
        super().__init__()
        if mode not in {"stage_rank8", "shared_rank24"}:
            raise ValueError(f"unsupported phase-LoRA mode: {mode}")
        if tuple(active_steps) != (9, 10, 11):
            raise ValueError(f"this screen requires active_steps=(9, 10, 11), got {active_steps}")
        self.dim = int(dim)
        self.mode = mode
        self.active_steps = tuple(int(x) for x in active_steps)
        rank = 8 if mode == "stage_rank8" else 24
        count = 3 if mode == "stage_rank8" else 1
        self.stage_adapters = nn.ModuleList([QVOStage(self.dim, rank) for _ in range(count)])

    @property
    def expected_parameters(self) -> int:
        rank = 8 if self.mode == "stage_rank8" else 24
        return 6 * self.dim * rank * len(self.stage_adapters)

    def _adapter(self, step: int) -> QVOStage | None:
        if step not in self.active_steps:
            return None
        idx = step - self.active_steps[0] if self.mode == "stage_rank8" else 0
        return self.stage_adapters[idx]

    def q_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(int(step))
        return None if adapter is None else adapter.q(x)

    def v_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(int(step))
        return None if adapter is None else adapter.v(x)

    def o_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(int(step))
        return None if adapter is None else adapter.o(x)

    def add_qv(self, packed_qkv: Tensor, x: Tensor, step: int) -> Tensor:
        adapter = self._adapter(int(step))
        if adapter is None:
            return packed_qkv
        d = self.dim
        q = packed_qkv[..., :d] + adapter.q(x)
        k = packed_qkv[..., d : 2 * d]
        v = packed_qkv[..., 2 * d :] + adapter.v(x)
        return torch.cat((q, k, v), dim=-1)

    def gradient_norms(self) -> dict[str, dict[str, float | bool]]:
        result = {}
        for i, module in enumerate(self.stage_adapters):
            label = f"step_{self.active_steps[i]}" if self.mode == "stage_rank8" else "shared_rank24"
            grads = [p.grad.detach().float() for p in module.parameters() if p.grad is not None]
            finite = all(bool(torch.isfinite(g).all()) for g in grads)
            norm = float(torch.sqrt(sum(g.square().sum() for g in grads)).cpu()) if grads else 0.0
            result[label] = {"total": norm, "finite": finite}
        return result

    def parameter_snapshot(self) -> list[dict[str, Tensor]]:
        return [
            {name: p.detach().float().clone() for name, p in module.named_parameters()}
            for module in self.stage_adapters
        ]

    def update_norms(self, before: list[dict[str, Tensor]]) -> dict[str, float]:
        if len(before) != len(self.stage_adapters):
            raise ValueError("snapshot does not match adapter stage count")
        result = {}
        for i, (module, old) in enumerate(zip(self.stage_adapters, before, strict=True)):
            label = f"step_{self.active_steps[i]}" if self.mode == "stage_rank8" else "shared_rank24"
            deltas = [(p.detach().float() - old[name]) for name, p in module.named_parameters()]
            result[label] = float(torch.sqrt(sum(d.square().sum() for d in deltas)).cpu())
        return result


class K12PhaseQVOAdapter(nn.Module):
    """K=12 recurrent global-attention adapters for RGB reconstruction.

    ``phase3_rank8`` assigns one rank-8 Q/V/O triplet to calls 0-3, 4-7,
    and 8-11. ``shared_rank8`` and ``shared_rank24`` reuse one adapter across
    all twelve calls, controlling per-call rank and total adapter parameters.
    All modes preserve the official model at initialization because every
    low-rank output projection is zero-initialized.
    """

    MODES = {"phase3_rank8", "shared_rank8", "shared_rank24"}
    STEPS = 12

    def __init__(self, dim: int, mode: str, residual_scale: float = 1.0):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if mode not in self.MODES:
            raise ValueError(f"unsupported K12 phase-LoRA mode {mode!r}; expected one of {sorted(self.MODES)}")
        if not math.isfinite(residual_scale) or residual_scale < 0:
            raise ValueError(f"residual_scale must be finite and nonnegative, got {residual_scale}")
        self.dim = int(dim)
        self.mode = mode
        self.residual_scale = float(residual_scale)
        self.rank = 8 if mode in {"phase3_rank8", "shared_rank8"} else 24
        count = 3 if mode == "phase3_rank8" else 1
        self.stage_adapters = nn.ModuleList([QVOStage(self.dim, self.rank) for _ in range(count)])

    @property
    def expected_parameters(self) -> int:
        return 6 * self.dim * self.rank * len(self.stage_adapters)

    def _adapter(self, step: int) -> QVOStage | None:
        step = int(step)
        if not 0 <= step < self.STEPS:
            return None
        index = step // 4 if self.mode == "phase3_rank8" else 0
        return self.stage_adapters[index]

    def q_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(step)
        return None if adapter is None else adapter.q(x) * self.residual_scale

    def v_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(step)
        return None if adapter is None else adapter.v(x) * self.residual_scale

    def o_delta(self, x: Tensor, step: int) -> Tensor | None:
        adapter = self._adapter(step)
        return None if adapter is None else adapter.o(x) * self.residual_scale

    def add_qv(self, packed_qkv: Tensor, x: Tensor, step: int) -> Tensor:
        adapter = self._adapter(step)
        if adapter is None:
            return packed_qkv
        d = self.dim
        q = packed_qkv[..., :d] + adapter.q(x) * self.residual_scale
        k = packed_qkv[..., d : 2 * d]
        v = packed_qkv[..., 2 * d :] + adapter.v(x) * self.residual_scale
        return torch.cat((q, k, v), dim=-1)

    def gradient_norms(self) -> dict[str, dict[str, float | bool]]:
        labels = ("early", "middle", "late") if self.mode == "phase3_rank8" else ("shared",)
        result = {}
        for label, module in zip(labels, self.stage_adapters, strict=True):
            grads = [p.grad.detach().float() for p in module.parameters() if p.grad is not None]
            finite = all(bool(torch.isfinite(g).all()) for g in grads)
            norm = float(torch.sqrt(sum(g.square().sum() for g in grads)).cpu()) if grads else 0.0
            result[label] = {"total": norm, "finite": finite}
        return result
