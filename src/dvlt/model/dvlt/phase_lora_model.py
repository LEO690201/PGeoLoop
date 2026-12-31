"""Official RGB-training wrapper for K12 loop-phase Q/V/O adapters."""
from __future__ import annotations

import logging
from typing import Any

from torch import nn

from .model import DVLT
from .phase_lora import K12PhaseQVOAdapter

logger = logging.getLogger(__name__)


class PhaseLoRADVLT(DVLT):
    """Freeze official DVLT weights and train only recurrent global-attention LoRA."""

    def __init__(self, phase_lora_mode: str, phase_lora_residual_scale: float = 1.0, **kwargs: Any):
        requested_finetune = kwargs.pop("finetune_mode", None)
        if requested_finetune not in (None, "phase_lora"):
            raise ValueError("PhaseLoRADVLT controls finetune_mode internally")
        num_steps = int(kwargs.get("num_steps", 16))
        min_steps = int(kwargs.get("min_steps", 8))
        inference_steps = kwargs.get("inference_steps")
        if (num_steps, min_steps, inference_steps) != (12, 12, 12):
            raise ValueError(
                "K12PhaseQVOAdapter requires num_steps=min_steps=inference_steps=12; "
                f"got {num_steps}, {min_steps}, {inference_steps}"
            )
        if kwargs.get("recurrence_mode", "gated") != "gated":
            raise ValueError("phase-LoRA pilot is defined for the official gated recurrent block")
        if kwargs.get("gradient_checkpointing_config") is None:
            kwargs["gradient_checkpointing_config"] = {
                "use_reentrant": False,
                "modules": ["recurrent_blocks"],
            }
        self.phase_lora_mode = phase_lora_mode
        self.phase_lora_residual_scale = float(phase_lora_residual_scale)
        super().__init__(finetune_mode=None, **kwargs)
        self.finetune_mode = "phase_lora"
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        adapter = self._phase_adapter()
        for parameter in adapter.parameters():
            parameter.requires_grad_(True)
        trainable = [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]
        if not trainable or any(".phase_lora." not in name for name in trainable):
            raise RuntimeError(f"unexpected trainable parameters for phase-LoRA: {trainable[:12]}")
        count = sum(parameter.numel() for parameter in adapter.parameters())
        if count != adapter.expected_parameters:
            raise RuntimeError(f"phase-LoRA parameter count mismatch: {count} != {adapter.expected_parameters}")
        logger.info(
            "phase-LoRA mode=%s residual_scale=%.3f, trainable=%d, expected=%d",
            self.phase_lora_mode,
            self.phase_lora_residual_scale,
            count,
            adapter.expected_parameters,
        )

    def build_model(self) -> nn.Module:
        model = super().build_model()
        if len(model.recurrent_blocks) != 1:
            raise ValueError(f"phase-LoRA requires one shared recurrent block, got {len(model.recurrent_blocks)}")
        attention = model.recurrent_blocks[0].global_attn.attn
        if getattr(attention, "phase_lora", None) is not None:
            raise ValueError("global attention already has a phase-LoRA module")
        attention.phase_lora = K12PhaseQVOAdapter(
            self.embed_dim, self.phase_lora_mode, self.phase_lora_residual_scale
        )
        return model

    def _phase_adapter(self) -> K12PhaseQVOAdapter:
        adapter = getattr(self.model.recurrent_blocks[0].global_attn.attn, "phase_lora", None)
        if not isinstance(adapter, K12PhaseQVOAdapter):
            raise RuntimeError("K12 phase-LoRA module was not attached to recurrent global attention")
        return adapter

    def _get_param_groups(self) -> dict[str, list[nn.Parameter]]:
        return {"phase_lora": list(self._phase_adapter().parameters())}

    def load_pretrained(self, *args: Any, **kwargs: Any):
        missing_keys, unexpected_keys = super().load_pretrained(*args, **kwargs)
        adapter_prefix = "recurrent_blocks.0.global_attn.attn.phase_lora."
        unexpected = list(unexpected_keys or [])
        bad_missing = [key for key in (missing_keys or []) if not key.startswith(adapter_prefix)]
        if unexpected or bad_missing:
            raise RuntimeError(
                "pretrained checkpoint/model mismatch outside new phase-LoRA parameters: "
                f"missing={bad_missing[:12]}, unexpected={unexpected[:12]}"
            )
        return missing_keys, unexpected_keys
