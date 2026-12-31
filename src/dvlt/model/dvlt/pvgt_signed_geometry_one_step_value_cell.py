"""Signed K8-history residual with learned K8 geometry cue at K9 Value."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from dvlt.model.dvlt.pvgt_one_step_value_cell import PVGTOneStepValueCell


class PVGTSignedGeometryOneStepValueCell(PVGTOneStepValueCell):
    """Allow positive or negative bounded history residual per cell/head at K9."""

    def __init__(self, *, gate_mode: str = 'conditional', geometry_gate_style: str = 'additive', content_context: str = 'none', **kwargs):
        if gate_mode not in ('signed', 'instant', 'positive', 'negative'):
            raise ValueError(gate_mode)
        if geometry_gate_style not in ('additive', 'ray_signed', 'ray_vector'):
            raise ValueError(geometry_gate_style)
        if content_context not in ('none', 'history', 'current'):
            raise ValueError(content_context)
        super().__init__(source='history', **kwargs)
        self.gate_mode = gate_mode
        self.geometry_gate_style = geometry_gate_style
        self.content_context = content_context
        self.gate_bias = nn.Parameter(torch.zeros(self.heads))
        self.gate_feature_weights = nn.Parameter(torch.zeros(self.heads, 4))
        self.geometry_feature_weights = nn.Parameter(torch.zeros(self.heads, 7))
        self.geometry_content_weights = nn.Parameter(torch.zeros(self.heads, 6, self.cell_dim))
        self.content_mix_weights = nn.Parameter(torch.zeros(self.heads, 4))
        self._geometry_signal = None
        self.signal_cap_enabled = True
        self.force_zero_geometry_signal = False
        self.force_zero_geometry_content = False
        self.geometry_signal_sign = 1.0

    def clear(self):
        super().clear()
        self._geometry_signal = None

    def set_geometry_signal(self, signal: Tensor):
        if self._geometry_signal is not None or signal.ndim != 5 or signal.shape[-2:] != (self.heads, 3):
            raise RuntimeError('K8 geometry signal state or shape')
        if not torch.isfinite(signal).all() or signal.abs().max() > 1.00001:
            raise RuntimeError('K8 geometry signal values')
        with torch.inference_mode(False):
            if self.geometry_signal_sign not in (-1.0, 1.0):
                raise RuntimeError("geometry signal sign must be ±1")
            self._geometry_signal = (torch.zeros_like(signal) if self.force_zero_geometry_signal else signal * self.geometry_signal_sign).detach().clone().float()

    def _roll_history(self, history: Tensor):
        width = self._grid_width
        height = self._patches // width
        return torch.roll(history.reshape(history.shape[0], history.shape[1], height,
                                          width, self.heads, self.cell_dim),
                          shifts=width // 2, dims=3).reshape_as(history)

    def modify_value(self, value: Tensor, step: int, tokens_per_view: int,
                     special_tokens: int):
        if step != 9 or not self.enabled or not self.value_enabled:
            return value
        if self._state is None or self._anchor is None:
            raise RuntimeError('K8/anchor cell missing before K9 Value')
        history = self._state - self._anchor
        patch = self._patch_heads(value, tokens_per_view, special_tokens).detach().float()
        hidden = torch.tanh(torch.einsum(
            'bsphd,hdr->bsphr', F.layer_norm(patch, (self.head_dim,)), self.down.float()))
        current = torch.einsum('bsphr,hrc->bsphc', hidden, self.up.float())
        cap = self.cell_budget * self._anchor.norm(dim=-1, keepdim=True)
        current_clip = (cap / current.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        current = current * current_clip
        mode = self.gate_mode
        if mode == 'signed':
            cosine = F.cosine_similarity(history, current, dim=-1, eps=1e-8)
            discrepancy = ((history-current).norm(dim=-1) /
                           cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.)
            features = torch.stack((cosine, torch.log1p(discrepancy),
                (history.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.),
                (current.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.)), dim=-1)
            if self._geometry_signal is None or self._geometry_signal.shape != history.shape[:-1] + (3,):
                raise RuntimeError('K8 geometry unavailable for signed gate')
            geo=self._geometry_signal
            geo_features=torch.cat((geo,(geo.abs()>1e-6).float(),geo.abs().mean(dim=-1,keepdim=True)),dim=-1)
            latent_logit = (self.gate_bias.view(1, 1, 1, -1) +
                torch.einsum('bsphf,hf->bsph', features, self.gate_feature_weights))
            if self.geometry_gate_style == 'additive':
                logit = latent_logit + torch.einsum(
                    'bsphf,hf->bsph', geo_features, self.geometry_feature_weights)
                gate = torch.tanh(logit).unsqueeze(-1)
                signed_ray_proposal = None
            else:
                valid_stage = (geo.abs() > 1e-6).float()
                stage_weight = torch.softmax(self.geometry_feature_weights[:, :3], dim=-1)
                stage_weight = stage_weight.view(1, 1, 1, self.heads, 3)
                available_weight = (stage_weight * valid_stage).sum(dim=-1)
                signed_ray_proposal = (stage_weight * geo).sum(dim=-1) / available_weight.clamp_min(1e-8)
                signed_ray_proposal = torch.where(available_weight > 0, signed_ray_proposal, 0.)
                geo_confidence = torch.stack((valid_stage.mean(dim=-1), geo.abs().mean(dim=-1),
                    geo.abs().amax(dim=-1), geo.abs().std(dim=-1, unbiased=False)), dim=-1)
                amplitude = torch.sigmoid(latent_logit + torch.einsum(
                    'bsphf,hf->bsph', geo_confidence, self.geometry_feature_weights[:, 3:]))
                gate = (torch.tanh(4. * signed_ray_proposal) * amplitude).unsqueeze(-1)
            # Diagnostics only: measure whether the signed gate follows the ray cue.
            cue = geo.detach().mean(dim=-1)
            signed_gate = gate.detach().squeeze(-1)
            valid_cue = (geo.detach().abs() > 1e-6).any(dim=-1)
            if valid_cue.sum() > 1:
                cue_valid = cue[valid_cue]
                gate_valid = signed_gate[valid_cue]
                centered_cue = cue_valid - cue_valid.mean()
                centered_gate = gate_valid - gate_valid.mean()
                gate_geometry_corr = float((centered_cue * centered_gate).mean() /
                    (centered_cue.square().mean().sqrt() *
                     centered_gate.square().mean().sqrt()).clamp_min(1e-8))
                gate_geometry_sign_agreement = float(((cue_valid * gate_valid) > 0).float().mean())
            else:
                gate_geometry_corr = None
                gate_geometry_sign_agreement = None
        else:
            gate_geometry_corr = None
            gate_geometry_sign_agreement = None
            level = {'instant': 0., 'positive': 1., 'negative': -1.}[mode]
            gate = history.new_full(history.shape[:-1] + (1,), level)
        geometry_content = torch.zeros_like(current)
        content_base = None
        if mode == 'signed' and self.geometry_gate_style == 'ray_vector' and not self.force_zero_geometry_content:
            # Keep the three signed stages and their validity separate in K9 Value.
            # Zero initialization leaves the running ray-signed model unchanged.
            stage_features = torch.cat((geo, (geo.abs() > 1e-6).float()), dim=-1)
            geometry_content = cap * torch.tanh(torch.einsum(
                'bsphf,hfc->bsphc', stage_features, self.geometry_content_weights.float()))
            if self.content_context != 'none':
                content_base = geometry_content
                context = history if self.content_context == 'history' else current
                if self.content_context == 'history' and getattr(self, 'content_context_roll', False):
                    context = self._roll_history(context)
                context_norm = context.norm(dim=-1, keepdim=True)
                direction = context / context_norm.clamp_min(1e-8)
                parallel = (geometry_content * direction).sum(dim=-1, keepdim=True) * direction
                features = torch.stack((
                    F.cosine_similarity(geometry_content, context, dim=-1, eps=1e-8),
                    (context_norm.squeeze(-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.),
                    (geo.abs() > 1e-6).float().mean(dim=-1),
                    (geometry_content.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).clamp(max=2.),
                ), dim=-1)
                mix = torch.tanh(torch.einsum(
                    'bsphf,hf->bsph', features, self.content_mix_weights.float())).unsqueeze(-1)
                mix = mix * (context_norm > 1e-8)
                geometry_content = geometry_content + mix * (2. * parallel - geometry_content)
        signal = current + gate * history + geometry_content
        if self.signal_cap_enabled:
            signal_clip = (cap / signal.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
            signal = signal * signal_clip
        else:
            signal_clip = torch.ones_like(cap).expand_as(signal[..., :1])
        content_diagnostics = {'content_context': self.content_context,
            'content_mix_abs_mean': None, 'content_context_geo_cosine_mean': None,
            'content_modulation_preclip_cell_ratio': None,
            'content_modulation_postclip_cell_ratio': None,
            'content_modulation_retained_fraction': None}
        if getattr(self, 'content_diagnostics_enabled', False) and content_base is not None:
            with torch.no_grad():
                base_signal = current.detach() + gate.detach() * history.detach() + content_base.detach()
                if self.signal_cap_enabled:
                    base_scale = (cap.detach() / base_signal.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
                    base_signal = base_signal * base_scale
                pre = ((geometry_content.detach() - content_base.detach()).norm(dim=-1) /
                       cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
                post = ((signal.detach() - base_signal).norm(dim=-1) /
                        cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
                content_diagnostics.update({
                    'content_mix_abs_mean': float(mix.detach().abs().mean()),
                    'content_context_geo_cosine_mean': float(features[..., 0].detach().mean()),
                    'content_modulation_preclip_cell_ratio': float(pre),
                    'content_modulation_postclip_cell_ratio': float(post),
                    'content_modulation_retained_fraction': float(post / pre) if float(pre) > 1e-8 else None,
                })
        # Detached diagnostics: does the cell cap erase the K8-history gate effect?
        with torch.no_grad():
            pre_effect = ((gate.detach() * history.detach()).norm(dim=-1) /
                          cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
            post_effect = ((signal.detach() - current.detach()).norm(dim=-1) /
                           cap.detach().squeeze(-1).clamp_min(1e-8)).mean()
            gate_cap_diagnostics = {
                'history_current_cosine_mean': float(F.cosine_similarity(
                    history.detach(), current.detach(), dim=-1, eps=1e-8).mean()),
                'gate_effect_preclip_cell_ratio': float(pre_effect),
                'gate_effect_postclip_cell_ratio': float(post_effect),
                'gate_effect_retained_fraction': float(post_effect / pre_effect) if float(pre_effect) > 1e-8 else None,
            }
        raw = torch.einsum('bsphc,hcd->bsphd', signal, self.read.float()) * self.dose
        batch, heads, tokens, dim = value.shape
        raw = raw.permute(0, 3, 1, 2, 4)
        zeros = raw.new_zeros((batch, heads, self._views, self._special, dim))
        raw = torch.cat((zeros, raw), dim=3).reshape_as(value)
        value_f = value.detach().float()
        ratio = (self.value_budget * value_f.norm(dim=-1, keepdim=True) /
                 raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.)
        delta = raw * ratio
        result = value + delta.to(value.dtype)
        self._read_stats.append({'step': step, 'gate_mode': mode,
            'geometry_gate_style': self.geometry_gate_style,
            'signed_ray_proposal_mean': float(signed_ray_proposal.mean().detach()) if mode == 'signed' and signed_ray_proposal is not None else None,
            'signed_ray_proposal_abs_mean': float(signed_ray_proposal.abs().mean().detach()) if mode == 'signed' and signed_ray_proposal is not None else None,
            'geometry_valid_fraction': float((geo.abs() > 1e-6).float().mean().detach()) if mode == 'signed' else None,
            'geometry_weight_norm': float(self.geometry_feature_weights.norm().detach()),
            'geometry_content_weight_norm': float(self.geometry_content_weights.norm().detach()),
            'geometry_content_cell_ratio': float((geometry_content.norm(dim=-1) / cap.squeeze(-1).clamp_min(1e-8)).mean().detach()),
            'latent_weight_norm': float(self.gate_feature_weights.norm().detach()),
            'gate_mean': float(gate.mean().detach()),
            'gate_std': float(gate.squeeze(-1).std(dim=(0, 1, 2), unbiased=False).mean().detach()),
            'gate_positive_fraction': float((gate > .01).float().mean().detach()),
            'gate_negative_fraction': float((gate < -.01).float().mean().detach()),
            'gate_geometry_corr': gate_geometry_corr,
            'gate_geometry_sign_agreement': gate_geometry_sign_agreement,
            'value_delta_ratio': float((delta.norm(dim=-1) /
                value_f.norm(dim=-1).clamp_min(1e-8)).mean().detach()),
            'value_clip_fraction': float((ratio < 1).float().mean().detach()),
            'value_changed_fraction': float((result != value).float().mean().detach()),
            'current_clip_fraction': float((current_clip < 1).float().mean().detach()),
            'signal_clip_fraction': float((signal_clip < 1).float().mean().detach()),
            **gate_cap_diagnostics, **content_diagnostics})
        self.last_stats = {'writes': list(self._write_stats), 'reads': list(self._read_stats),
            'cell_delta_ratio': float((history.norm(dim=-1) /
                self._anchor.norm(dim=-1).clamp_min(1e-8)).mean().detach())}
        return result
