"""Noise and precision policy for the pinned IndexTTS 2.5 acoustic decoder."""

import torch

from .flow import FlowStep, supports


class AcousticDecoder(torch.nn.Module):
    """Keep the integrator and vocoder in FP32. Accelerate matrix products only.

    The pinned runtime exits its semantic autocast context before it calls the
    CFM decoder. Nesting here keeps the same number of flow steps and makes no
    process-wide changes to the upstream class or its checkpoint.
    """

    def __init__(self, decoder, *, bf16):
        super().__init__()
        self.decoder = decoder
        self.bf16 = bf16
        self.pinned = supports(decoder)
        if self.pinned and bf16:
            decoder.estimator = FlowStep(decoder.estimator)

    def inference(self, *args, **kwargs):
        # This is the initial acoustic noise, not the text decoder temperature.
        if self.pinned and len(args) <= 6:
            kwargs.setdefault("temperature", 0.5)
        if not self.bf16:
            return self.decoder.inference(*args, **kwargs)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            step = getattr(self.decoder, "estimator", None)
            if isinstance(step, FlowStep):
                return step.solve(self.decoder.inference, *args, **kwargs).float()
            return self.decoder.inference(*args, **kwargs).float()


def _headroom(_module, _inputs, waveform):
    # BigVGAN hard-clamps immediately after its last convolution. Scale the
    # full phrase once on-device before that clamp. Preserve quiet phrases
    # exactly, and leave a little room for peaks after resampling.
    peak = waveform.abs().amax(dim=-1, keepdim=True)
    return waveform / (peak / 0.9).clamp_min(1.0)


def prepare(model):
    vocoder = getattr(model, "bigvgan", None)
    if getattr(vocoder, "use_tanh_at_final", None) is False and isinstance(
        getattr(vocoder, "conv_post", None), torch.nn.Conv1d
    ):
        vocoder.conv_post.register_forward_hook(_headroom)
    bf16 = torch.cuda.is_bf16_supported()
    if bf16:
        from .semantic import accelerate

        accelerate(model)
    stages = model.s2mel.models
    stages["cfm"] = AcousticDecoder(stages["cfm"], bf16=bf16).eval()
    return torch.inference_mode()(model.infer)
