"""Model-local precision policy for the pinned IndexTTS 2.5 acoustic decoder."""

import torch


class AcousticDecoder(torch.nn.Module):
    """Keep the integrator and vocoder in FP32. Accelerate matrix products only.

    The pinned runtime exits its semantic autocast context before it calls the
    CFM decoder. Nesting here keeps the same number of flow steps and makes no
    process-wide changes to the upstream class or its checkpoint.
    """

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def inference(self, *args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.decoder.inference(*args, **kwargs).float()


def prepare(model):
    if torch.cuda.is_bf16_supported():
        from .semantic import accelerate

        accelerate(model)
        stages = model.s2mel.models
        stages["cfm"] = AcousticDecoder(stages["cfm"]).eval()
    return torch.inference_mode()(model.infer)
