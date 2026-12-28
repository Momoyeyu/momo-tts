"""Reuse the fixed-shape denoiser *within* one IndexTTS 2.5 utterance.

Only the DiT forward is captured. The upstream solver still draws the noise,
applies guidance, and integrates all 25 steps. Each new utterance gets its own
capture with no padding, truncation, or reuse of the last voice's inputs.
"""

import logging
import sys
from pathlib import Path

import torch

from .checkpoints import sha256

LOG = logging.getLogger(__name__)
MAX_FRAMES = 1280
MIN_FREE = 1024**3


# Capture only the known deterministic inference step. An alternate solver
# can use a different conditional batch, dropout, or data-dependent branching.
_SOURCES = {
    "flow_matching": "7f9e3f56d79f7bcc3c813d70a1736aeaa101927339622e9db056f1bf123dba41",
    "diffusion_transformer": "2582e9d57896fe2766d535d65eff07907a03b644bf8e21ea8f833e56d9191fdc",
    "gpt_fast.model": "e3f8b2882bc9868f1b02120a620b8f470113d5be4dc6fbb5cfa83b020a3bbf5c",
    "commons": "988945a9881fb03387e1e526b6d2bbe86b7bda6342229674a4d3d81c486e8812",
    "wavenet": "729b1a7039770b3fb3938be66492a26ced13edd260d5210c8ce2261215fdc9bf",
}


def supports(decoder):
    modules = "indextts.s2mel.modules."
    try:
        if type(decoder) is not sys.modules[modules + "flow_matching"].CFM:
            return False
        if type(decoder.estimator) is not sys.modules[modules + "diffusion_transformer"].DiT:
            return False
        return all(
            sha256(Path(sys.modules[modules + name].__file__)) == digest for name, digest in _SOURCES.items()
        )
    except (KeyError, OSError, AttributeError, TypeError):
        return False


class FlowStep(torch.nn.Module):
    """One serialized worker, one private stream and one reusable allocation pool."""

    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator
        self.enabled = True
        self.stream = None
        self.owner = None
        self.reset()

    def reset(self):
        self.active = False
        self.warmup = 2
        self.inputs = None
        self.output = None

    def disable(self, reason):
        self.enabled = False
        self.owner = None
        self.reset()
        LOG.warning("IndexTTS using ordinary flow steps (%s)", type(reason).__name__)

    def capture(self, args):
        self.inputs = tuple(x.clone() for x in args)
        graph = torch.cuda.CUDAGraph()
        # The previous graph keeps this private pool alive. The worker finishes
        # every replay on the same stream before reusing the pool. No output
        # aliases the pool outside forward(), and old graphs never run again.
        graph.capture_begin(pool=self.owner.pool() if self.owner is not None else None)
        try:
            self.output = self.estimator(*self.inputs)
        finally:
            graph.capture_end()
        self.owner = graph

    def forward(self, *args, **kwargs):
        if not self.active or kwargs or len(args) != 6:
            return self.estimator(*args, **kwargs)
        if self.warmup:
            self.warmup -= 1
            return self.estimator(*args)
        try:
            if self.inputs is None:
                self.capture(args)
            else:
                for previous, value in zip(self.inputs, args, strict=True):
                    if previous.shape != value.shape or previous.dtype != value.dtype:
                        self.active = False
                        break
                    previous.copy_(value)
            if self.active:
                self.owner.replay()
                return self.output.clone()
        except (AttributeError, RuntimeError, TypeError) as exc:
            # No solver step has been committed and DiT does not sample.
            self.disable(exc)
        return self.estimator(*args)

    def solve(self, inference, *args, **kwargs):
        # Pinned solver: (condition, lengths, reference mel, style, f0, steps).
        if (
            not self.enabled
            or self.training
            or len(args) != 6
            or args[4] is not None
            or args[5] != 25
            or not args[0].is_cuda
            or args[0].ndim != 3
            or args[0].size(0) != 1
            or args[0].size(1) > MAX_FRAMES
            or torch.is_grad_enabled()
            or kwargs.get("inference_cfg_rate", 0.5) <= 0
        ):
            return inference(*args, **kwargs)

        try:
            caller = self.ready_stream()
        except (AttributeError, RuntimeError, TypeError) as exc:
            self.disable(exc)
            caller = None
        if caller is None:
            return inference(*args, **kwargs)

        try:
            with torch.cuda.stream(self.stream):
                self.active = True
                result = inference(*args, **kwargs)
                result.record_stream(caller)
                return result
        finally:
            caller.wait_stream(self.stream)
            self.reset()

    def ready_stream(self):
        if torch.cuda.is_current_stream_capturing() or torch.cuda.mem_get_info()[0] < MIN_FREE:
            return None
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        return caller
