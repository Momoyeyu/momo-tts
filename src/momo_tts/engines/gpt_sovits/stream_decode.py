"""Reuse the fixed work *between* dynamic attention calls in GPT-SoVITS v2.

This is an inference-only adapter for the serialized, single-utterance path.
Prefill, sampling, stopping, the acoustic decoder and the reference stay upstream.
No padding: PyTorch can change its reduction order at a different KV length.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

LOG = logging.getLogger(__name__)
# This is an optimization boundary, never an utterance limit.
CAPACITY = 768
MIN_FREE = 384 * 1024**2


class Layer:
    def __init__(self, block, sample, position):
        self.block = block
        self.position = position
        self.state = torch.zeros_like(sample)
        self.attended = torch.zeros_like(sample)
        self.keys = sample.new_zeros(1, CAPACITY, sample.size(-1))
        self.values = torch.zeros_like(self.keys)

    def project(self):
        layer = self.block
        q, k, v = F.linear(self.state, layer.qkv_w, layer.qkv_b).chunk(3, dim=-1)
        self.keys.index_copy_(1, self.position, k)
        self.values.index_copy_(1, self.position, v)
        return q.view(1, 1, layer.num_heads, -1).transpose(1, 2)

    def _finish(self, following):
        layer = self.block
        x = self.state + F.linear(self.attended, layer.out_w, layer.out_b)
        x = F.layer_norm(x, [layer.hidden_dim], layer.norm_w1, layer.norm_b1, layer.norm_eps1)
        x = x + layer.mlp.forward(x)
        output = F.layer_norm(x, [layer.hidden_dim], layer.norm_w2, layer.norm_b2, layer.norm_eps2)
        if following is None:
            return output
        # Feed this layer's output directly into the next projection. Keep
        # its storage live for the next graph, including the residual input.
        following.state = output
        return following.project()

    def capture(self, following):
        # Called only on the dedicated capture stream. The high-level graph
        # context synchronizes the device and forces a Python GC *per layer*.
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        try:
            self.output = self._finish(following)
        finally:
            self.graph.capture_end()

    def step(self, q, length):
        heads = self.block.num_heads
        k = self.keys[:, :length].view(1, length, heads, -1).transpose(1, 2)
        v = self.values[:, :length].view(1, length, heads, -1).transpose(1, 2)
        attention = F.scaled_dot_product_attention(q, k, v)
        self.attended.copy_(attention.transpose(1, 2).reshape(1, 1, -1))
        self.graph.replay()
        return self.output


class StreamDecoder:
    """The pinned decoder returns lists of keys and values, one pair per layer."""

    def __init__(self, decoder):
        self.original = decoder
        self.layers = []
        self.enabled = True
        self.steps = 0
        self.length = 0
        self.cache = None

    def process_prompt(self, *args, **kwargs):
        self.length = 0
        self.cache = None
        return self.original.process_prompt(*args, **kwargs)

    def _initialize(self, x):
        stream = torch.cuda.Stream()
        self.position = x.new_zeros(1, dtype=torch.long)
        layers = [Layer(block, x, self.position) for block in self.original.blocks]
        pairs = list(zip(layers, [*layers[1:], None], strict=True))
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    for layer, following in pairs:
                        layer._finish(following)
                stream.synchronize()
                for layer, following in pairs:
                    layer.capture(following)
        finally:
            current.wait_stream(stream)
        self.layers = layers

    @torch.no_grad()
    def prepare(self):
        """Prime this worker on the loaded weights, without any user text or voice."""
        weight = getattr(self.original.blocks[0], "qkv_w", None)
        if weight is None or not weight.is_cuda or weight.dtype != torch.float16:
            self.enabled = False
            return
        try:
            if torch.cuda.mem_get_info()[0] < MIN_FREE:
                self.enabled = False
                return
            sample = weight.new_zeros((1, 1, self.original.blocks[0].hidden_dim))
            self._initialize(sample)
            # Instantiate graphs on the worker stream before accepting a request.
            self._decode(sample)
            torch.cuda.current_stream().synchronize()
            self.cache = None
            self.length = self.steps = 0
        except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
            self._disable(exc)

    def _disable(self, exc):
        self.layers = []
        self.cache = None
        self.enabled = False
        LOG.warning("Using native GPT decoder after graph error (%s)", type(exc).__name__)

    def _begin(self, keys, values):
        length = keys[0].size(1)
        # Overwrite the whole visible prefix on each speaker, text or language
        # change. No unfilled suffix is ever passed to attention.
        for layer, k, v in zip(self.layers, keys, values, strict=True):
            layer.keys[:, :length].copy_(k)
            layer.values[:, :length].copy_(v)
        self.length = length

    def _decode(self, x):
        self.layers[0].state.copy_(x)
        self.position.fill_(self.length)
        q = self.layers[0].project()
        end = self.length + 1
        for layer in self.layers:
            q = layer.step(q, end)
        # Return independent hidden states, not references to the next replay.
        result = q.clone()
        keys = [layer.keys[:, :end] for layer in self.layers]
        values = [layer.values[:, :end] for layer in self.layers]
        self.length = end
        self.steps += 1
        self.cache = (keys, values)
        return result, keys, values

    def decode_next_token(self, x, k_cache, v_cache, attn_mask=None, torch_sdpa=True):
        compatible = (
            self.enabled
            and x.is_cuda
            and x.dtype == torch.float16
            and x.ndim == 3
            and x.shape[:2] == (1, 1)
            and attn_mask is None
            and torch_sdpa
            and not torch.is_grad_enabled()
            and bool(k_cache)
            and len(k_cache) == len(v_cache) == len(self.original.blocks)
            and k_cache[0].size(1) < CAPACITY
        )
        if compatible and self.layers:
            try:
                if (
                    self.cache is None
                    or k_cache is not self.cache[0]
                    or v_cache is not self.cache[1]
                    or k_cache[0].size(1) != self.length
                ):
                    self._begin(k_cache, v_cache)
                return self._decode(x)
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                # The failed write was at exactly length, outside the previous
                # cache views. Retry the same token on unmodified inputs.
                self._disable(exc)
        self.cache = None
        return self.original.decode_next_token(x, k_cache, v_cache, attn_mask, torch_sdpa)


def accelerate(pipeline):
    if getattr(pipeline.configs, "version", None) != "v2":
        return
    model = pipeline.t2s_model.model
    original = getattr(model, "t2s_transformer", None)
    if not model.training and getattr(original, "blocks", None) and not isinstance(original, StreamDecoder):
        decoder = StreamDecoder(original)
        decoder.prepare()
        if decoder.enabled:
            model.t2s_transformer = decoder
