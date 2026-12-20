"""Optional CUDA graph for IndexTTS 2.5's repeated single-token GPT step.

Keep the pinned model's prefill, beam search, RNG, sampling and stopping rules.
The call site serializes model use. No graph or KV tensors cross worker boundaries.
"""

from __future__ import annotations

import logging
from functools import wraps

import torch
from indextts.gpt.model_v2 import GPT2InferenceModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

LOG = logging.getLogger(__name__)
# Covers typical dialogue. Long generations resume ordinary decoding at this
# boundary, using the same keys and values. The stack holds ~60 MiB for two beams.
CAPACITY = 256
BEAMS = 2


class DecodeGraph:
    def __init__(self, model, layers):
        first = layers[0][0]
        beams, heads, _, width = first.shape
        self.kv = first.new_zeros((beams, len(layers), 2, heads, CAPACITY, width))
        self.ids = first.new_zeros((beams, 1), dtype=torch.long)
        self.position = first.new_zeros((1,), dtype=torch.long)
        self.mel_position = first.new_zeros((1,), dtype=torch.long)
        self.mask = first.new_full((beams, 1, 1, CAPACITY), float("-inf"))
        self.model = model
        self.length = 0
        self.graph = None

    def begin(self, layers):
        self.length = layers[0][0].size(-2)
        # Every new utterance must be independent of previous voices and text,
        # including NaNs or very different padding in discarded cache entries.
        self.kv.zero_()
        self.mask.fill_(float("-inf"))
        for layer, (key, value) in enumerate(layers):
            self.kv[:, layer, 0, :, : self.length].copy_(key)
            self.kv[:, layer, 1, :, : self.length].copy_(value)

    def update(self, key, value, layer_idx, cache_kwargs=None):
        """GPT2Block's KV protocol. Writes into the captured cache in place."""
        keys, values = self.kv[:, layer_idx].unbind(1)
        keys.index_copy_(2, self.position, key)
        values.index_copy_(2, self.position, value)
        return keys, values

    def reorder_cache(self, beam_idx):
        """A beam can select the same parent twice. Gather before overwriting."""
        active = self.kv[..., : self.length, :]
        active.copy_(active.index_select(0, beam_idx))

    def as_tuple(self):
        return tuple(
            tuple(self.kv[:, layer, kind, :, : self.length] for kind in (0, 1))
            for layer in range(self.kv.size(1))
        )

    def _decode(self):
        model = self.model
        # The pinned transformer has no positional embeddings of its own.
        # Its zero-valued position term promotes the residual stream to FP32.
        token = model.embeddings(self.ids)
        offset = model.text_pos_embedding.emb(self.mel_position).unsqueeze(0)
        state = (token + offset).float()
        for block in model.transformer.h:
            state = block(
                state,
                past_key_value=self,
                cache_position=self.position,
                attention_mask=self.mask,
                use_cache=True,
            )[0]
        return model.lm_head(model.transformer.ln_f(state))

    def _capture(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decode()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self._decode()
        self.graph = graph

    def run(self, ids, attention):
        self.ids.copy_(ids)
        self.position.fill_(self.length)
        self.mel_position.fill_(self.length + 1 - self.model.cached_mel_emb.size(1))
        valid = self.mask[:, :, 0, : self.length + 1]
        valid.zero_().masked_fill_(attention.unsqueeze(1) == 0, float("-inf"))
        if self.graph is None:
            self._capture()
        self.graph.replay()
        # A failed allocation must leave the old cache length intact for fallback.
        logits = self.output.clone()
        self.length += 1
        return logits


class DialogueDecoder(GPT2InferenceModel):
    """Reuse existing modules by reference. Never patch torch or upstream code."""

    def __init__(self, original):
        super().__init__(
            original.config,
            original.transformer,
            original.text_pos_embedding,
            original.embeddings,
            original.final_norm,
            original.lm_head[1],
            kv_cache=True,
        )
        self.enabled = True
        self.step = None
        self.eval()

    @wraps(GPT2InferenceModel.forward)
    def forward(self, input_ids=None, past_key_values=None, attention_mask=None, **kwargs):
        past = past_key_values
        compatible = (
            self.enabled
            and input_ids is not None
            and tuple(input_ids.shape) == (BEAMS, 1)
            and attention_mask is not None
            and attention_mask.ndim == 2
            and attention_mask.size(0) == BEAMS
            and attention_mask.size(1) <= CAPACITY
            and kwargs.get("return_dict") is True
            and kwargs.get("use_cache") is True
            and not kwargs.get("output_attentions")
            and not kwargs.get("output_hidden_states")
            and not self.training
        )
        if compatible and (isinstance(past, DecodeGraph) or (isinstance(past, tuple) and past)):
            try:
                if self.step is None:
                    if torch.cuda.mem_get_info()[0] < 384 * 1024**2:
                        self.enabled = False
                        return super().forward(
                            input_ids=input_ids, past_key_values=past, attention_mask=attention_mask, **kwargs
                        )
                    self.step = DecodeGraph(self, past)
                if isinstance(past, tuple):
                    self.step.begin(past)
                if self.step.length + 1 == attention_mask.size(1):
                    logits = self.step.run(input_ids, attention_mask)
                    return CausalLMOutputWithCrossAttentions(logits=logits, past_key_values=self.step)
            except (RuntimeError, TypeError, AttributeError) as exc:
                # Retry the very same token through the original model. Capture
                # never samples, and length advances only on successful replay.
                self.enabled = False
                self.step = None
                LOG.warning("CUDA graph unavailable, using ordinary decoding (%s)", type(exc).__name__)
        if isinstance(past, DecodeGraph):
            past = past.as_tuple()
        return super().forward(
            input_ids=input_ids, past_key_values=past, attention_mask=attention_mask, **kwargs
        )


def accelerate(model):
    decoder = model.gpt.inference_model
    if (
        isinstance(decoder, GPT2InferenceModel)
        and decoder.kv_cache
        and not decoder.training
        and getattr(decoder.transformer, "_attn_implementation", "") == "sdpa"
        and decoder.embeddings.weight.dtype == torch.bfloat16
        and torch.cuda.mem_get_info()[0] > 768 * 1024**2
    ):
        model.gpt.inference_model = DialogueDecoder(decoder)
