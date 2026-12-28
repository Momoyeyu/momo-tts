"""Adapt the pinned GPT-SoVITS v2 pause detector to its acoustic decoder."""

import re
from contextlib import closing
from functools import wraps
from typing import NamedTuple

from .reactions import avoid_stall, reaction_kind, recover, recover_mandarin, recover_mixed


def _new_tokens(stream):
    # infer_panel_naive returns y[:, cursor:] including the lookahead it used to
    # find a pause. The next cursor advances only to the pause. Each view is
    # offset from the start of the *whole* utterance, including its prompt.
    # TTS.run concatenates these deltas before applying its own acoustic overlap.
    end = 0
    with closing(stream):
        for tokens, final in stream:
            if tokens is not None:
                start = tokens.storage_offset()
                stop = start + tokens.shape[1]
                if stop <= end:
                    if final:
                        # Flush the decoder's held tail even when EOS immediately
                        # followed the final lookahead.
                        yield None, True
                    continue
                if start < end:
                    tokens = tokens[:, end - start :]
                end = stop
            yield tokens, final


# v2 appends 9,600 silent samples at 16 kHz before encoding at 25 Hz.
# Start 2 tokens before that boundary and omit the final 5 padded tokens.
# Keep the full reference spectrum for SoVITS. Only the autoregressive model
# needs a short transition, so the reference words do not dominate a brief cue.
_CONTEXT_START = 17
_CONTEXT_END = 5
_SHORT_HAN = re.compile(r"([一-鿿]{2,6})[。？！.!?]?")
# One initial Latin word, a real comma, and two to six Mandarin characters.
_MIXED = re.compile(r"[A-Za-z]{2,5}， *([一-鿿](?: *[一-鿿]){1,5})[。？！.!?]?")

# This safeguard is for short dialogue with a Japanese reference. Longer
# readings, deliberate pauses and non-conversational text keep upstream timing.
_JA_LINE = re.compile(r"[ぁ-ゖァ-ヺー一-鿿]+(?:[、。][ぁ-ゖァ-ヺー一-鿿]+){0,2}[。！？.!?]?")
_ZH_LINE = re.compile(r"([一-鿿]+)[，,]([一-鿿]+)[。！？.!?]?")


class Line(NamedTuple):
    """Decoder policy for one utterance, never the recording or transcript."""

    mandarin: int = 0
    reaction: int = 0
    mixed: bool = False
    before_comma: int = 0


def dialogue_line(inputs) -> Line | None:
    if (
        inputs.get("text_lang") not in ("zh", "ja")
        or inputs.get("prompt_lang") != "ja"
        or not (inputs.get("prompt_text") or "").strip()
        or inputs.get("text_split_method") != "cut0"
        or inputs.get("streaming_mode") is not True
        or inputs.get("fixed_length_chunk")
    ):
        return None
    text = inputs.get("text") or ""
    conversational = len(text) <= 14 and inputs.get("speed_factor", 1.0) >= 0.96
    if inputs["text_lang"] == "zh":
        if match := _SHORT_HAN.fullmatch(text):
            return Line(mandarin=len(match[1]))
        if conversational and len(text) <= 12 and (match := _MIXED.fullmatch(text)):
            return Line(mandarin=len(match[1].replace(" ", "")), mixed=True)
        if conversational and (match := _ZH_LINE.fullmatch(text)):
            first, second = match.groups()
            count = len(first) + len(second)
            if 5 <= count <= 10:
                return Line(mandarin=count, before_comma=len(first))
    elif conversational and _JA_LINE.fullmatch(text) and re.search(r"[ぁ-ゖァ-ヺ]", text):
        return Line(reaction=reaction_kind(text))
    return None


def _condition(args, prefix, line):
    if not prefix or len(args) != 4:
        return args
    phones, lengths, prompt, bert = args
    # The pinned text frontend inserts a full stop before fewer than four
    # characters. Expect two phones per syllable and a final punctuation mark.
    # If normalization changed that layout, never risk removing real speech.
    lead = line.before_comma or line.mandarin
    start = prefix + int(not line.mixed and lead < 4)
    # The comma has a phone of its own. Both clauses, that pause and the
    # final punctuation belong to the target, never to the prompt.
    width = start + 2 * line.mandarin + (2 if line.before_comma else 1)
    if line.mixed and len(phones.shape) == 2:
        # English has a variable number of phones. Preserve the complete
        # target, including all pauses. Require room for the initial word.
        if phones.shape[1] < width + 1:
            return args
        width = phones.shape[1]
    if (
        prompt is None
        or len(prompt.shape) != 2
        or prompt.shape[0] != 1
        or prompt.shape[1] < _CONTEXT_START
        or phones.shape != (1, width)
        or lengths.shape != (1,)
        or len(bert.shape) != 3
        or bert.shape[0] != 1
        or bert.shape[2] != width
    ):
        return args
    return phones[:, start:], lengths - start, prompt[:, -_CONTEXT_START:-_CONTEXT_END], bert[:, :, start:]


def bind_chunks(pipeline, line=lambda: None):
    if pipeline.configs.version != "v2":
        return
    model = pipeline.t2s_model.model
    infer = model.infer_panel_naive

    @wraps(infer)
    def decode(*args, **kwargs):
        if not kwargs.get("streaming_mode") or kwargs.get("mute_emb_sim_matrix") is None:
            return infer(*args, **kwargs)
        current = line()
        if current is None:
            return _new_tokens(infer(*args, **kwargs))

        def generate(*inputs, **options):
            return avoid_stall(model, infer(*inputs, **options))

        if current.mandarin:
            prefix = len(pipeline.prompt_cache.get("phones") or ())
            conditioned = _condition(args, prefix, current)
            if conditioned is args:
                return _new_tokens(infer(*args, **kwargs))
            kwargs["max_len"] = conditioned[0].shape[1]
            if current.mixed:
                silence = pipeline.configs.mute_tokens["v2"]
                return _new_tokens(recover_mixed(infer, conditioned, kwargs, silence))
            if current.before_comma:
                silence = pipeline.configs.mute_tokens["v2"]
                return _new_tokens(recover_mandarin(generate, conditioned, kwargs, silence, current.mandarin))
            return _new_tokens(infer(*conditioned, **kwargs))

        if current.reaction:
            silence = pipeline.configs.mute_tokens["v2"]
            return _new_tokens(recover(generate, args, kwargs, silence, current.reaction))
        return _new_tokens(generate(*args, **kwargs))

    model.infer_panel_naive = decode
