"""Adapt the pinned GPT-SoVITS v2 pause detector to its acoustic decoder."""

import re
from contextlib import closing
from functools import wraps
from typing import NamedTuple

from .reactions import reaction_kind, recover, recover_mixed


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


class Line(NamedTuple):
    """Decoder policy for one utterance, never the recording or transcript."""

    mandarin: int = 0
    reaction: int = 0
    mixed: bool = False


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
    if inputs["text_lang"] == "zh":
        if match := _SHORT_HAN.fullmatch(text):
            return Line(mandarin=len(match[1]))
        if len(text) <= 12 and inputs.get("speed_factor", 1.0) >= 0.96 and (match := _MIXED.fullmatch(text)):
            return Line(mandarin=len(match[1].replace(" ", "")), mixed=True)
        return None
    if inputs.get("speed_factor", 1.0) >= 0.96 and (kind := reaction_kind(text)):
        return Line(reaction=kind)
    return None


def _condition(args, prefix, line):
    if not prefix or len(args) != 4:
        return args
    phones, lengths, prompt, bert = args
    # The pinned text frontend inserts a full stop before fewer than four
    # characters. Expect two phones per syllable and a final punctuation mark.
    # If normalization changed that layout, never risk removing real speech.
    start = prefix + int(not line.mixed and line.mandarin < 4)
    width = start + 2 * line.mandarin + 1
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
        if current.mandarin:
            prefix = len(pipeline.prompt_cache.get("phones") or ())
            conditioned = _condition(args, prefix, current)
            if conditioned is not args:
                args = conditioned
                kwargs["max_len"] = args[0].shape[1]
                if current.mixed:
                    silence = pipeline.configs.mute_tokens["v2"]
                    return _new_tokens(recover_mixed(infer, args, kwargs, silence))
        if current.reaction:
            silence = pipeline.configs.mute_tokens["v2"]
            return _new_tokens(recover(infer, args, kwargs, silence, current.reaction))
        return _new_tokens(infer(*args, **kwargs))

    model.infer_panel_naive = decode
