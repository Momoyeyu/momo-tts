"""Adapt the pinned GPT-SoVITS v2 pause detector to its acoustic decoder."""

import re
from contextlib import closing
from functools import wraps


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


def short_cue(inputs) -> int:
    """Return the number of Mandarin characters for a single eligible v2 cue."""
    if (
        inputs.get("text_lang") != "zh"
        or inputs.get("prompt_lang") != "ja"
        or not (inputs.get("prompt_text") or "").strip()
        or inputs.get("text_split_method") != "cut0"
        or inputs.get("streaming_mode") is not True
        or inputs.get("fixed_length_chunk")
    ):
        return 0
    match = _SHORT_HAN.fullmatch(inputs.get("text", ""))
    return len(match[1]) if match else 0


def _condition(args, prefix, chars):
    if not prefix or len(args) != 4:
        return args
    phones, lengths, prompt, bert = args
    # The pinned text frontend inserts a full stop before fewer than four
    # characters. Expect two phones per syllable and a final punctuation mark.
    # If normalization changed that layout, never risk removing real speech.
    start = prefix + int(chars < 4)
    width = start + 2 * chars + 1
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


def bind_chunks(pipeline, cue_length=lambda: 0):
    if pipeline.configs.version != "v2":
        return
    model = pipeline.t2s_model.model
    infer = model.infer_panel_naive

    @wraps(infer)
    def decode(*args, **kwargs):
        if not kwargs.get("streaming_mode") or kwargs.get("mute_emb_sim_matrix") is None:
            return infer(*args, **kwargs)
        chars = cue_length()
        if chars:
            prefix = len(pipeline.prompt_cache.get("phones") or ())
            conditioned = _condition(args, prefix, chars)
            if conditioned is not args:
                args = conditioned
                kwargs["max_len"] = args[0].shape[1]
        return _new_tokens(infer(*args, **kwargs))

    model.infer_panel_naive = decode
