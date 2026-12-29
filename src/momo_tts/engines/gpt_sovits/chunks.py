"""Adapt the pinned GPT-SoVITS v2 pause detector to its acoustic decoder."""

import re
from contextlib import closing
from functools import wraps
from typing import NamedTuple

from .reactions import avoid_stall, reaction_kind, recover, recover_japanese, recover_mandarin, recover_mixed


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
# Keep 12 codes around the transition, with a short margin after speech.
# Keep the full reference spectrum for SoVITS. Only the autoregressive model
# needs a short transition, so the reference words do not dominate a brief cue.
_CONTEXT_START = 17
_CONTEXT_END = 5
_SHORT_HAN = re.compile(r"([一-鿿]{2,6})[。？！.!?]?")
# One initial Latin word, a real comma, and two to six Mandarin characters.
_MIXED = re.compile(r"[A-Za-z]{2,5}， *([一-鿿](?: *[一-鿿]){1,5})[。？！.!?]?")

# This safeguard is for short dialogue with a Japanese reference. Longer
# readings and non-conversational text keep upstream timing.
_JA_LINE = re.compile(r"[ぁ-ゖァ-ヺー一-鿿]+(?:[、。][ぁ-ゖァ-ヺー一-鿿]+){0,2}[。！？.!?]?")
# A brief exclamation or hesitation may precede the two clauses.
# Keep both halves of the comma and the original punctuation.
_ZH_LINE = re.compile(r"([一-鿿]+)(?:(?:[。！？!?]|…{1,2})([一-鿿]+))?[，,]([一-鿿]+)[。！？.!?]?")


class Line(NamedTuple):
    """Decoder policy for one utterance, never the recording or transcript."""

    mandarin: int = 0
    reaction: int = 0
    mixed: bool = False
    lead: int = 0
    interlude: bool = False
    japanese_phrase: bool = False
    japanese_length: int = 0
    short_stop: bool = False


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
    speed = inputs.get("speed_factor", 1.0)
    conversational = len(text) <= 14 and speed >= 0.96
    if inputs["text_lang"] == "zh":
        if match := _SHORT_HAN.fullmatch(text):
            return Line(mandarin=len(match[1]))
        if conversational and len(text) <= 12 and (match := _MIXED.fullmatch(text)):
            return Line(mandarin=len(match[1].replace(" ", "")), mixed=True)
        # A slower request still needs protection. The gateway's slowest
        # delivery is quiet at 0.967 × 0.94, rounded to three places.
        if len(text) <= 14 and speed >= 0.909 and (match := _ZH_LINE.fullmatch(text)):
            first, middle, last = match.groups("")
            count = len(first) + len(middle) + len(last)
            if 5 <= count <= 10:
                return Line(mandarin=count, lead=len(first), interlude=bool(middle))
    elif conversational and _JA_LINE.fullmatch(text) and re.search(r"[ぁ-ゖァ-ヺ]", text):
        phrase = re.fullmatch(r"[ぁ-ゖァ-ヺ]{1,2}、[ぁ-ゖァ-ヺ一-鿿]{6,8}[。！？.!?]?", text)
        return Line(
            reaction=reaction_kind(text),
            japanese_phrase=phrase is not None,
            japanese_length=sum(c.isalnum() for c in text),
            short_stop=text[1:3] == "っ、",
        )
    return None


def _trailing_codes(reference, count):
    """Find recorded silence before the padding that v2 adds at 25 Hz."""
    if not isinstance(reference, (list, tuple)) or len(reference) != 1:
        return 0
    entry = reference[0]
    spectrum = entry[0] if isinstance(entry, tuple) and entry else entry
    shape = getattr(spectrum, "shape", ())
    recorded = count - 15  # 0.6 s of v2 padding
    if len(shape) != 3 or shape[0] != 1 or recorded < 12 or abs(shape[-1] - 2 * recorded) > 4:
        return 0
    power = spectrum.float().square().mean(1).sqrt().flatten()
    positions = (power >= power.max() * 0.023).nonzero().flatten()
    if positions.numel() < 8:
        return 0
    # A natural pause within a recording must not displace its last syllable.
    trailing = shape[-1] - 1 - int(positions[-1])
    return int(trailing / (shape[-1] / recorded))


def _condition(args, prefix, line, reference=None):
    if not prefix or len(args) != 4:
        return args
    phones, lengths, prompt, bert = args
    # The pinned text frontend inserts a full stop before fewer than four
    # characters. Expect two phones per syllable and a final punctuation mark.
    # If normalization changed that layout, never risk removing real speech.
    lead = line.lead or line.mandarin
    # v2 collapses consecutive ellipsis marks to one phone. A hesitant
    # opening needs the prepended stop to keep its first syllable audible.
    padding = int(not line.mixed and lead < 4)
    start = prefix if line.interlude else prefix + padding
    punctuation = 1 + bool(line.lead) + line.interlude
    width = prefix + padding + 2 * line.mandarin + punctuation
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
    shift = 0
    if not line.mixed and not line.lead:
        tail = _trailing_codes(reference, prompt.shape[1])
        if tail >= 3:
            # A short cue can otherwise see only silence. Longer clauses and
            # mixed language prompts need their existing onset safeguards.
            shift = min(tail, prompt.shape[1] - _CONTEXT_START)
    transition = prompt[:, -_CONTEXT_START - shift : -_CONTEXT_END - shift]
    return phones[:, start:], lengths - start, transition, bert[:, :, start:]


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
            conditioned = _condition(args, prefix, current, pipeline.prompt_cache.get("refer_spec"))
            if conditioned is args:
                # Keep an unexpected phone layout intact. A short comma
                # phrase can still stall after its first packet.
                call = generate if current.lead else infer
                return _new_tokens(call(*args, **kwargs))
            kwargs["max_len"] = conditioned[0].shape[1]
            if current.mixed:
                silence = pipeline.configs.mute_tokens["v2"]
                return _new_tokens(recover_mixed(infer, conditioned, kwargs, silence))
            if current.lead:
                silence = pipeline.configs.mute_tokens["v2"]
                return _new_tokens(recover_mandarin(generate, conditioned, kwargs, silence, current.mandarin))
            return _new_tokens(infer(*conditioned, **kwargs))

        if current.reaction:
            silence = pipeline.configs.mute_tokens["v2"]
            return _new_tokens(
                recover(
                    generate,
                    args,
                    kwargs,
                    silence,
                    current.reaction,
                    characters=current.japanese_length,
                    short_stop=current.short_stop,
                )
            )
        if current.japanese_phrase:
            silence = pipeline.configs.mute_tokens["v2"]
            return _new_tokens(recover_japanese(generate, args, kwargs, silence))
        return _new_tokens(generate(*args, **kwargs))

    model.infer_panel_naive = decode
