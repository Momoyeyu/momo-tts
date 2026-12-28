"""Bounded pre-playback recovery for short GPT-SoVITS v2 dialogue."""

import re
from contextlib import closing
from itertools import groupby

# Preserve explicit length marks, hesitation, and intentionally repeated words.
_INTERJECTION = re.compile(r"[ぁ-ゖァ-ヺ][。！？.!?]?")
_REACTION = re.compile(r"([ぁ-ゖァ-ヺ]{1,2})、([ぁ-ゖァ-ヺ一-鿿]{1,5})[。！？.!?]?")


def reaction_kind(text: str) -> int:
    """Number of spoken groups, zero when the original take must be left alone."""
    if _INTERJECTION.fullmatch(text):
        return 1
    match = _REACTION.fullmatch(text)
    if not match or match[1] == match[2] or len(set(match[1])) < len(match[1]):
        return 0
    body = match[2]
    return 0 if body == body[: len(body) // 2] * 2 else 2


def _stuck(values, silence):
    # v2 generates 25 codes/s. Distinguish a sustained vowel (480 ms)
    # from a real pause. A 1.6 s run of mute tokens on this path can also
    # indicate that generation stalled before the second word.
    return any(sum(1 for _ in run) >= (40 if code == silence else 12) for code, run in groupby(values))


def _retry_limit(tokens, silence, groups) -> int:
    """Return the maximum replacement length, or zero for normal speech."""
    if tokens is None:
        return 0
    length = tokens.shape[1]
    if length <= 32:
        # An early EOS after almost pure padding can produce a valid WAV
        # containing only a click. Let the replacement be *longer* here.
        if tokens.tolist()[0].count(silence) >= length - 3:
            return 72
    elif groups == 2 and length >= 64 and (length >= 112 or _stuck(tokens.tolist()[0], silence)):
        return min(72, length - 1)
    return 0


def _usable(tokens, silence, groups):
    # A short blank hypothesis can beat the original on duration alone.
    # Allow a brief interjection, require more speech when a second word follows.
    values = tokens.tolist()[0]
    return len(values) - values.count(silence) >= (18 if groups == 2 else 10) and not _stuck(values, silence)


def _redraw(infer, args, options, silence, limit, *, groups=2, temperature=0.96, retry_on_cap=False):
    # On this v2 revision forced stops have limit + 1 codes. Set the
    # chunk size above the cap so that shorter packets always include EOS.
    if options.get("early_stop_num", -1) >= 0:
        limit = min(limit, options["early_stop_num"])
    if limit < 12:
        return None
    retry = dict(
        options, early_stop_num=limit, chunk_length=limit + 1, top_k=8, top_p=0.95, temperature=temperature
    )
    for _ in range(2 if retry_on_cap and limit == 72 else 1):
        with closing(infer(*args, **retry)) as stream:
            other, complete = next(stream, (None, False))
        if not complete or other is None:
            break
        if other.shape[1] == limit + 1:
            continue
        if 12 <= other.shape[1] <= limit and _usable(other, silence, groups):
            return other
        break
    return None


def recover(infer, args, options, silence, groups):
    # A terminal first packet is safe to replace. Once the stream starts,
    # never decode twice, change its history, or withhold a packet.
    with closing(infer(*args, **options)) as stream:
        first = next(stream, None)
        if first is None:
            return
        tokens, final = first
        if not final:
            yield first
            yield from stream
            return
    limit = _retry_limit(tokens, silence, groups)
    if not limit:
        yield first
        return

    # After a long two-part take, a second forced stop can leave
    # only the opening vowel. In that case allow one final bounded draw.
    other = _redraw(
        infer,
        args,
        options,
        silence,
        limit,
        groups=groups,
        retry_on_cap=groups == 2 and tokens.shape[1] >= 112,
    )
    yield (other, True) if other is not None else first


def recover_mixed(infer, args, options, silence):
    """Only reconsider a six-second opener before any packet reaches the player."""
    with closing(infer(*args, **options)) as stream:
        first = next(stream, None)
        if first is None:
            return
        tokens, final = first
        if tokens is None or tokens.shape[1] < 150:
            yield first
            yield from stream
            return

        # For one short word and at most six Han characters, the comma
        # sometimes produces a long vowel before the second clause.
        # Keep at most one tail packet. Never interleave decoder states.
        tail = None if final else next(stream, None)
        if not final and (tail is None or not tail[1]):
            yield first
            if tail is not None:
                yield tail
            yield from stream
            return
    other = _redraw(infer, args, options, silence, 93, temperature=0.94)
    if other is not None:
        yield other, True
    else:
        yield first
        if tail is not None:
            yield tail
