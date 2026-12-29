"""Guard short GPT-SoVITS v2 dialogue against stalled codes and premature endings."""

import re
from collections import Counter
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


def recover(infer, args, options, silence, groups, *, characters=0, short_stop=False):
    # A Japanese sokuon followed by a comma can produce two packets:
    # a very short gasp and an empty flush. Only for these brief cues,
    # give the model time for the following word before opening the stream.
    if groups == 2 and short_stop:
        options = dict(options, chunk_length=max(options.get("chunk_length", 0), 31))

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
    if groups == 2 and characters >= 5 and tokens is not None:
        minimum = 4 * characters
        duration = tokens.shape[1]
        # An elongated vowel can hide missing words after a short stop.
        # Preserve actual length marks and repeated words via reaction_kind.
        sustained = (
            short_stop and duration >= 34 and _concentrated(tokens[:, -24:].tolist()[0], silence, 17, 10)
        )
        if duration < max(minimum, 30 if short_stop else 0) or sustained:
            # For a cut-off response require at least 160 ms more speech.
            # A sustained vowel can already be too long.
            threshold = max(minimum + 3, 34 if sustained else duration + 4)
            for _ in range(2):
                other = _redraw(infer, args, options, silence, 72, temperature=1.08)
                if other is not None and other.shape[1] >= threshold and not _humming(other, silence):
                    yield other, True
                    return
            yield first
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


def _concentrated(span, silence, threshold, distinct):
    histogram = Counter(span)
    histogram.pop(silence, None)
    if not 3 <= len(histogram) <= distinct:
        return False
    return sum(n for _, n in histogram.most_common(3)) >= threshold


def _humming(codes, silence):
    """A few alternating codes can sustain a hum without an identical-code run."""
    if codes is None or codes.shape[1] < 24:
        return False
    # Read only the opening 3 seconds. Ignore silent codes and isolated
    # vowels. The identical-code safeguard already handles constant runs.
    values = codes[:, :72].tolist()[0]

    if len(values) < 32:
        return _concentrated(values[:24], silence, 17, 8)
    return any(_concentrated(values[i : i + 32], silence, 22, 10) for i in range(0, len(values) - 31, 8))


def _check_take(infer, args, options, silence, *, minimum, maximum, limit, temperature, mixed=False):
    """Inspect only takes that can still be replaced without a rewind."""
    with closing(infer(*args, **options)) as stream:
        first = next(stream, None)
        if first is None:
            return
        codes, final = first
        # Short language switches and ordinary streaming packets go
        # straight through. Check a short opening only when a pause split
        # it off early. It may consist entirely of a synthesized hum.
        if codes is None:
            yield first
            yield from stream
            return
        duration = codes.shape[1]
        inspect = (final and duration >= 48) or (not final and not mixed and duration >= 24)
        stalled = inspect and _humming(codes, silence)
        too_long = duration > maximum or (mixed and final and duration >= 115)
        if not (stalled or too_long or (final and duration < minimum)):
            yield first
            yield from stream
            return
        # The decoder has one KV cache. Finish the original before another
        # draw, or return it intact. Never seek back after yielding audio.
        packets = [first]
        # Ordinary oversized openers only look for a final flush. An
        # alternating hum can span several packets. Keep at most five
        # continuations and stop looking ahead past 220 semantic frames.
        for _ in range(5 if stalled else 1):
            if packets[-1][1] or (stalled and duration > 220):
                break
            tail = next(stream, None)
            if tail is None:
                break
            packets.append(tail)
            if tail[0] is not None:
                duration += tail[0].shape[1]
        if not packets[-1][1]:
            yield from packets
            yield from stream
            return

    if stalled or (mixed and 115 <= codes.shape[1] <= maximum):
        temperature = 0.99
        minimum = max(minimum, 24)
    # Permit one last draw only for a hum whose *first* packet by
    # itself already exceeds the entire sentence budget.
    attempts = 2 if stalled and codes.shape[1] > maximum else 1
    for _ in range(attempts):
        other = _redraw(infer, args, options, silence, limit, temperature=temperature)
        if other is not None and other.shape[1] >= minimum and not _humming(other, silence):
            yield other, True
            return
    yield from packets


def recover_japanese(infer, args, options, silence):
    """A short Japanese lead followed by a complete phrase, with no explicit hold."""
    with closing(infer(*args, **options)) as stream:
        first = next(stream, None)
        if first is None:
            return
        codes, final = first
        if not final or codes is None or codes.shape[1] < 80 or not _humming(codes, silence):
            yield first
            yield from stream
            return
    other = _redraw(infer, args, options, silence, 93, temperature=0.99)
    if other is not None and other.shape[1] >= 26 and not _humming(other, silence):
        yield other, True
    else:
        yield first


def recover_mixed(infer, args, options, silence):
    """A short initial English word and up to six Han characters."""
    return _check_take(
        infer, args, options, silence, minimum=0, maximum=149, limit=93, temperature=0.94, mixed=True
    )


def avoid_stall(model, source):
    """Break a v2 self-loop in the current take, even after a packet left.

    The pinned decoder embeds the full prompt once and then the single most
    recent code. After a long identical run, exclude just that code from the
    next few predictions. Never drop a frame, force EOS, or replay the prefix.
    """
    embedding = getattr(model, "ar_audio_embedding", None)
    output = getattr(model, "ar_predict_layer", None)
    if embedding is None or output is None:
        yield from source
        return

    import torch

    recent = []
    blocked = None

    def observe(_layer, inputs):
        nonlocal blocked
        code = inputs[0]
        if code.shape != (1, 1):
            # The reference belongs to the speaker, not the generated speech.
            recent.clear()
            blocked = None
            return
        recent.append(code)
        # At 25 Hz inspect a 640 ms window every 320 ms. A long run of one
        # code (often the mute code) can otherwise continue up to the model
        # limit. No new per-token synchronization or lookahead is needed.
        if len(recent) == 16:
            values = torch.cat(recent, dim=1).tolist()[0]
            blocked = values[0] if values.count(values[0]) == len(values) else None
            del recent[:8]

    def constrain(_layer, _inputs, logits):
        if blocked is not None:
            logits[:, blocked] = float("-inf")

    # The worker serializes requests per pipeline. Only this inference owns
    # the two hooks. They also leave on cancellation or an exception.
    with (
        closing(source),
        embedding.register_forward_pre_hook(observe),
        output.register_forward_hook(constrain),
    ):
        yield from source


def recover_mandarin(infer, args, options, silence, characters):
    """Retry an implausible two-clause take only while it is still private."""
    # Match the acoustic transition only on the two gateway profiles. Keep
    # explicit sampling options from other v2 clients.
    profile = (options.get("top_k"), options.get("top_p"), options.get("temperature"))
    if profile in ((5, 0.90, 0.77), (8, 0.92, 0.98)):
        options = dict(options, top_k=8, top_p=0.94, temperature=0.95)
    # Wide empirical bounds in 25 Hz semantic frames. They decide whether
    # to check another take, never where to cut the original.
    minimum = 4 * characters + 3
    maximum = 10 * characters + 35
    return _check_take(
        infer, args, options, silence, minimum=minimum, maximum=maximum, limit=maximum, temperature=0.99
    )
