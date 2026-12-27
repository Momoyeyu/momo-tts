"""Adapt the pinned GPT-SoVITS v2 pause detector to its acoustic decoder."""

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


def bind_chunks(pipeline):
    if pipeline.configs.version != "v2":
        return
    model = pipeline.t2s_model.model
    infer = model.infer_panel_naive

    @wraps(infer)
    def decode(*args, **kwargs):
        stream = infer(*args, **kwargs)
        if kwargs.get("streaming_mode") and kwargs.get("mute_emb_sim_matrix") is not None:
            return _new_tokens(stream)
        return stream

    model.infer_panel_naive = decode
