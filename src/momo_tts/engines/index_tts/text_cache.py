"""Prepare the pinned IndexTTS Chinese text rules before loading any model."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

_RULES = ("zh_tn_tagger.fst", "zh_tn_verbalizer.fst")


def _compile(directory: Path):
    from tn.chinese.normalizer import Normalizer

    # Must match indextts/utils/front.py. The wheel's default FST removes
    # expressive interjections and erhua, so it cannot be used in its place.
    Normalizer(
        cache_dir=str(directory), remove_interjections=False, remove_erhua=False, overwrite_cache=False
    )


def prepare(data: Path, upstream: Path):
    """Build only for a new, managed Linux cache. Respect older layouts."""
    cache = data / "cache" / "tagger"
    link = upstream / "indextts" / "utils" / "tagger_cache"
    if (
        sys.platform != "linux"
        or cache.is_symlink()
        or not link.is_symlink()
        or link.resolve() != cache.resolve()
    ):
        return
    if any((cache / name).is_symlink() or (cache / name).exists() for name in _RULES):
        # A pre-existing pair belongs to upstream. It also handles partial
        # caches on load, without this installer replacing a user's files.
        return

    # One installation at a time under the engine maintenance lock. Keep a
    # failed/interrupted compiler from leaving a truncated file in service.
    with TemporaryDirectory(dir=cache) as tmp:
        staging = Path(tmp)
        _compile(staging)
        for name in _RULES:
            rule = staging / name
            if rule.is_symlink() or not rule.is_file() or not rule.stat().st_size:
                raise RuntimeError("IndexTTS did not finish compiling its text rules")
        for name in _RULES:
            os.link(staging / name, cache / name)


if __name__ == "__main__":
    prepare(Path(os.environ["MOMO_TTS_DATA"]), Path(sys.argv[1]))
