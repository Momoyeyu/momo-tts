"""Preparation runs before the GPU worker and must leave prior installations alone."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from momo_tts.engines.index_tts import text_cache


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    data = tmp_path / "my data"
    cache = data / "cache/tagger"
    cache.mkdir(parents=True)
    upstream = tmp_path / "checkout"
    link = upstream / "indextts/utils/tagger_cache"
    link.parent.mkdir(parents=True)
    link.symlink_to(cache, target_is_directory=True)
    return data, upstream, cache, link


def test_compile_once_with_the_same_options_as_the_pinned_frontend(install, monkeypatch):
    data, upstream, cache, _ = install

    def construct(*, cache_dir, remove_interjections, remove_erhua, overwrite_cache):
        assert not remove_interjections and not remove_erhua and not overwrite_cache
        assert Path(cache_dir).parent == cache
        assert not list(cache.glob("*.fst"))
        for name in ("zh_tn_tagger.fst", "zh_tn_verbalizer.fst"):
            (Path(cache_dir) / name).write_bytes(b"ready")

    monkeypatch.setitem(sys.modules, "tn.chinese.normalizer", SimpleNamespace(Normalizer=construct))
    text_cache.prepare(data, upstream)
    original = {p.name: p.stat().st_ino for p in cache.iterdir()}
    assert len(original) == 2
    monkeypatch.setattr(text_cache, "_compile", lambda _: pytest.fail("rebuild"))
    text_cache.prepare(data, upstream)
    assert {p.name: p.stat().st_ino for p in cache.iterdir()} == original


@pytest.mark.parametrize("case", ["failed", "missing", "empty", "symlink"])
def test_interrupted_compilation_leaves_no_visible_partial_files(install, monkeypatch, case):
    data, upstream, cache, _ = install

    def broken(stage):
        tagger = stage / "zh_tn_tagger.fst"
        tagger.write_bytes(b"tagger")
        other = stage / "zh_tn_verbalizer.fst"
        if case == "failed":
            raise RuntimeError("short write")
        if case == "empty":
            other.touch()
        if case == "symlink":
            other.symlink_to(tagger)

    monkeypatch.setattr(text_cache, "_compile", broken)
    with pytest.raises(RuntimeError):
        text_cache.prepare(data, upstream)
    assert not list(cache.iterdir())


@pytest.mark.parametrize("case", ["win32", "darwin", "partial", "custom", "stale", "old", "linked-rule"])
def test_skip_unmanaged_and_existing_resources(install, monkeypatch, case):
    data, upstream, cache, link = install
    old = cache / "zh_tn_verbalizer.fst"
    if case in ("win32", "darwin"):
        monkeypatch.setattr(sys, "platform", case)
    elif case == "partial":
        old.write_bytes(b"existing rule")
    elif case == "linked-rule":
        old.symlink_to(data / "external-rule")
    else:
        link.unlink()
        if case == "old":
            link.mkdir()
        elif case == "custom":
            link.symlink_to(data)
    before = list(cache.iterdir())
    monkeypatch.setattr(text_cache, "_compile", lambda _: pytest.fail("unexpected compile"))
    text_cache.prepare(data, upstream)
    assert list(cache.iterdir()) == before
    if case == "partial":
        assert old.read_bytes() == b"existing rule"
