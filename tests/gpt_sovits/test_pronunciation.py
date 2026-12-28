"""Worker startup should leave third-party and already-imported modules alone."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from momo_tts.engines.gpt_sovits import runtime


@pytest.mark.parametrize("failure", [None, "enter", "import"])
def test_inflection_preparation_is_scoped_to_the_word_library(monkeypatch, failure):
    events = []

    @contextmanager
    def instrument(name):
        events.append(("enter", name))
        if failure == "enter":
            raise ImportError("unsupported loader")
        try:
            yield
        finally:
            events.append(("leave", name))

    def load(name):
        events.append(("import", name))
        if failure == "import":
            raise RuntimeError("load failed")
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())

    monkeypatch.delitem(sys.modules, "inflect", raising=False)
    monkeypatch.setitem(sys.modules, "typeguard", SimpleNamespace(install_import_hook=instrument))
    monkeypatch.setattr(runtime.importlib, "import_module", load)
    runtime._prepare_inflection()
    if not failure:
        runtime._prepare_inflection()
    assert events == [
        (step, "inflect") for step in (["enter"] if failure == "enter" else ["enter", "import", "leave"])
    ]


def test_already_loaded_word_library_is_not_replaced(monkeypatch):
    def unexpected(*args):
        pytest.fail("A worker should not instrument an existing import")

    monkeypatch.setitem(sys.modules, "inflect", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "typeguard", SimpleNamespace(install_import_hook=unexpected))
    runtime._prepare_inflection()
