"""Load only a verified upstream v2 inference pipeline, never its HTTP APP."""

import gc
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
from pathlib import Path

from .chunks import bind_chunks, dialogue_line

UPSTREAM_REVISION = "1d9fe63d2875238bc240bd5e7b8dacaee73f8396"
UPSTREAM_API_SHA256 = "7c1300f5cba7173f59825045c80bb8fb3d22b7cde94b26529128a03241bf7339"

# The stream cursor and short-utterance layout depend on these unmodified files.
_STREAM_SOURCES = {
    "TTS_infer_pack/TextPreprocessor.py": "3628df1ea494ad8d78fe5d4c1266175cb6bb1650c971dbd953fcd3ba87d80548",
    "AR/models/t2s_model.py": "e0f0e9fb97e2c0d8f4f80ec4d4c5427607242923770bfa81e776e18121f7b7a9",
    "TTS_infer_pack/TTS.py": "9566a09517b1ad0858b0cd008013380e770cfd779a035e52c3dcf6cdd8c26bb0",
}


def verify_source(root: Path):
    path = root / "api_v2.py"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != UPSTREAM_API_SHA256:
        raise ValueError("upstream api_v2.py differs from the pinned, unpatched revision")
    for name, expected in _STREAM_SOURCES.items():
        source = root / "GPT_SoVITS" / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"upstream {name} differs from the pinned, unpatched revision")
    revision = root / ".momo-upstream-revision"
    if not revision.is_file() or revision.read_text().strip() != UPSTREAM_REVISION:
        raise ValueError("upstream source revision marker is missing or mismatched")


def prepare_config(models: Path, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    pretrained = models / "pretrained_models"
    value = {
        "custom": {
            "device": "cuda",
            "is_half": True,
            "version": "v2",
            "bert_base_path": str(pretrained / "chinese-roberta-wwm-ext-large"),
            "cnhuhbert_base_path": str(pretrained / "chinese-hubert-base"),
            "t2s_weights_path": str(
                pretrained / "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
            ),
            "vits_weights_path": str(pretrained / "gsv-v2final-pretrained/s2G2333k.pth"),
        }
    }
    # JSON is a YAML subset. Upstream may rewrite this private writable copy.
    path = cache / "tts_infer.yaml"
    path.write_text(json.dumps(value, indent=2))
    return path


def configure_dialogue(pipeline, release_cuda, accelerate):
    """Keep v2 speaker features across successful requests under the upstream lock."""
    if pipeline.configs.version != "v2":
        return
    full_cleanup = pipeline.empty_cache
    original = pipeline.run
    count = 0
    current_line = None
    checked_english = False

    def prepare_decoder():
        bind_chunks(pipeline, lambda: current_line)
        accelerate(pipeline)

    prepare_decoder()

    def cleanup():
        nonlocal count
        count += 1
        # Always return unused GPU blocks. Scanning the entire Python model graph
        # at every phrase stalls the next one. Keep automatic GC enabled.
        if count < 32 and sys.exception() is None:
            try:
                gc.collect(0)
                release_cuda()
                return
            except RuntimeError:
                pass
        count = 0
        full_cleanup()

    def run(inputs):
        nonlocal current_line, checked_english
        cache = pipeline.prompt_cache
        decoder_id = id(pipeline.t2s_model)
        # The pinned non-semantic streaming path checks only the text. Identical
        # kanji can have different readings when the prompt language changes.
        if cache.get("prompt_lang") != inputs.get("prompt_lang"):
            cache["prompt_text"] = None
        completed = False
        try:
            if not checked_english and _needs_inflection(inputs):
                _prepare_inflection()
                checked_english = True
            current_line = dialogue_line(inputs)
            if current_line and current_line.mixed:
                # v2 can drop the full-width comma at the English/Chinese
                # boundary. Change only the worker's private spoken copy.
                inputs = dict(inputs, text=inputs["text"].replace("，", ", ", 1))
            yield from original(inputs)
            completed = True
        finally:
            current_line = None
            # v2 does not need the original waveform after feature extraction.
            cache.pop("raw_audio", None)
            cache.pop("raw_sr", None)
            if not completed:
                # A failed upload can replace the semantic prompt before its
                # matching spectrum or path. Force a full re-encode on retry.
                cache["ref_audio_path"] = None
                cache["prompt_text"] = None
                # Upstream can rebuild both models while handling a failed
                # utterance. The replacement needs its own stream adapter.
                if pipeline.t2s_model is not None and id(pipeline.t2s_model) != decoder_id:
                    prepare_decoder()

    pipeline.run = run
    pipeline.empty_cache = cleanup


def _needs_inflection(inputs):
    # A Latin word can occur in either half of a code-switched request.
    return any(
        inputs.get(language) == "en" or re.search(r"[A-Za-z]", inputs.get(text) or "")
        for text, language in (("text", "text_lang"), ("prompt_text", "prompt_lang"))
    )


def _prepare_inflection():
    # English and code-switched inputs import inflect through g2p-en. Ordinarily
    # each @typechecked method recompiles the same source separately. Typeguard
    # can instrument it once, with a distinct bytecode cache. Limit this hook
    # to the English library under the upstream per-pipeline request lock.
    if "inflect" in sys.modules or not __debug__:
        return
    try:
        from typeguard import install_import_hook

        with install_import_hook("inflect"):
            importlib.import_module("inflect")
    except Exception as exc:
        # A different Python loader may not support source instrumentation.
        # Keep Japanese/Chinese usable and let upstream import on demand.
        logging.getLogger(__name__).debug("Deferred English inflection (%s)", type(exc).__name__)


def load_upstream():
    from .resources import verify_resources

    root = Path(os.environ.get("MOMO_TTS_UPSTREAM", "/opt/GPT-SoVITS"))
    data = os.environ.get("MOMO_TTS_DATA")
    models = Path(data) / "models" if data else Path("/models")
    cache = Path(data) / "cache" if data else Path("/cache")
    verify_source(root)
    verify_resources(models, digest_cache=cache / "verified-resources.json")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; check NVIDIA driver, container toolkit and Compose GPU reservation"
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NLTK_DATA"] = str(models / "nltk_data")
    os.environ["OPEN_JTALK_DICT_DIR"] = str(models / "openjtalk/open_jtalk_dic_utf_8-1.11")
    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ["bert_path"] = str(models / "pretrained_models/chinese-roberta-wwm-ext-large")
    import nltk

    nltk.data.path.insert(0, str(models / "nltk_data"))
    worker_port = os.environ.get("MOMO_TTS_WORKER_PORT")
    config = prepare_config(models, cache / "workers" / worker_port if worker_port else cache)
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "GPT_SoVITS")]
    previous = sys.argv
    try:
        sys.argv = ["api_v2.py", "-c", str(config)]
        specification = importlib.util.spec_from_file_location("momo_pinned_sovits", root / "api_v2.py")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
    finally:
        sys.argv = previous
    from .stream_decode import accelerate

    configure_dialogue(module.tts_pipeline, torch.cuda.empty_cache, accelerate)
    # APP contains upstream administrative routes but is never mounted or served.
    # Its handler owns the inference lock, dispatched threads and stream generator.
    return module.tts_handle
