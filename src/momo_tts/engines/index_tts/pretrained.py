"""Load the packaged IndexTTS voice once, directly from the checkpoint.

IndexTTS 2.5 constructs a random 3 GiB network before reading the same-shaped
weights into it. Its constructor does not take a model factory. Keep the two
construction callbacks private to this worker's copy of the pinned entry
module, leaving the upstream files and normal imports untouched.
"""

import logging
from importlib.util import find_spec, module_from_spec
from pathlib import Path

from .checkpoints import FILES, sha256

LOG = logging.getLogger(__name__)
# Only this entry point loads the complete GPT state before its first use.
ENTRY_SHA256 = "b69330053ed603530458bb181029b3abb4c83dc57c811e70837c04141293b56a"
CONFIG_SHA256 = next(digest for name, _, _, digest in FILES if name == "config.yaml")


def _restore(model, path):
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError):
        # Network filesystems and some older checkpoint containers cannot map.
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    target = model.state_dict()
    # assign=True adopts storage and dtype. Reject a partial, differently
    # shaped or differently typed checkpoint before exposing any empty weights.
    if target.keys() != state.keys() or any(
        value.shape != state[key].shape
        or value.dtype != state[key].dtype
        or value.stride() != state[key].stride()
        for key, value in target.items()
    ):
        raise RuntimeError("IndexTTS voice checkpoint does not match the installed model")
    model.load_state_dict(state, strict=True, assign=True)


def constructor(config: Path):
    spec = find_spec("indextts.infer_v2_5")
    if (
        not spec
        or not spec.origin
        or not spec.loader
        or sha256(Path(spec.origin)) != ENTRY_SHA256
        or sha256(config) != CONFIG_SHA256
    ):
        # Custom installations keep their own initialization and load hooks.
        from indextts.infer_v2_5 import IndexTTS2

        LOG.info("Using the installed IndexTTS loader for a different revision")
        return IndexTTS2

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    from transformers.modeling_utils import no_init_weights

    voice = module.UnifiedVoice

    def uninitialized(*args, **kwargs):
        # This runs during single-model startup, before the worker can accept
        # requests. Leave all other networks' initialization alone.
        with no_init_weights():
            return voice(*args, **kwargs)

    module.UnifiedVoice = uninitialized
    module.load_checkpoint = _restore
    return module.IndexTTS2
