"""Lightweight adapters. Importing this registry must never load ML libraries."""

from .gpt_sovits import delivery as gpt
from .index_tts import delivery as index

PROFILES = {"gpt": gpt, "index": index}
