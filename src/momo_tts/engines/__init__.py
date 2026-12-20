"""Lightweight adapters. Importing this registry must never load ML libraries."""

from .gpt_sovits import profile as gpt
from .index_tts import profile as index

PROFILES = {"gpt": gpt, "index": index}
