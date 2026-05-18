"""Deterministic or random seeds for diffusion calls (shared by image + video)."""

from __future__ import annotations

import os
import secrets
import zlib


def stream_inference_seed(*, subject: str, theme: str) -> int:
    mode = (os.environ.get("GENERATION_SEED_MODE") or "deterministic").strip().lower()
    if mode == "random":
        return secrets.randbelow(2**31)
    base = int(os.environ.get("GENERATION_BASE_SEED", "0") or 0)
    h = zlib.adler32(f"{theme}\0{subject}".encode("utf-8", errors="replace")) & 0x7FFFFFFF
    return (base + h) % (2**31)
