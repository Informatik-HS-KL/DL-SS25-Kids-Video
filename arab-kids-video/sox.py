"""
Minimal local SoX shim for qwen_tts.

This provides the subset of python-sox API used by qwen_tts:
- Transformer.norm(db_level=...)
- Transformer.build_array(input_array=..., sample_rate_in=...)
"""

from __future__ import annotations

import math

import numpy as np


class Transformer:
    def __init__(self):
        self._db_level = -6.0

    def norm(self, db_level: float = -6.0):
        self._db_level = float(db_level)
        return self

    def build_array(self, input_array, sample_rate_in=16000):
        del sample_rate_in
        audio = np.asarray(input_array, dtype=np.float32)
        if audio.size == 0:
            return audio

        peak = float(np.max(np.abs(audio)))
        if peak <= 0.0:
            return audio

        target_peak = float(10.0 ** (self._db_level / 20.0))
        scale = target_peak / peak
        normalized = audio * scale
        return np.clip(normalized, -1.0, 1.0)
