"""Offline Vietnamese recognition through the TinyASR v10 C API."""

from __future__ import annotations

import ctypes as ct
import json
import os
import weakref
from pathlib import Path

import numpy as np

from .stt_model import TinyAsrSpec


def _load_library() -> ct.CDLL:
    """Declare pointer widths explicitly before making any native calls."""
    lib = ct.CDLL("libtinyasr.so")
    lib.tinyasr_version.argtypes = []
    lib.tinyasr_version.restype = ct.c_uint32
    if lib.tinyasr_version() != 10:
        raise RuntimeError("TinyASR C API version 10 required")
    ptr, string, size = ct.c_void_p, ct.c_char_p, ct.c_size_t
    lib.tinyasr_load_file.argtypes = [string, string, string, size]
    lib.tinyasr_load_file.restype = ptr
    lib.tinyasr_set_threads.argtypes = [ptr, ct.c_uint32]
    lib.tinyasr_set_threads.restype = None
    lib.tinyasr_free.argtypes = [ptr]
    lib.tinyasr_free.restype = None
    lib.tinyasr_file_new.argtypes = [ptr, string, ct.c_uint32, string, size]
    lib.tinyasr_file_new.restype = ptr
    lib.tinyasr_file_push.argtypes = [ptr, ptr, size]
    lib.tinyasr_file_push.restype = None
    lib.tinyasr_file_finish.argtypes = [ptr]
    lib.tinyasr_file_finish.restype = None
    lib.tinyasr_file_next.argtypes = [ptr]
    lib.tinyasr_file_next.restype = string
    lib.tinyasr_file_free.argtypes = [ptr]
    lib.tinyasr_file_free.restype = None
    return lib


class TinyAsrRecognizer:
    """Share immutable models across workers, with a private decoder per request."""

    def __init__(self, directory: Path, spec: TinyAsrSpec, threads: int) -> None:
        """Load verified model files directly from disk and configure the native pool."""
        self._lib = lib = _load_library()
        asr, vad = (os.fsencode(directory / item.local_name) for item in spec.artifacts)
        error = ct.create_string_buffer(512)
        self._models = lib.tinyasr_load_file(asr, vad, error, len(error))
        if not self._models:
            raise RuntimeError(f"TinyASR load failed: {error.value.decode(errors='replace')}")
        weakref.finalize(self, lib.tinyasr_free, self._models)
        lib.tinyasr_set_threads(self._models, threads)

    def transcribe(self, samples: np.ndarray) -> str:
        """Decode one normalized mono waveform with full context and the default beam."""
        if samples.ndim != 1:
            raise ValueError("TinyASR requires mono audio")
        pcm = np.require(samples, dtype=np.float32, requirements=["C", "A"])
        lib = self._lib
        error = ct.create_string_buffer(512)
        decoder = lib.tinyasr_file_new(self._models, b"vi", 0, error, len(error))
        if not decoder:
            raise RuntimeError(f"TinyASR decoder failed: {error.value.decode(errors='replace')}")
        try:
            lib.tinyasr_file_push(decoder, pcm.ctypes.data, pcm.size)
            lib.tinyasr_file_finish(decoder)
            parts: list[str] = []
            while piece := lib.tinyasr_file_next(decoder):
                for word in json.loads(piece):
                    if parts and not word.get("join"):
                        parts.append(" ")
                    parts.append(word["text"])
            return "".join(parts)
        finally:
            lib.tinyasr_file_free(decoder)
