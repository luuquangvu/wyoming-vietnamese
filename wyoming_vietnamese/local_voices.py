"""Resolve local ZeroTTS voices and prepare missing embeddings before model startup."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from .download import _file_sha256, _model_structure_lock
from .tts_model import (
    CODEC_ENCODER,
    VOICE_ENCODER,
    LocalZeroTtsVoice,
    NghiTtsVoiceSpec,
    ZeroTtsArtifact,
    ZeroTtsVoiceSpec,
    normalize_voice_id,
)

_PIPELINE = f"v1:{VOICE_ENCODER.revision}:{CODEC_ENCODER.revision}:"
_FORMATS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".npz")
_LOGGER = logging.getLogger(__name__)
type Voice = NghiTtsVoiceSpec | ZeroTtsVoiceSpec


def _selected_source(entry: Path, requested: set[str], *, saved: bool) -> tuple[str, Path] | None:
    """Resolve a selected recording, flat pack or imported pack directory."""
    suffix = entry.suffix.lower()
    if entry.name.startswith(".") or (saved and suffix != ".npz"):
        return None
    is_file = suffix in _FORMATS
    voice_id = normalize_voice_id(entry.stem if is_file else entry.name)
    if voice_id not in requested:
        return None
    source = entry if is_file else entry / "voice.npz"
    if entry.is_symlink() or source.is_symlink():
        raise ValueError(f"Symlinks are not supported for voice {voice_id!r}")
    return (voice_id, source) if source.is_file() else None


def _index_sources(directory: Path, requested: set[str], *, saved: bool) -> dict[str, Path]:
    """Scan once, preserving actual paths and rejecting ambiguous selected IDs."""
    found: dict[str, Path] = {}
    if not directory.is_dir():
        return found
    for entry in directory.iterdir():
        selected = _selected_source(entry, requested, saved=saved)
        if selected is None:
            continue
        voice_id, source = selected
        if voice_id in found:
            raise ValueError(
                f"Multiple sources for voice {voice_id!r}: {found[voice_id]}, {source}"
            )
        found[voice_id] = source
    return found


def find_local_voices(
    requested: set[str], directory: Path, models: Path
) -> dict[str, LocalZeroTtsVoice]:
    """Resolve requested IDs, including saved packs created before ID normalization."""
    sources = _index_sources(directory, requested, saved=False)
    storage = models / "zerotts-voices"
    saved = _index_sources(storage, requested, saved=True)
    return {
        voice_id: find_local_voice(
            voice_id,
            directory,
            sources.get(voice_id),
            saved.get(voice_id, storage / f"{voice_id}.npz"),
        )
        for voice_id in sorted(requested)
    }


def find_local_voice(
    voice_id: str, directory: Path, source: Path | None, pack: Path
) -> LocalZeroTtsVoice:
    """Resolve one selected source and its persistent pack."""
    recording = None
    if source is not None:
        if source.suffix.lower() == ".npz":
            if pack.exists():
                raise ValueError(f"Imported voice {voice_id!r} conflicts with saved pack {pack}")
            pack = source
        else:
            recording = source
    elif not pack.is_file():
        raise ValueError(
            f"Unknown TTS_VOICE {voice_id!r}: add {directory / voice_id}.wav "
            f"or {directory / voice_id / 'voice.npz'}"
        )
    return LocalZeroTtsVoice(
        voice_id,
        voice_id,
        "",
        "Local ZeroTTS voice",
        ZeroTtsArtifact("", pack.name, ""),
        pack,
        recording,
    )


def validate_embedding(embedding: np.ndarray) -> None:
    """Require the pinned encoder's exact layout before handing data to GGML."""
    if (
        embedding.shape != (1, 10, 768)
        or embedding.dtype != np.float32
        or not np.isfinite(embedding).all()
        or not embedding.any()
    ):
        raise ValueError("Expected finite, nonzero float32 voice_emb of shape (1, 10, 768)")


def _read_array(data: bytes, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Check NPY headers against fixed limits before interpreting the payload."""
    stream = io.BytesIO(data)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("Expected NPY version 1.0")
    actual, fortran, kind = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
    if (
        actual != shape
        or kind != dtype
        or len(data) - stream.tell() != math.prod(shape) * dtype.itemsize
    ):
        raise ValueError("Unexpected NPY layout")
    return np.frombuffer(data, dtype=dtype, offset=stream.tell()).reshape(
        shape, order="F" if fortran else "C"
    )


def _read_pack(pack: Path) -> tuple[bytes, str]:
    """Bound archive expansion and read the exact embedding used for cache identity."""
    try:
        with pack.open("rb") as stream:
            data = stream.read(131073)
        if len(data) > 131072:
            raise ValueError("Voice pack exceeds 128 KiB")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > 131072:
                raise ValueError("Voice pack expands beyond 128 KiB")
            if len(set(archive.namelist())) != len(archive.namelist()):
                raise ValueError("Duplicate voice pack entries")
            if any(
                i.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                for i in archive.infolist()
            ):
                raise ValueError("Unsupported archive compression")
            embedding = _read_array(
                archive.read("voice_emb.npy"), (1, 10, 768), np.dtype("float32")
            )
            validate_embedding(embedding)
            key = ""
            if "source_key.npy" in archive.namelist():
                key = str(
                    _read_array(
                        archive.read("source_key.npy"), (), np.dtype(f"U{len(_PIPELINE) + 64}")
                    )
                )
        return embedding.tobytes(), key
    except (
        OSError,
        KeyError,
        ValueError,
        EOFError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
    ) as err:
        raise ValueError(f"Invalid ZeroTTS pack {pack}: {err}") from err


def recording_key(path: Path) -> str:
    """Identify a bounded recording and the encoder pipeline that processed it."""
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError(f"{path.name} exceeds 32 MiB")
    return _PIPELINE + _file_sha256(path)


def _run_worker(
    models: Path, offline: bool, threads: int, jobs: list[tuple[str, str, str]]
) -> None:
    """Release all encoder memory by exiting the worker before STT and GGML load."""
    _LOGGER.info("Preparing %d local ZeroTTS voice(s) in a temporary process", len(jobs))
    subprocess.run(
        [sys.executable, "-m", "wyoming_vietnamese.clone_worker"],
        input=json.dumps([str(models), offline, min(4, max(1, threads)), jobs]),
        text=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        timeout=600 + 120 * len(jobs),
        check=True,
    )


def _cached_embedding(voice: LocalZeroTtsVoice, key: str) -> bytes | None:
    """Reuse a valid pack only when it matches the current recording and encoders."""
    if not voice.pack.is_file():
        return None
    try:
        embedding, stored = _read_pack(voice.pack)
    except ValueError:
        _LOGGER.warning("Rebuilding damaged pack for %s", voice.id)
        return None
    return embedding if stored == key else None


def _bind_embedding(voice: Voice, embeddings: dict[str, bytes]) -> Voice:
    """Bind the verified local embedding and its cache identity together."""
    if not isinstance(voice, LocalZeroTtsVoice):
        return voice
    embedding = embeddings[voice.id]
    artifact = replace(voice.artifact, sha256=hashlib.sha256(embedding).hexdigest())
    return replace(voice, artifact=artifact, embedding=embedding)


def prepare_local_voices(
    voices: tuple[Voice, ...], models: Path, offline: bool, threads: int
) -> tuple[Voice, ...]:
    """Serialize pack refreshes, preserving configured order and default voice."""
    jobs: list[tuple[str, str, str]] = []
    embeddings: dict[str, bytes] = {}
    lock_dir = models / "zerotts-voices"
    lock_dir.mkdir(exist_ok=True, mode=0o700)
    with _model_structure_lock(lock_dir):
        for voice in voices:
            if not isinstance(voice, LocalZeroTtsVoice):
                continue
            if voice.recording is None:
                embeddings[voice.id], _ = _read_pack(voice.pack)
                continue
            key = recording_key(voice.recording)
            cached = _cached_embedding(voice, key)
            if cached is None:
                jobs.append((str(voice.recording), str(voice.pack), key))
            else:
                embeddings[voice.id] = cached
        if jobs:
            _run_worker(models, offline, threads, jobs)
            for _, path, key in jobs:
                embedding, stored = _read_pack(Path(path))
                if key != stored:
                    raise ValueError(f"Unexpected recording fingerprint in {path}")
                embeddings[normalize_voice_id(Path(path).stem)] = embedding

    return tuple(_bind_embedding(v, embeddings) for v in voices)
