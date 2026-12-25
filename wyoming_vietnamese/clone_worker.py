"""One-shot ZeroTTS encoder worker. Never imported by the serving process."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from zerotts.cloning import VoiceCloner

from .download import _copy_or_link, _is_verified_file, _sync_repo
from .local_voices import recording_key, validate_embedding
from .tts_model import CODEC_ENCODER, VOICE_ENCODER, EncoderSpec

_LOGGER = logging.getLogger(__name__)
_SAMPLE_RATE = 48000
_MIN_SAMPLES = 3 * _SAMPLE_RATE
_MAX_SAMPLES = 30 * _SAMPLE_RATE
# AAC/M4A decoding adds priming/padding samples; probe slightly beyond the cap
# so overlong inputs still hit the limit, then trim accepted padding to 30 s.
_PADDING_TOLERANCE_SAMPLES = _SAMPLE_RATE // 10
_DECODE_LIMIT_SECONDS = 31


@dataclass(frozen=True)
class _EncoderConfig:
    """Minimal ZeroTTS 0.2 encoder context; synthesis quality never reduces input codes."""

    model_dir: Path
    num_codebooks: int = 16
    n_voice_queries: int = 10
    hub_repo_id: None = None
    hub_revision: None = None
    hub_cache_dir: None = None
    hub_local_files_only: bool = True


def _ensure_files(root: Path, spec: EncoderSpec, offline: bool) -> None:
    """Download only missing pinned encoder files, reusing verified local assets offline."""
    missing = [a for a in spec.artifacts if not _is_verified_file(root / a.local_name, a.sha256)]
    if not missing:
        return
    snapshot = _sync_repo(
        spec.repo, offline, revision=spec.revision, allow_patterns=[a.remote_name for a in missing]
    )
    for artifact in missing:
        source = snapshot / artifact.remote_name
        target = root / artifact.local_name
        if not _is_verified_file(source, artifact.sha256):
            raise RuntimeError(
                f"Missing or invalid cloning asset {spec.repo}/{artifact.remote_name} "
                f"(offline={offline})"
            )
        _copy_or_link(source, target, replace_existing=True)
        if not _is_verified_file(target, artifact.sha256):
            raise RuntimeError(f"Invalid local cloning asset {target}")


def _load_cloner(models: Path, offline: bool, threads: int) -> VoiceCloner:
    """Create the two CPU encoders without loading an ONNX speech generator or decoder."""
    root = models / "zerotts-cloning"
    codec = root / "codec"
    _ensure_files(root, VOICE_ENCODER, offline)
    _ensure_files(codec, CODEC_ENCODER, offline)
    return VoiceCloner(
        _EncoderConfig(root),
        voice_encoder=root / "onnx/voice_encoder.onnx",
        codec_encoder=codec,
        providers=["CPUExecutionProvider"],
        intra_op_num_threads=threads,
    )


def _decode(path: Path) -> np.ndarray:
    """Bound decoding and preserve upstream's mono 24 kHz analysis stage before 48 kHz."""
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2",
            "-i",
            str(path.resolve()),
            "-map",
            "0:a:0",
            "-vn",
            "-t",
            str(_DECODE_LIMIT_SECONDS),
            "-af",
            "aformat=channel_layouts=mono:sample_rates=24000,aresample=48000",
            "-f",
            "f32le",
            "-",
        ],
        stdout=subprocess.PIPE,
        timeout=60,
        check=True,
    )
    wav = np.frombuffer(result.stdout, dtype="<f4")
    if (
        not _MIN_SAMPLES <= wav.size <= _MAX_SAMPLES + _PADDING_TOLERANCE_SAMPLES
        or not np.isfinite(wav).all()
        or not wav.any()
    ):
        raise ValueError(f"{path.name}: provide 3-30 seconds of clean speech")
    return wav[:_MAX_SAMPLES] if wav.size > _MAX_SAMPLES else wav


def _save_pack(pack: Path, embedding: np.ndarray, key: str) -> None:
    """Publish embedding and source identity as a single atomic, owner-only archive."""
    validate_embedding(embedding)
    pack.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pack.parent) as staging:
        temp = Path(staging) / "voice.npz"
        with temp.open("wb") as stream:
            np.savez(stream, voice_emb=embedding, n_voice_queries=np.int64(10), source_key=key)
        temp.chmod(0o600)
        temp.replace(pack)


def main() -> None:
    """Process the batch sequentially, sharing encoder sessions only within this worker."""
    logging.basicConfig(level=logging.INFO)
    models, offline, threads, jobs = json.load(sys.stdin)
    cloner = None
    for source, destination, key in jobs:
        path = Path(source)
        if path.is_symlink() or recording_key(path) != key:
            raise ValueError(f"Recording changed during startup: {path}")
        wav = _decode(path)
        if recording_key(path) != key:
            raise ValueError(f"Recording changed during decode: {path}")
        if cloner is None:
            cloner = _load_cloner(Path(models), offline, threads)
        embedding, _ = cloner.encode_wav(wav)
        if path.is_symlink() or recording_key(path) != key:
            raise ValueError(f"Recording changed during encoding: {path}")
        _save_pack(Path(destination), embedding, key)
        _LOGGER.info("Prepared ZeroTTS voice: %s", Path(destination).stem)


if __name__ == "__main__":
    main()
