"""Hugging Face model synchronization and local asset structuring."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import gzip
import json
import logging
import os
import shutil
from collections.abc import Generator, Sequence
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Final
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from . import tts_model
from .config import get_env_bool
from .const import (
    DEFAULT_STT_ENGINE,
    DEFAULT_TTS_ENGINE,
    NGHITTS_MODEL_BASE_URL,
    STT_DIR,
    TTS_DIR,
    NghiTtsAudio,
    NghiTtsFile,
    TtsEngine,
    ZeroTtsDirectory,
    ZeroTtsEnv,
    ZeroTtsFile,
    ZeroTtsVariant,
)
from .gguf_converter import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q8_0,
    GGUF_MAGIC,
    GGUF_VERSION,
    convert_zerotts_q8_to_q4_hybrid,
    is_attention_tensor,
    is_ffn_tensor,
    is_pinned_q8_tensor,
    quantize_row_q8_0_to_q4_0,
)
from .stt_model import DEFAULT_STT_MODEL, AnySttModel, SttArtifact, TinyAsrSpec, get_stt_model
from .tts import validate_tts_voices_for_engine
from .tts_model import (
    ZEROTTS_BASE_MODEL,
    ZEROTTS_MODEL,
    ZEROTTS_Q4_MODEL,
    ZEROTTS_VOICES,
    LocalZeroTtsVoice,
    NghiTtsVoiceSpec,
    ZeroTtsArtifact,
    ZeroTtsModelResolution,
    ZeroTtsModelSpec,
    ZeroTtsVoiceSpec,
    call_spec_resolver,
    normalize_zerotts_model,
    resolve_zerotts_model,
    resolve_zerotts_model_spec,
)

__all__ = [
    "GGML_TYPE_F16",
    "GGML_TYPE_F32",
    "GGML_TYPE_Q4_0",
    "GGML_TYPE_Q4_1",
    "GGML_TYPE_Q5_0",
    "GGML_TYPE_Q8_0",
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "ModelDownloadResult",
    "convert_zerotts_q8_to_q4_hybrid",
    "download_models",
    "is_attention_tensor",
    "is_ffn_tensor",
    "is_pinned_q8_tensor",
    "quantize_row_q8_0_to_q4_0",
    "setup_hf_environment",
]


class HybridConversionError(RuntimeError):
    """Verified Q8 was available but the local Q4 conversion failed."""


class ModelDownloadResult(dict[str, Path]):
    """Result of model synchronization containing structured paths and ZeroTTS resolution."""

    def __init__(
        self,
        stt_dir: Path,
        tts_dir: Path,
        *,
        zerotts_resolution: ZeroTtsModelResolution | None = None,
    ) -> None:
        """Initialize model download result mapping STT and TTS directory keys.

        Args:
            stt_dir: Destination path for speech-to-text models.
            tts_dir: Destination path for text-to-speech models.
            zerotts_resolution: Optional ZeroTTS model resolution containing spec and GGUF path.
        """
        super().__init__({STT_DIR: stt_dir, TTS_DIR: tts_dir})
        self.zerotts_resolution = zerotts_resolution

    @property
    def stt_dir(self) -> Path:
        """Stable STT model directory."""
        return self[STT_DIR]

    @property
    def tts_dir(self) -> Path:
        """Stable TTS model directory."""
        return self[TTS_DIR]


AnyVoiceSpec = NghiTtsVoiceSpec | ZeroTtsVoiceSpec

_LOGGER = logging.getLogger(__name__)

_DOWNLOAD_TIMEOUT_SECONDS: Final[float] = 60.0

_BUNDLED_ASSETS_DIR: Final[Path] = Path(__file__).resolve().parent / "assets"
_ZEROTTS_VOICE_FILENAME: Final[str] = "voice.npz"
_GGUF_GLOB: Final[str] = "*.gguf"


def setup_hf_environment(cache_dir: Path, offline: bool = False) -> None:
    """Point Hugging Face home and its default Hub cache at persistent storage."""
    cache_str = str(cache_dir.expanduser().resolve())
    os.environ["HF_HOME"] = cache_str
    local_only = offline or get_env_bool("HF_HUB_OFFLINE", False)
    if local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"


def _process_is_alive(pid: int) -> bool:
    """Return whether a process ID still exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cleanup_stale_temporary_files(root: Path) -> None:
    """Remove PID-suffixed temporary files left by interrupted model operations."""
    if not root.is_dir():
        return
    for candidate in root.rglob(".*.tmp"):
        name = candidate.name
        if not name.startswith(".") or not name.endswith(".tmp"):
            continue
        parts = name.rsplit(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        pid = int(parts[1])
        if pid != os.getpid() and _process_is_alive(pid):
            continue
        try:
            candidate.unlink()
        except OSError as err:
            _LOGGER.debug("Could not remove stale temporary model file %s: %s", candidate, err)
            continue
        _LOGGER.debug("Removed stale temporary model file: %s", candidate)


def download_models(
    cache_dir: Path,
    download_dir: Path,
    tts_voices: tuple[AnyVoiceSpec, ...],
    offline: bool = False,
    tts_engine: str = DEFAULT_TTS_ENGINE,
    stt_engine: str = DEFAULT_STT_ENGINE,
    zerotts_quant: str | None = None,
) -> ModelDownloadResult:
    """Synchronize and verify the selected engine's assets under stable local paths.

    Args:
        cache_dir: Persistent storage for downloaded model snapshots.
        download_dir: Destination for the structured STT and TTS model layouts.
        tts_voices: Voices whose assets are required for startup.
        offline: Require every model artifact to be available from local caches.
        tts_engine: Select the NghiTTS or ZeroTTS model source and layout.
        stt_engine: Select the speech-to-text model.
        zerotts_quant: Optional quantization type or GGUF filename override for ZeroTTS.

    Returns:
        Stable ``stt`` and ``tts`` model directory paths.

    Raises:
        ValueError: If no TTS voice is configured, or an engine is unknown.
        TypeError: If configured voices do not match the selected TTS engine.
    """
    tts_engine_name = tts_engine.strip().lower()
    validate_tts_voices_for_engine(tts_voices, tts_engine_name)
    stt_engine_name = stt_engine.strip().lower()
    stt_model = get_stt_model(stt_engine_name)

    cache_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)
    with _model_structure_lock(download_dir):
        _cleanup_stale_temporary_files(download_dir)
    setup_hf_environment(cache_dir, offline)

    _LOGGER.info(
        "Synchronizing model assets: cache_dir=%s, download_dir=%s, stt_engine=%s, tts_engine=%s",
        cache_dir,
        download_dir,
        stt_engine_name,
        tts_engine_name,
    )
    _LOGGER.info(
        "STT model: engine=%s repo=%s revision=%s files=%d",
        stt_engine_name,
        stt_model.repo,
        stt_model.revision,
        len(stt_model.artifacts),
    )
    stt_dest = download_dir / STT_DIR / stt_engine_name
    tts_dest = download_dir / TTS_DIR / tts_engine_name
    zerotts_resolution: ZeroTtsModelResolution | None = None
    stt_layout_ready = _stt_layout_ready(stt_dest, stt_model)
    stt_snapshot: Path | None = None
    if not stt_layout_ready:
        stt_snapshot = _sync_repo(
            stt_model.repo,
            offline,
            revision=stt_model.revision,
            allow_patterns=stt_model.allow_patterns,
        )
        with _model_structure_lock(download_dir):
            stt_dest.mkdir(parents=True, exist_ok=True)
            _structure_stt_files(stt_snapshot, stt_dest, stt_model)

    if tts_engine_name == TtsEngine.ZEROTTS:
        # Local embeddings are verified separately, outside the pinned GGUF snapshot.
        tts_voices = tuple(v for v in tts_voices if not isinstance(v, LocalZeroTtsVoice))
        if zerotts_quant is not None:
            effective_quant = zerotts_quant
        else:
            quality = os.environ.get(ZeroTtsEnv.QUALITY, "").strip().lower()
            model_env = os.environ.get(ZeroTtsEnv.MODEL, "").strip()
            effective_quant = (
                tts_model.resolve_quality_zerotts_model(quality)
                if model_env.lower() in ("", "auto", "default")
                else model_env
            )
        normalized_quant = normalize_zerotts_model(effective_quant)

        def _download_spec_resolver(
            model_name: str | None = None,
            *,
            cpu_variant: str | ZeroTtsVariant | None = None,
        ) -> ZeroTtsModelSpec:
            """Resolve ZeroTTS model spec for download, honoring monkeypatched module constants."""
            is_default_target = (
                model_name is None
                or model_name == ZeroTtsFile.DEFAULT_GGUF_MODEL
                or (
                    ZEROTTS_MODEL.gguf_model is not None
                    and model_name == ZEROTTS_MODEL.gguf_model.remote_name
                )
            )
            if is_default_target and ZEROTTS_MODEL is not tts_model.ZEROTTS_MODEL:
                return ZEROTTS_MODEL
            return call_spec_resolver(
                resolve_zerotts_model_spec, model_name, cpu_variant=cpu_variant
            )

        zerotts_resolution = resolve_zerotts_model(
            tts_dest,
            normalized_quant,
            spec_resolver=_download_spec_resolver,
        )
        zerotts_spec, resolved_gguf_path = zerotts_resolution.spec, zerotts_resolution.gguf_path
        gguf_label = (
            zerotts_spec.gguf_model.local_name
            if zerotts_spec.gguf_model is not None
            else str(resolved_gguf_path)
        )
        _LOGGER.info(
            "ZeroTTS model: repo=%s revision=%s files=%d gguf=%s",
            zerotts_spec.repo,
            zerotts_spec.revision,
            len(zerotts_spec.artifacts),
            gguf_label,
        )

        existing_target = _resolve_existing_zerotts_target(
            tts_dest,
            zerotts_spec,
            resolved_gguf_path,
            tts_voices,
        )
        if existing_target is not None:
            _LOGGER.info(
                "Using verified local ZeroTTS model without a remote check: %s",
                existing_target.gguf_path,
            )
            zerotts_resolution = existing_target
        else:
            try:
                zerotts_snapshot = _sync_repo(
                    zerotts_spec.repo,
                    offline,
                    revision=zerotts_spec.revision,
                    allow_patterns=zerotts_spec.allow_patterns,
                )
                with _model_structure_lock(download_dir):
                    _structure_zerotts_files(zerotts_snapshot, tts_dest, tts_voices, zerotts_spec)
            except Exception as sync_err:
                fallback = _find_existing_zerotts_fallback(
                    tts_dest,
                    zerotts_spec,
                    resolved_gguf_path=resolved_gguf_path,
                    voices=tts_voices,
                )
                if fallback is not None:
                    _LOGGER.warning(
                        "Failed to download or update ZeroTTS model (%s); "
                        "falling back to existing model at %s: %s",
                        gguf_label,
                        fallback.gguf_path,
                        sync_err,
                    )
                    zerotts_resolution = fallback
                else:
                    raise
        _ensure_zerotts_int8_codec(
            download_dir,
            tts_dest,
            zerotts_resolution.spec,
            zerotts_resolution.gguf_path,
        )
    elif tts_engine_name == TtsEngine.NGHITTS:
        nghitts_voices = tuple(voice for voice in tts_voices if isinstance(voice, NghiTtsVoiceSpec))
        tts_snapshots = {
            voice.id: _sync_nghitts_model(cache_dir, offline, voice) for voice in nghitts_voices
        }
        with _model_structure_lock(download_dir):
            for voice in nghitts_voices:
                voice_dest = tts_dest / voice.id
                voice_dest.mkdir(parents=True, exist_ok=True)
                _structure_nghitts_files(tts_snapshots[voice.id], voice_dest)
    else:
        raise ValueError(f"Unknown TTS engine: {tts_engine}")

    _LOGGER.info("Model verification and structure synchronization completed")
    return ModelDownloadResult(
        stt_dest,
        tts_dest,
        zerotts_resolution=zerotts_resolution if tts_engine_name == TtsEngine.ZEROTTS else None,
    )


def _sync_repo(
    repo_id: str,
    offline: bool,
    *,
    revision: str | None = None,
    allow_patterns: Sequence[str] | None = None,
) -> Path:
    """Download a filtered snapshot or load a complete local snapshot."""
    from huggingface_hub import snapshot_download

    pattern_list = list(allow_patterns) if allow_patterns is not None else None
    if _local_only := offline or get_env_bool("HF_HUB_OFFLINE", False):
        _LOGGER.info("Loading %s from the local Hugging Face cache", repo_id)
        try:
            return Path(
                snapshot_download(
                    repo_id,
                    revision=revision,
                    local_files_only=True,
                    allow_patterns=pattern_list,
                )
            )
        except Exception as err:
            raise RuntimeError(
                f"Offline startup failed: repository {repo_id!r} at revision "
                f"{revision or 'main'!r} is not fully cached"
            ) from err

    _LOGGER.info("Downloading or checking repository %s", repo_id)
    try:
        return Path(
            snapshot_download(
                repo_id,
                revision=revision,
                local_files_only=False,
                allow_patterns=pattern_list,
            )
        )
    except Exception as remote_err:
        _LOGGER.warning(
            "Hugging Face check failed for %s; attempting the local cache: %s",
            repo_id,
            remote_err,
        )
        try:
            return Path(
                snapshot_download(
                    repo_id,
                    revision=revision,
                    local_files_only=True,
                    allow_patterns=pattern_list,
                )
            )
        except Exception as local_err:
            raise RuntimeError(
                f"Repository {repo_id!r} could not be downloaded and no complete local "
                "snapshot exists"
            ) from local_err


def _file_sha256(path: Path) -> str:
    """Return a file's lowercase SHA-256 digest."""
    with path.open("rb") as input_file:
        return file_digest(input_file, "sha256").hexdigest()


def _is_verified_file(path: Path, expected_sha256: str) -> bool:
    """Return whether a cached artifact exactly matches its pinned identity."""
    return path.is_file() and _file_sha256(path) == expected_sha256


def _download_verified_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str,
) -> None:
    """Download one artifact and atomically publish it after digest verification."""
    temporary_path = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    digest = sha256()
    try:
        request = Request(url, headers={"User-Agent": "wyoming-vietnamese/0.1"})
        with (
            urlopen(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response,
            temporary_path.open("wb") as output_file,
        ):
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output_file.write(chunk)
            output_file.flush()
            os.fsync(output_file.fileno())

        actual_sha256 = digest.hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Download from {url} has SHA-256 {actual_sha256}; expected {expected_sha256}"
            )
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _sync_nghitts_model(
    cache_dir: Path,
    offline: bool,
    voice: NghiTtsVoiceSpec,
    *,
    base_url: str = NGHITTS_MODEL_BASE_URL,
) -> Path:
    """Synchronize the selected NghiTTS voice from its checksum-pinned API files."""
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme != "https" or not parsed_url.netloc:
        raise ValueError("The NghiTTS model source must be an absolute HTTPS URL")

    snapshot_path = cache_dir / TtsEngine.NGHITTS / voice.id
    snapshot_path.mkdir(parents=True, exist_ok=True)
    lock_path = snapshot_path / ".download.lock"
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            for artifact in voice.artifacts:
                destination = snapshot_path / artifact.local_name
                if _is_verified_file(destination, artifact.sha256):
                    continue
                if offline:
                    raise RuntimeError(
                        "Offline startup failed: checksum-pinned NghiTTS artifact is not "
                        f"cached: {destination!s}"
                    )
                source_url = f"{base_url.rstrip('/')}/{quote(artifact.remote_name, safe='')}"
                _LOGGER.info("Downloading NghiTTS artifact %s", artifact.remote_name)
                try:
                    _download_verified_file(
                        source_url,
                        destination,
                        expected_sha256=artifact.sha256,
                    )
                except Exception as err:
                    raise RuntimeError(
                        f"NghiTTS artifact {artifact.remote_name!r} failed checksum-pinned download"
                    ) from err
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    return snapshot_path


@contextlib.contextmanager
def _model_structure_lock(download_dir: Path) -> Generator[None]:
    """Serialize generated model-directory updates across server processes."""
    lock_path = download_dir / ".structure.lock"
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_varint(data: bytes, offset: int, limit: int) -> tuple[int, int]:
    """Read one bounded protobuf varint."""
    result = 0
    shift = 0
    while offset < limit and shift < 70:
        value = data[offset]
        offset += 1
        result |= (value & 0x7F) << shift
        if not value & 0x80:
            return result, offset
        shift += 7
    raise ValueError("Truncated or oversized protobuf varint")


def _skip_protobuf_field(data: bytes, offset: int, limit: int, wire_type: int) -> int:
    """Skip one bounded protobuf field value."""
    if wire_type == 0:
        _, offset = _read_varint(data, offset, limit)
    elif wire_type == 1:
        offset += 8
    elif wire_type == 2:
        length, offset = _read_varint(data, offset, limit)
        offset += length
    elif wire_type == 5:
        offset += 4
    else:
        raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
    if offset > limit:
        raise ValueError("Protobuf field exceeds its containing message")
    return offset


def _generate_tokens_from_bpe(bpe_model_path: Path, output_tokens_path: Path) -> None:
    """Generate Sherpa tokens by safely parsing SentencePiece protobuf pieces."""
    data = bpe_model_path.read_bytes()
    offset = 0
    size = len(data)
    pieces: list[str] = []

    while offset < size:
        tag, offset = _read_varint(data, offset, size)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number != 1 or wire_type != 2:
            offset = _skip_protobuf_field(data, offset, size, wire_type)
            continue

        message_length, offset = _read_varint(data, offset, size)
        message_end = offset + message_length
        if message_end > size:
            raise ValueError("SentencePiece entry exceeds the model size")

        piece: str | None = None
        while offset < message_end:
            sub_tag, offset = _read_varint(data, offset, message_end)
            sub_field = sub_tag >> 3
            sub_wire = sub_tag & 7
            if sub_field == 1 and sub_wire == 2:
                piece_length, offset = _read_varint(data, offset, message_end)
                piece_end = offset + piece_length
                if piece_end > message_end:
                    raise ValueError("SentencePiece text exceeds its entry")
                piece = data[offset:piece_end].decode("utf-8")
                offset = piece_end
            else:
                offset = _skip_protobuf_field(data, offset, message_end, sub_wire)

        if piece is None:
            raise ValueError("SentencePiece entry has no piece text")
        pieces.append(piece)

    if not pieces:
        raise ValueError("SentencePiece model contains no token pieces")

    output_tokens_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_tokens_path.with_name(f".{output_tokens_path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as tokens_file:
            for index, piece in enumerate(pieces):
                tokens_file.write(f"{piece} {index}\n")
            tokens_file.flush()
            os.fsync(tokens_file.fileno())
        os.replace(temporary_path, output_tokens_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _load_nghitts_configuration(config_path: Path) -> dict[str, object]:
    """Load a NghiTTS JSON object without allowing non-string top-level keys."""
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError("NghiTTS configuration root must be an object")
    config: dict[str, object] = {}
    for key, value in raw_config.items():
        if not isinstance(key, str):
            raise ValueError("NghiTTS configuration keys must be strings")
        config[key] = value
    return config


def _generate_nghitts_tokens(config_path: Path, output_tokens_path: Path) -> None:
    """Generate Sherpa token IDs from a validated NghiTTS configuration."""
    config = _load_nghitts_configuration(config_path)
    phoneme_id_map = config.get("phoneme_id_map")
    if not isinstance(phoneme_id_map, dict) or not phoneme_id_map:
        raise ValueError("NghiTTS configuration has no phoneme_id_map")

    tokens_by_id: dict[int, str] = {}
    for token, raw_ids in phoneme_id_map.items():
        if not isinstance(token, str) or "\n" in token or "\r" in token:
            raise ValueError("NghiTTS phoneme tokens must be single-line strings")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError(f"NghiTTS phoneme {token!r} has no token IDs")
        for token_id in raw_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
                raise ValueError(f"NghiTTS phoneme {token!r} has an invalid token ID")
            if token_id in tokens_by_id:
                raise ValueError(f"NghiTTS token ID {token_id} is duplicated")
            tokens_by_id[token_id] = token

    expected_ids = list(range(len(tokens_by_id)))
    if sorted(tokens_by_id) != expected_ids:
        raise ValueError("NghiTTS token IDs must be contiguous and start at zero")

    output_tokens_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_tokens_path.with_name(f".{output_tokens_path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as tokens_file:
            for token_id in expected_ids:
                tokens_file.write(f"{tokens_by_id[token_id]} {token_id}\n")
            tokens_file.flush()
            os.fsync(tokens_file.fileno())
        os.replace(temporary_path, output_tokens_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _encode_protobuf_varint(value: int) -> bytes:
    """Encode one non-negative protobuf varint."""
    if value < 0:
        raise ValueError("Protobuf varints must not be negative")
    encoded = bytearray()
    while value >= 0x80:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _encode_protobuf_text_field(field_number: int, value: str) -> bytes:
    """Encode one length-delimited UTF-8 protobuf field."""
    encoded_value = value.encode("utf-8")
    return (
        _encode_protobuf_varint((field_number << 3) | 2)
        + _encode_protobuf_varint(len(encoded_value))
        + encoded_value
    )


def _nghitts_sherpa_metadata(config_path: Path) -> tuple[tuple[str, str], ...]:
    """Build the NghiTTS metadata fields required by Sherpa-ONNX."""
    config = _load_nghitts_configuration(config_path)
    audio = config.get("audio")
    if not isinstance(audio, dict) or audio.get("sample_rate") != NghiTtsAudio.SAMPLE_RATE:
        raise ValueError(f"NghiTTS configuration must use {NghiTtsAudio.SAMPLE_RATE} Hz audio")
    if config.get("num_speakers") != 1:
        raise ValueError("NghiTTS configuration must contain exactly one speaker")
    if config.get("phoneme_type") != "espeak":
        raise ValueError("NghiTTS configuration must use eSpeak phonemes")
    espeak = config.get("espeak")
    voice = espeak.get("voice") if isinstance(espeak, dict) else None
    if not isinstance(voice, str) or not voice:
        raise ValueError("NghiTTS configuration has no eSpeak voice")
    return (
        ("sample_rate", str(NghiTtsAudio.SAMPLE_RATE)),
        ("n_speakers", "1"),
        ("model_type", "vits"),
        ("comment", "piper"),
        ("language", "Vietnamese"),
        ("voice", voice),
        ("has_espeak", "1"),
    )


def _encode_onnx_metadata(entries: Sequence[tuple[str, str]]) -> bytes:
    """Encode ONNX ModelProto metadata_props entries without a runtime ONNX dependency."""
    encoded = bytearray()
    metadata_tag = _encode_protobuf_varint((14 << 3) | 2)
    for key, value in entries:
        entry = _encode_protobuf_text_field(1, key) + _encode_protobuf_text_field(2, value)
        encoded.extend(metadata_tag)
        encoded.extend(_encode_protobuf_varint(len(entry)))
        encoded.extend(entry)
    return bytes(encoded)


def _prepared_marker_path(destination_path: Path) -> Path:
    """Return the sidecar that records one completed Sherpa preparation."""
    return destination_path.with_name(f".{destination_path.name}.prepared.json")


def _preparation_identity(
    source_path: Path,
    destination_path: Path,
    metadata: bytes,
) -> dict[str, int | str]:
    """Describe the source, output, and metadata recorded for one preparation."""
    source_stat = source_path.stat()
    destination_stat = destination_path.stat()
    return {
        "metadata_length": len(metadata),
        "metadata_sha256": sha256(metadata).hexdigest(),
        "output_mtime_ns": destination_stat.st_mtime_ns,
        "output_size": destination_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "source_size": source_stat.st_size,
    }


def _is_prepared_for_sherpa(
    source_path: Path,
    destination_path: Path,
    metadata: bytes,
) -> bool:
    """Return whether a recorded preparation still matches its file metadata."""
    marker_path = _prepared_marker_path(destination_path)
    if not destination_path.is_file() or not marker_path.is_file():
        return False
    try:
        recorded = json.loads(marker_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    return recorded == _preparation_identity(source_path, destination_path, metadata)


def _record_sherpa_preparation(
    source_path: Path,
    destination_path: Path,
    metadata: bytes,
) -> None:
    """Publish the preparation marker atomically once the output is in place."""
    marker_path = _prepared_marker_path(destination_path)
    payload = json.dumps(
        _preparation_identity(source_path, destination_path, metadata),
        sort_keys=True,
    )
    temporary_path = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as marker_file:
            marker_file.write(payload)
            marker_file.flush()
            os.fsync(marker_file.fileno())
        os.replace(temporary_path, marker_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _convert_nghitts_model_for_sherpa(
    source_path: Path,
    config_path: Path,
    destination_path: Path,
) -> None:
    """Atomically append metadata missing from raw NghiTTS ONNX exports.

    The pinned source digest is already verified during synchronization, so a matching
    marker skips two further full-file hashes of a 60 MB graph on every start. A missing
    or stale marker falls back to complete digest verification.
    """
    metadata = _encode_onnx_metadata(_nghitts_sherpa_metadata(config_path))
    if _is_prepared_for_sherpa(source_path, destination_path, metadata):
        return

    expected_digest = sha256()
    with source_path.open("rb") as source_file:
        while chunk := source_file.read(1024 * 1024):
            expected_digest.update(chunk)
    expected_digest.update(metadata)
    if not (
        destination_path.is_file()
        and destination_path.stat().st_size == source_path.stat().st_size + len(metadata)
        and _file_sha256(destination_path) == expected_digest.hexdigest()
    ):
        temporary_path = destination_path.with_name(f".{destination_path.name}.{os.getpid()}.tmp")
        try:
            with source_path.open("rb") as source_file, temporary_path.open("wb") as output_file:
                shutil.copyfileobj(source_file, output_file, length=1024 * 1024)
                output_file.write(metadata)
                output_file.flush()
                os.fsync(output_file.fileno())
            os.replace(temporary_path, destination_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    _record_sherpa_preparation(source_path, destination_path, metadata)


def _verified_stt_source(snapshot_path: Path, artifact: SttArtifact) -> Path:
    """Return one pinned snapshot file, rejecting any content that is not identical."""
    source = snapshot_path / artifact.remote_name
    if not source.is_file():
        raise FileNotFoundError(
            f"Pinned STT artifact is missing from {snapshot_path!s}: {artifact.remote_name}"
        )
    if not _is_verified_file(source, artifact.sha256):
        raise RuntimeError(
            f"Pinned STT artifact {artifact.remote_name!r} does not match its recorded "
            f"SHA-256 digest"
        )
    return source


def _stt_tokens_marker_path(dest_dir: Path) -> Path:
    """Return the sidecar recording the generated STT token table identity."""
    return dest_dir / ".tokens.prepared.json"


def _record_stt_tokens(dest_dir: Path, tokenizer_sha256: str, tokens_path: Path) -> None:
    """Atomically record the pinned tokenizer and generated token table digests."""
    marker_path = _stt_tokens_marker_path(dest_dir)
    payload = json.dumps(
        {
            "tokenizer_sha256": tokenizer_sha256,
            "tokens_sha256": _file_sha256(tokens_path),
        },
        sort_keys=True,
    )
    temporary_path = marker_path.with_name(f".{marker_path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as marker_file:
            marker_file.write(payload)
            marker_file.flush()
            os.fsync(marker_file.fileno())
        os.replace(temporary_path, marker_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _stt_layout_ready(dest_dir: Path, stt_model: AnySttModel) -> bool:
    """Return whether the structured STT destination already holds verified files."""
    if isinstance(stt_model, TinyAsrSpec):
        return all(
            _is_verified_file(dest_dir / item.local_name, item.unpacked_sha256)
            for item in stt_model.artifacts
        )
    tokens_path = dest_dir / "tokens.txt"
    marker_path = _stt_tokens_marker_path(dest_dir)
    if not tokens_path.is_file() or not marker_path.is_file():
        return False
    try:
        recorded = json.loads(marker_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    if not isinstance(recorded, dict):
        return False
    if recorded.get("tokenizer_sha256") != stt_model.tokenizer.sha256:
        return False
    if recorded.get("tokens_sha256") != _file_sha256(tokens_path):
        return False
    return all(
        _is_verified_file(dest_dir / artifact.local_name, artifact.sha256)
        for artifact in stt_model.graphs
    )


def _structure_stt_files(
    snapshot_path: Path,
    dest_dir: Path,
    stt_model: AnySttModel | None = None,
) -> list[Path]:
    """Verify every pinned STT artifact and expose stable local filenames."""
    model = DEFAULT_STT_MODEL if stt_model is None else stt_model
    sources = {
        artifact.remote_name: _verified_stt_source(snapshot_path, artifact)
        for artifact in model.artifacts
    }

    copied_paths: list[Path] = []
    if isinstance(model, TinyAsrSpec):
        for item in model.artifacts:
            destination = dest_dir / item.local_name
            temporary = dest_dir / f".{item.local_name}.{os.getpid()}.tmp"
            try:
                with gzip.open(sources[item.remote_name], "rb") as src, temporary.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                if not _is_verified_file(temporary, item.unpacked_sha256):
                    raise RuntimeError(f"Invalid unpacked SHA-256 for {item.remote_name}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            copied_paths.append(destination)
        return copied_paths

    for artifact in model.graphs:
        destination = dest_dir / artifact.local_name
        _copy_or_link(sources[artifact.remote_name], destination)
        copied_paths.append(destination)

    generated_tokens = dest_dir / "tokens.txt"
    _generate_tokens_from_bpe(sources[model.tokenizer.remote_name], generated_tokens)
    _record_stt_tokens(dest_dir, model.tokenizer.sha256, generated_tokens)
    copied_paths.append(generated_tokens)
    return copied_paths


def _structure_nghitts_files(snapshot_path: Path, dest_dir: Path) -> list[Path]:
    """Build Sherpa's local layout from a synchronized NghiTTS voice snapshot."""
    model_source = snapshot_path / NghiTtsFile.MODEL
    config_source = snapshot_path / NghiTtsFile.CONFIG
    if missing := [path.name for path in (model_source, config_source) if not path.is_file()]:
        raise FileNotFoundError(
            f"Incomplete NghiTTS snapshot {snapshot_path!s}; missing: {', '.join(missing)}"
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    config_destination = dest_dir / NghiTtsFile.CONFIG
    tokens_destination = dest_dir / NghiTtsFile.TOKENS
    model_destination = dest_dir / NghiTtsFile.MODEL
    _copy_or_link(config_source, config_destination)
    _generate_nghitts_tokens(config_destination, tokens_destination)
    _convert_nghitts_model_for_sherpa(
        model_source,
        config_destination,
        model_destination,
    )
    return [model_destination, config_destination, tokens_destination]


def _verify_candidate_artifacts(dest_dir: Path, spec: ZeroTtsModelSpec) -> bool:
    """Verify that all non-GGUF artifacts for a model spec exist and match checksums."""
    int8_name = f"onnx/codec/{ZeroTtsFile.DECODE_STEP_INT8_ONNX}"
    for artifact in (spec.config, spec.tokenizer, spec.null_voice_emb):
        if not _is_verified_file(dest_dir / artifact.local_name, artifact.sha256):
            return False
    for codec_art in spec.codec_files:
        codec_path = dest_dir / codec_art.local_name
        if codec_art.local_name == int8_name:
            if codec_path.is_file() and not _is_verified_file(codec_path, codec_art.sha256):
                return False
            continue
        if not _is_verified_file(codec_path, codec_art.sha256):
            return False
    return True


def _verify_candidate_voices(dest_dir: Path, voices: Sequence[AnyVoiceSpec] | None) -> bool:
    """Verify that all configured ZeroTTS voices exist and match checksums."""
    if not voices:
        return True
    for v in voices:
        if isinstance(v, ZeroTtsVoiceSpec):
            voice_path = dest_dir / "voices" / v.id / _ZEROTTS_VOICE_FILENAME
            if not _is_verified_file(voice_path, v.artifact.sha256):
                return False
    return True


def _verify_existing_zerotts_candidate(
    dest_dir: Path,
    spec: ZeroTtsModelSpec,
    gguf_path: Path,
    voices: Sequence[AnyVoiceSpec] | None = None,
) -> bool:
    """Verify that an existing model candidate has valid GGUF, artifacts, and voices."""
    if not gguf_path.is_file():
        return False
    if spec.gguf_model is not None and not _is_verified_file(gguf_path, spec.gguf_model.sha256):
        return False
    return _verify_candidate_artifacts(dest_dir, spec) and _verify_candidate_voices(
        dest_dir, voices
    )


def _find_unpinned_zerotts_fallback(
    dest_dir: Path,
    gguf_dir: Path,
    checked_filenames: set[str],
    voices: Sequence[AnyVoiceSpec] | None = None,
) -> ZeroTtsModelResolution | None:
    """Find an unpinned custom GGUF model in gguf_dir passing candidate verification.

    Args:
        dest_dir: Root directory for ZeroTTS assets.
        gguf_dir: Subdirectory containing candidate GGUF files.
        checked_filenames: Set of filenames already checked and rejected.
        voices: Optional configured voices to verify.

    Returns:
        ZeroTtsModelResolution if a valid custom model is found, None otherwise.
    """
    if not gguf_dir.is_dir():
        return None
    for gguf_file in sorted(gguf_dir.glob(_GGUF_GLOB)):
        if gguf_file.name in checked_filenames:
            continue
        if _verify_existing_zerotts_candidate(dest_dir, ZEROTTS_BASE_MODEL, gguf_file, voices):
            return ZeroTtsModelResolution(spec=ZEROTTS_BASE_MODEL, gguf_path=gguf_file)
    return None


def _resolve_existing_zerotts_target(
    dest_dir: Path,
    target_spec: ZeroTtsModelSpec,
    resolved_gguf_path: Path | None = None,
    voices: Sequence[AnyVoiceSpec] | None = None,
) -> ZeroTtsModelResolution | None:
    """Return the exact requested model only when it already verifies locally."""
    target_path = (
        dest_dir / target_spec.gguf_model.local_name
        if target_spec.gguf_model is not None
        else resolved_gguf_path
    )
    if target_path is not None and _verify_existing_zerotts_candidate(
        dest_dir, target_spec, target_path, voices
    ):
        return ZeroTtsModelResolution(spec=target_spec, gguf_path=target_path)
    return None


def _find_existing_zerotts_fallback(
    dest_dir: Path,
    target_spec: ZeroTtsModelSpec,
    resolved_gguf_path: Path | None = None,
    voices: Sequence[AnyVoiceSpec] | None = None,
) -> ZeroTtsModelResolution | None:
    """Find a verified usable existing ZeroTTS model on disk when download or sync fails.

    Args:
        dest_dir: Root directory for ZeroTTS assets.
        target_spec: Target model specification requested.
        resolved_gguf_path: Optional candidate GGUF path to check first for unpinned specs.
        voices: Optional configured voices to verify.

    Returns:
        ZeroTtsModelResolution if a valid fallback model is found, None otherwise.
    """
    gguf_dir = dest_dir / ZeroTtsDirectory.GGUF
    checked_filenames: set[str] = set()

    if target_resolution := _resolve_existing_zerotts_target(
        dest_dir, target_spec, resolved_gguf_path, voices
    ):
        return target_resolution
    target_path = (
        dest_dir / target_spec.gguf_model.local_name
        if target_spec.gguf_model is not None
        else resolved_gguf_path
    )
    if target_path is not None:
        checked_filenames.add(target_path.name)

    candidates = (
        (ZeroTtsFile.Q4_HYBRID_GGUF_MODEL, ZEROTTS_Q4_MODEL),
        (ZeroTtsFile.DEFAULT_GGUF_MODEL, ZEROTTS_MODEL),
    )
    for model_file, spec in candidates:
        if model_file in checked_filenames:
            continue
        checked_filenames.add(model_file)
        candidate_path = gguf_dir / model_file
        if _verify_existing_zerotts_candidate(dest_dir, spec, candidate_path, voices):
            return ZeroTtsModelResolution(spec=spec, gguf_path=candidate_path)

    if target_spec.gguf_model is None or get_env_bool(ZeroTtsEnv.ALLOW_UNPINNED_FALLBACK, False):
        return _find_unpinned_zerotts_fallback(dest_dir, gguf_dir, checked_filenames, voices)
    return None


def _locate_zerotts_gguf(snapshot_path: Path, artifact: ZeroTtsArtifact) -> Path:
    """Locate a ZeroTTS GGUF model file across snapshot directories."""
    expected_name = Path(artifact.remote_name).name
    candidate = snapshot_path / expected_name
    gguf_dir = snapshot_path / ZeroTtsDirectory.GGUF
    if not candidate.is_file() and gguf_dir.is_dir():
        candidate = gguf_dir / expected_name
    if candidate.is_file():
        return candidate

    gguf_candidates = [
        f for f in snapshot_path.glob(_GGUF_GLOB) if _is_verified_file(f, artifact.sha256)
    ]
    if gguf_dir.is_dir():
        gguf_candidates.extend(
            f for f in gguf_dir.glob(_GGUF_GLOB) if _is_verified_file(f, artifact.sha256)
        )
    if gguf_candidates:
        return gguf_candidates[0]
    raise FileNotFoundError(f"Missing ZeroTTS GGUF model weights in snapshot: {snapshot_path}")


def _verified_zerotts_source(snapshot_path: Path, artifact: ZeroTtsArtifact) -> Path:
    """Return one pinned ZeroTTS snapshot file, rejecting any content that is not identical."""
    source = snapshot_path / artifact.remote_name
    if not source.is_file():
        alt_source = snapshot_path / artifact.local_name
        if alt_source.is_file():
            source = alt_source
        elif artifact.remote_name.endswith(".gguf"):
            source = _locate_zerotts_gguf(snapshot_path, artifact)
        else:
            raise FileNotFoundError(
                f"Pinned ZeroTTS artifact is missing from {snapshot_path!s}: {artifact.remote_name}"
            )
    if not _is_verified_file(source, artifact.sha256):
        raise RuntimeError(
            f"Pinned ZeroTTS artifact {artifact.remote_name!r} does not match its recorded "
            f"SHA-256 digest"
        )
    return source


def _structure_zerotts_hybrid_artifact(
    snapshot_path: Path,
    dst: Path,
    artifact: ZeroTtsArtifact,
) -> Path:
    """Ensure ZeroTTS Q4-hybrid GGUF model is structured, generating from Q8 if needed."""
    if not dst.is_symlink() and _is_verified_file(dst, artifact.sha256):
        return dst

    if dst.is_symlink():
        _LOGGER.info("Clearing stale ZeroTTS hybrid model symlink at %s", dst)
        dst.unlink(missing_ok=True)
    elif dst.is_dir():
        _LOGGER.info("Clearing stale ZeroTTS hybrid model directory at %s", dst)
        shutil.rmtree(dst)
    elif dst.is_file():
        _LOGGER.info("Clearing stale or mismatched ZeroTTS hybrid model cache at %s", dst)
        dst.unlink(missing_ok=True)
    elif dst.exists():
        _LOGGER.info("Clearing stale ZeroTTS hybrid model non-regular path at %s", dst)
        dst.unlink(missing_ok=True)

    hybrid_source = snapshot_path / artifact.local_name
    if not hybrid_source.is_file():
        alt_hybrid = snapshot_path / Path(artifact.local_name).name
        if alt_hybrid.is_file():
            hybrid_source = alt_hybrid
    if hybrid_source.is_file() and _is_verified_file(hybrid_source, artifact.sha256):
        _copy_or_link(hybrid_source, dst)
        return dst

    q8_artifact = ZEROTTS_MODEL.gguf_model
    if q8_artifact is None:
        raise RuntimeError("Base ZeroTTS Q8 GGUF artifact is missing")
    q8_source = _verified_zerotts_source(snapshot_path, q8_artifact)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Rebuilding ZeroTTS hybrid model %s from base Q8 artifact", dst)
    try:
        convert_zerotts_q8_to_q4_hybrid(q8_source, dst)
        if not _is_verified_file(dst, artifact.sha256):
            raise RuntimeError(
                f"Generated ZeroTTS hybrid model {dst!s} does not match its recorded SHA-256 digest"
            )
    except Exception as err:
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink(missing_ok=True)
        raise HybridConversionError(str(err)) from err
    return dst


def _find_zerotts_int8_codec_candidates(
    snapshot_path: Path,
    artifact: ZeroTtsArtifact,
) -> tuple[Path, ...]:
    """Return candidate search locations for the optional ZeroTTS INT8 codec model."""
    return (
        snapshot_path / artifact.remote_name,
        snapshot_path / artifact.local_name,
        _BUNDLED_ASSETS_DIR / artifact.local_name,
        _BUNDLED_ASSETS_DIR / Path(artifact.local_name).name,
    )


def _locate_zerotts_int8_codec_source(
    snapshot_path: Path,
    artifact: ZeroTtsArtifact,
) -> Path | None:
    """Locate optional ZeroTTS INT8 codec model across snapshot and bundled package assets."""
    search_locations = _find_zerotts_int8_codec_candidates(snapshot_path, artifact)
    existing_candidates = [candidate for candidate in search_locations if candidate.is_file()]
    if not existing_candidates:
        _LOGGER.debug(
            "Optional ZeroTTS INT8 codec asset not found in snapshot %s "
            "or package assets; falling back to FP32",
            snapshot_path,
        )
        return None

    for candidate in existing_candidates:
        if _is_verified_file(candidate, artifact.sha256):
            return candidate

    raise RuntimeError(
        f"Pinned ZeroTTS artifact {artifact.remote_name!r} does not match its recorded "
        f"SHA-256 digest"
    )


def _structure_zerotts_artifact(
    snapshot_path: Path,
    dest_dir: Path,
    artifact: ZeroTtsArtifact,
) -> Path | None:
    """Structure a single ZeroTTS model artifact into destination directory."""
    dst = dest_dir / artifact.local_name
    if artifact.local_name == f"gguf/{ZeroTtsFile.Q4_HYBRID_GGUF_MODEL}":
        return _structure_zerotts_hybrid_artifact(snapshot_path, dst, artifact)

    if artifact.local_name == f"onnx/codec/{ZeroTtsFile.DECODE_STEP_INT8_ONNX}":
        if not dst.is_symlink() and _is_verified_file(dst, artifact.sha256):
            return dst
        source = _locate_zerotts_int8_codec_source(snapshot_path, artifact)
        if source is None:
            return None
    else:
        source = _verified_zerotts_source(snapshot_path, artifact)

    _copy_or_link(source, dst)
    if not _is_verified_file(dst, artifact.sha256):
        raise RuntimeError(
            f"Structured ZeroTTS artifact {artifact.local_name!r} does not match its "
            f"recorded SHA-256 digest"
        )
    return dst


def _ensure_zerotts_int8_codec(
    download_dir: Path,
    dest_dir: Path,
    spec: ZeroTtsModelSpec,
    gguf_path: Path,
) -> None:
    """Structure the optional INT8 codec when the resolved model enables it."""
    if not tts_model.resolve_zerotts_codec_int8(model_name=gguf_path.name):
        return
    int8_name = f"onnx/codec/{ZeroTtsFile.DECODE_STEP_INT8_ONNX}"
    artifact = next((item for item in spec.codec_files if item.local_name == int8_name), None)
    if artifact is None:
        return
    if _is_verified_file(dest_dir / artifact.local_name, artifact.sha256):
        return
    with _model_structure_lock(download_dir):
        _structure_zerotts_artifact(dest_dir, dest_dir, artifact)


def _structure_zerotts_voice_files(snapshot_path: Path, dest_dir: Path) -> list[Path]:
    """Structure all packaged ZeroTTS voice npz files into the destination layout."""
    copied_paths: list[Path] = []
    for voice in ZEROTTS_VOICES:
        source = snapshot_path / voice.artifact.remote_name
        if not source.is_file():
            flat_source = snapshot_path / "voices" / f"{voice.id}.npz"
            if flat_source.is_file():
                source = flat_source
            else:
                continue
        if not _is_verified_file(source, voice.artifact.sha256):
            raise RuntimeError(
                f"Pinned ZeroTTS voice {voice.id!r} does not match its recorded SHA-256 digest"
            )
        dst = dest_dir / "voices" / voice.id / _ZEROTTS_VOICE_FILENAME
        _copy_or_link(source, dst)
        copied_paths.append(dst)
    return copied_paths


def _verify_configured_zerotts_voices(
    snapshot_path: Path,
    dest_dir: Path,
    voices: Sequence[AnyVoiceSpec],
) -> None:
    """Verify that all explicitly configured ZeroTTS voices exist and match pinned digests."""
    for v in voices:
        if isinstance(v, ZeroTtsVoiceSpec):
            expected_dst = dest_dir / "voices" / v.id / _ZEROTTS_VOICE_FILENAME
            if not expected_dst.is_file():
                raise FileNotFoundError(
                    f"Configured ZeroTTS voice {v.id!r} is missing from {snapshot_path!s}"
                )
            if not _is_verified_file(expected_dst, v.artifact.sha256):
                raise RuntimeError(
                    f"Configured ZeroTTS voice {v.id!r} does not match its recorded SHA-256 digest"
                )


def _structure_zerotts_files(
    snapshot_path: Path,
    dest_dir: Path,
    voices: Sequence[AnyVoiceSpec] | None = None,
    zerotts_model: ZeroTtsModelSpec | None = None,
) -> list[Path]:
    """Verify pinned ZeroTTS assets and expose them under a stable local layout.

    When ``voices`` is provided, every listed ZeroTTS voice must exist in the
    resulting layout and match its pinned digest.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_model = ZEROTTS_MODEL if zerotts_model is None else zerotts_model

    copied_paths: list[Path] = []
    for artifact in target_model.artifacts:
        path = _structure_zerotts_artifact(snapshot_path, dest_dir, artifact)
        if path is not None:
            copied_paths.append(path)
    copied_paths.extend(_structure_zerotts_voice_files(snapshot_path, dest_dir))
    if voices:
        _verify_configured_zerotts_voices(snapshot_path, dest_dir, voices)

    return copied_paths


def _copy_or_link(src: Path, dst: Path, *, replace_existing: bool = False) -> None:
    """Atomically hard-link an asset, falling back to a metadata-preserving copy."""
    source = src.resolve(strict=True)
    source_stat = source.stat()
    if dst.is_file():
        if not replace_existing:
            with contextlib.suppress(OSError):
                if os.path.samefile(source, dst):
                    return
            destination_stat = dst.stat()
            if (
                source_stat.st_size == destination_stat.st_size
                and source_stat.st_mtime_ns == destination_stat.st_mtime_ns
            ):
                return
    elif dst.exists():
        shutil.rmtree(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    temporary_path.unlink(missing_ok=True)
    try:
        try:
            os.link(source, temporary_path)
        except OSError as err:
            if err.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP}:
                raise
            shutil.copy2(source, temporary_path)
        os.replace(temporary_path, dst)
    finally:
        temporary_path.unlink(missing_ok=True)
