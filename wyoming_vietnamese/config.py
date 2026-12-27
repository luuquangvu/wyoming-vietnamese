"""Validated environment configuration for the server process."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .const import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DOWNLOAD_DIR,
    DEFAULT_MAX_STT_AUDIO_SECONDS,
    DEFAULT_MAX_STT_BUFFER_MB,
    DEFAULT_MAX_TTS_STREAM_SECONDS,
    DEFAULT_MAX_TTS_TEXT_CHARS,
    DEFAULT_PORT,
    DEFAULT_STT_ENGINE,
    DEFAULT_TTS_ENGINE,
    DEFAULT_ZEROTTS_AUTO,
    ConnectionLimit,
    SttEngine,
    Timeout,
    TtsEngine,
    TtsSilenceMs,
    ZeroTtsCodebook,
    ZeroTtsEnv,
    ZeroTtsQuality,
)
from .tts_model import (
    DEFAULT_NGHITTS_VOICE_ID,
    DEFAULT_ZEROTTS_VOICE_ID,
    NGHITTS_VOICES_BY_ID,
    ZEROTTS_VOICES_BY_ID,
    NghiTtsVoiceSpec,
    ZeroTtsVoiceSpec,
    get_voice,
    is_zerotts_edge_variant,
    normalize_voice_id,
    normalize_zerotts_model,
    resolve_quality_codebooks,
    resolve_quality_zerotts_model,
)

AnyVoiceSpec = NghiTtsVoiceSpec | ZeroTtsVoiceSpec

_LOGGER = logging.getLogger(__name__)
_VOICE_SEPARATOR_PATTERN = re.compile(r"[,\s]+")

DEPRECATED_SETTINGS = frozenset(
    {
        "TTS_CACHE_IDLE_SECONDS",
        "TTS_CACHE_MAX_ENTRIES",
        "TTS_CACHE_MAX_MB",
        "TTS_CACHE_MAX_ITEM_MB",
        "TTS_SILENCE_JITTER_PERCENT",
        "ZEROTTS_CODEC_THREADS",
        "ZEROTTS_GGML_THREADS",
        "ZEROTTS_OPPORTUNISTIC",
    }
)


def get_env_bool(
    name: str,
    default: bool,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Read a strict boolean environment variable."""
    env = os.environ if environ is None else environ
    raw_value = env.get(name)
    if raw_value is None or not raw_value.strip():
        return default

    value = raw_value.strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of true/false, 1/0, yes/no, or on/off")


def _get_int(
    environ: Mapping[str, str],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    """Read and range-check an integer environment variable."""
    raw_value = environ.get(name)
    try:
        value = default if raw_value is None or not raw_value.strip() else int(raw_value)
    except ValueError as err:
        raise ValueError(f"{name} must be an integer") from err

    if value < minimum or (maximum is not None and value > maximum):
        suffix = f" and at most {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be at least {minimum}{suffix}")
    return value


def get_wyoming_port(environ: Mapping[str, str]) -> int:
    """Read the shared endpoint without loading model or voice configuration."""
    return _get_int(environ, "WYOMING_PORT", DEFAULT_PORT, minimum=1, maximum=65535)


def _validate_float_bounds(
    minimum_exclusive: float | None,
    minimum_inclusive: float | None,
    maximum_inclusive: float | None,
) -> None:
    """Validate consistency of floating-point range bounds."""
    if minimum_exclusive is not None and minimum_inclusive is not None:
        raise ValueError("Cannot specify both minimum_exclusive and minimum_inclusive")
    if (
        maximum_inclusive is not None
        and minimum_inclusive is not None
        and maximum_inclusive < minimum_inclusive
    ):
        raise ValueError("maximum_inclusive cannot be less than minimum_inclusive")
    if (
        maximum_inclusive is not None
        and minimum_exclusive is not None
        and maximum_inclusive <= minimum_exclusive
    ):
        raise ValueError("maximum_inclusive must be greater than minimum_exclusive")


def _get_float(
    environ: Mapping[str, str],
    name: str,
    default: float,
    *,
    minimum_exclusive: float | None = None,
    minimum_inclusive: float | None = None,
    maximum_inclusive: float | None = None,
) -> float:
    """Read and range-check a floating-point environment variable.

    Specify either `minimum_exclusive` or `minimum_inclusive` (not both).
    `maximum_inclusive` must be >= `minimum_inclusive` or > `minimum_exclusive`.
    """
    _validate_float_bounds(minimum_exclusive, minimum_inclusive, maximum_inclusive)

    raw_value = environ.get(name)
    try:
        value = default if raw_value is None or not raw_value.strip() else float(raw_value)
    except ValueError as err:
        raise ValueError(f"{name} must be a number") from err

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum_exclusive is not None and value <= minimum_exclusive:
        raise ValueError(f"{name} must be greater than {minimum_exclusive}")
    if minimum_inclusive is not None and value < minimum_inclusive:
        raise ValueError(f"{name} must be at least {minimum_inclusive}")
    if maximum_inclusive is not None and value > maximum_inclusive:
        raise ValueError(f"{name} must be at most {maximum_inclusive}")
    return value


def _get_required_text(environ: Mapping[str, str], name: str, default: str) -> str:
    """Read a non-empty text environment variable."""
    if value := environ.get(name, default).strip():
        return value
    raise ValueError(f"{name} must not be empty")


def _get_stt_engine(environ: Mapping[str, str]) -> str:
    """Read and validate the STT engine (zipformer or gipformer)."""
    raw_engine = environ.get("STT_ENGINE", DEFAULT_STT_ENGINE).strip().lower()
    if raw_engine not in (SttEngine.ZIPFORMER, SttEngine.GIPFORMER):
        raise ValueError(f"STT_ENGINE must be one of: {SttEngine.ZIPFORMER}, {SttEngine.GIPFORMER}")
    return raw_engine


def _get_tts_engine(environ: Mapping[str, str]) -> str:
    """Read and validate the TTS engine (nghitts or zerotts)."""
    raw_engine = environ.get("TTS_ENGINE", DEFAULT_TTS_ENGINE).strip().lower()
    if raw_engine not in (TtsEngine.NGHITTS, TtsEngine.ZEROTTS):
        raise ValueError(f"TTS_ENGINE must be one of: {TtsEngine.NGHITTS}, {TtsEngine.ZEROTTS}")
    return raw_engine


def _get_tts_voices(
    environ: Mapping[str, str],
    tts_engine: str = DEFAULT_TTS_ENGINE,
) -> tuple[AnyVoiceSpec, ...]:
    """Read unique TTS voice IDs separated by commas and/or whitespace for the given engine."""
    default_voice_id = (
        DEFAULT_ZEROTTS_VOICE_ID if tts_engine == TtsEngine.ZEROTTS else DEFAULT_NGHITTS_VOICE_ID
    )
    raw_value = _get_required_text(environ, "TTS_VOICE", default_voice_id)
    voice_ids = [value.lower() for value in _VOICE_SEPARATOR_PATTERN.split(raw_value) if value]
    if not voice_ids:
        raise ValueError("TTS_VOICE must contain at least one voice ID")
    if tts_engine == TtsEngine.ZEROTTS:
        if any("/" in value or "\\" in value for value in voice_ids):
            raise ValueError("TTS_VOICE must be one of the available IDs, not a path")
        voice_ids = [normalize_voice_id(value) for value in voice_ids]
        if any(not value or len(value) > 64 for value in voice_ids):
            raise ValueError("TTS_VOICE IDs must contain 1-64 characters after normalization")
    if len(set(voice_ids)) != len(voice_ids):
        raise ValueError("TTS_VOICE must not contain duplicate voice IDs")

    if tts_engine == TtsEngine.ZEROTTS and (
        requested := set(voice_ids).difference(ZEROTTS_VOICES_BY_ID, NGHITTS_VOICES_BY_ID)
    ):
        from .local_voices import find_local_voices

        local = find_local_voices(
            requested,
            Path(_get_required_text(environ, "ZEROTTS_VOICES_DIR", "/app/voices")).expanduser(),
            Path(_get_required_text(environ, "DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)).expanduser(),
        )
        return tuple(local.get(v) or get_voice(v, engine=tts_engine) for v in voice_ids)
    return tuple(get_voice(voice_id, engine=tts_engine) for voice_id in voice_ids)


def _get_zerotts_quality(environ: Mapping[str, str]) -> str:
    """Read and validate the ZeroTTS quality tier."""
    raw_val = environ.get(ZeroTtsEnv.QUALITY, ZeroTtsQuality.AUTO).strip().lower()
    if not raw_val or raw_val == ZeroTtsQuality.AUTO:
        return ZeroTtsQuality.AUTO
    if raw_val in ZeroTtsQuality:
        return raw_val
    raise ValueError(
        f"{ZeroTtsEnv.QUALITY} is invalid: {raw_val!r}. "
        f"Expected one of: {', '.join(ZeroTtsQuality)}."
    )


def _get_zerotts_model(
    environ: Mapping[str, str],
    quality: str = ZeroTtsQuality.AUTO,
) -> str:
    """Read and validate the ZeroTTS model filename, quality tier default, or auto-selector."""
    if raw_value := environ.get(ZeroTtsEnv.MODEL, "").strip():
        normalized = normalize_zerotts_model(raw_value, preserve_auto=True)
        if normalized and normalized != DEFAULT_ZEROTTS_AUTO:
            return normalized
    return resolve_quality_zerotts_model(quality)


def _get_zerotts_max_codebooks(
    environ: Mapping[str, str],
    quality: str = ZeroTtsQuality.AUTO,
    *,
    is_edge: bool = False,
) -> int:
    """Read and validate the maximum codebooks count for ZeroTTS generation."""
    default = resolve_quality_codebooks(quality, is_edge=is_edge)
    return _get_int(
        environ,
        ZeroTtsEnv.MAX_CODEBOOKS,
        default,
        minimum=ZeroTtsCodebook.MIN,
        maximum=ZeroTtsCodebook.MAX,
    )


def _get_log_level(environ: Mapping[str, str]) -> str:
    """Read a logging level accepted by the standard library."""
    value = environ.get("LOG_LEVEL", "INFO").strip().upper()
    if value not in logging.getLevelNamesMapping():
        raise ValueError(f"LOG_LEVEL is invalid: {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Validated process configuration derived from environment variables."""

    port: int
    tts_engine: str
    tts_voices: tuple[AnyVoiceSpec, ...]
    cache_dir: Path
    download_dir: Path
    cpu_threads: int
    offline: bool
    log_level: str
    max_stt_audio_seconds: float
    max_tts_text_chars: int
    tts_paragraph_silence_ms: int
    tts_sentence_silence_ms: int
    tts_clause_silence_ms: int
    inference_queue_timeout: float
    event_timeout: float
    write_timeout: float
    max_active_connections: int
    max_stt_buffer_bytes: int
    tts_cache_enabled: bool = True
    stt_engine: str = DEFAULT_STT_ENGINE
    zerotts_model: str = DEFAULT_ZEROTTS_AUTO
    zerotts_max_codebooks: int | None = None
    zerotts_quality: str = ZeroTtsQuality.AUTO
    max_tts_stream_seconds: float = DEFAULT_MAX_TTS_STREAM_SECONDS

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServerConfig:
        """Build validated configuration, defaulting to the process environment.

        Raises:
            ValueError: If any configured value is invalid.
        """
        env = os.environ if environ is None else environ

        if deprecated_settings := sorted(DEPRECATED_SETTINGS.intersection(env)):
            settings = ", ".join(deprecated_settings)
            _LOGGER.warning(
                "Deprecated environment settings are ignored and should be removed: %s. "
                "These features are now managed automatically.",
                settings,
            )

        tts_engine = _get_tts_engine(env)
        stt_engine = _get_stt_engine(env)
        zerotts_quality = _get_zerotts_quality(env)
        zerotts_model = _get_zerotts_model(env, quality=zerotts_quality)
        # Leave depth unset until calibration so a directly supplied depth always wins.
        auto_depth = (
            tts_engine == TtsEngine.ZEROTTS
            and zerotts_quality == ZeroTtsQuality.AUTO
            and zerotts_model == DEFAULT_ZEROTTS_AUTO
            and not env.get(ZeroTtsEnv.MAX_CODEBOOKS, "").strip()
        )
        return cls(
            port=get_wyoming_port(env),
            stt_engine=stt_engine,
            tts_engine=tts_engine,
            tts_voices=_get_tts_voices(env, tts_engine),
            cache_dir=Path(_get_required_text(env, "CACHE_DIR", DEFAULT_CACHE_DIR)).expanduser(),
            download_dir=Path(
                _get_required_text(env, "DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR)
            ).expanduser(),
            cpu_threads=_get_int(env, "CPU_THREADS", 0, minimum=0),
            offline=get_env_bool("OFFLINE", False, env),
            log_level=_get_log_level(env),
            max_stt_audio_seconds=_get_float(
                env,
                "MAX_STT_AUDIO_SECONDS",
                DEFAULT_MAX_STT_AUDIO_SECONDS,
                minimum_exclusive=0,
            ),
            max_tts_text_chars=_get_int(
                env,
                "MAX_TTS_TEXT_CHARS",
                DEFAULT_MAX_TTS_TEXT_CHARS,
                minimum=1,
            ),
            max_tts_stream_seconds=_get_float(
                env,
                "MAX_TTS_STREAM_SECONDS",
                DEFAULT_MAX_TTS_STREAM_SECONDS,
                minimum_exclusive=0,
            ),
            tts_paragraph_silence_ms=_get_int(
                env,
                "TTS_PARAGRAPH_SILENCE_MS",
                TtsSilenceMs.PARAGRAPH,
                minimum=0,
                maximum=TtsSilenceMs.MAX,
            ),
            tts_sentence_silence_ms=_get_int(
                env,
                "TTS_SENTENCE_SILENCE_MS",
                TtsSilenceMs.SENTENCE,
                minimum=0,
                maximum=TtsSilenceMs.MAX,
            ),
            tts_clause_silence_ms=_get_int(
                env,
                "TTS_CLAUSE_SILENCE_MS",
                TtsSilenceMs.CLAUSE,
                minimum=0,
                maximum=TtsSilenceMs.MAX,
            ),
            inference_queue_timeout=_get_float(
                env,
                "INFERENCE_QUEUE_TIMEOUT",
                Timeout.INFERENCE_QUEUE,
                minimum_exclusive=0,
            ),
            event_timeout=_get_float(
                env,
                "WYOMING_EVENT_TIMEOUT",
                Timeout.EVENT,
                minimum_exclusive=0,
            ),
            write_timeout=_get_float(
                env,
                "WYOMING_WRITE_TIMEOUT",
                Timeout.WRITE,
                minimum_exclusive=0,
            ),
            max_active_connections=_get_int(
                env,
                "MAX_ACTIVE_CONNECTIONS",
                ConnectionLimit.MAX_ACTIVE,
                minimum=1,
            ),
            max_stt_buffer_bytes=(
                _get_int(
                    env,
                    "MAX_STT_BUFFER_MB",
                    DEFAULT_MAX_STT_BUFFER_MB,
                    minimum=1,
                )
                * 1024
                * 1024
            ),
            tts_cache_enabled=get_env_bool("TTS_CACHE_ENABLED", True, env),
            zerotts_quality=zerotts_quality,
            zerotts_model=zerotts_model,
            zerotts_max_codebooks=None
            if auto_depth
            else _get_zerotts_max_codebooks(
                env, quality=zerotts_quality, is_edge=is_zerotts_edge_variant()
            ),
        )
