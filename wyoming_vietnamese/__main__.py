"""Process entry point for the combined Wyoming Vietnamese server."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import signal
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.modules[__name__].__package__ = "wyoming_vietnamese"

from wyoming.event import Event
from wyoming.server import AsyncServer, HandlerFactory

from .cache import BoundedLruCache, PersistentAudioCache, ResultCache
from .combined import CombinedEventHandler, combine_service_info
from .config import ServerConfig
from .const import (
    PROGRAM_NAME,
    STT_DIR,
    TTS_CACHE_DIR,
    TTS_DIR,
    ZEROTTS_SOURCE_COMMIT,
    Timeout,
    TtsCacheFile,
    TtsEngine,
    TtsProvider,
    ZeroTtsCodebook,
    ZeroTtsFile,
    ZeroTtsQuality,
)
from .cpu import resolve_cpu_threads
from .download import HybridConversionError, ModelDownloadResult, download_models
from .inference import create_inference_executor
from .protocol import ByteBudget, ConnectionLimiter
from .resources import DeviceResources, detect_device_resources, warn_if_weak_device
from .stt import SherpaSTTEventHandler, STTRecognizer, get_stt_info, initialize_stt, warm_up_stt
from .stt_model import AnySttModel, get_stt_model
from .tts import (
    TTSEngine,
    TTSEventHandler,
    get_tts_info,
    initialize_lazy_tts_voices,
    initialize_tts_voices,
    initialize_zerotts,
    validate_tts_voices_for_engine,
    warm_up_tts,
)
from .tts_model import (
    ZEROTTS_MODEL,
    LocalZeroTtsVoice,
    NghiTtsVoiceSpec,
    ZeroTtsModelResolution,
    ZeroTtsVoiceSpec,
    is_zerotts_edge_variant,
    resolve_quality_codebooks,
    resolve_zerotts_codec_int8,
    resolve_zerotts_model,
)
from .voice_usage import RecentVoiceStore
from .zerotts_preset import (
    CalibrationStoppedError,
    Candidate,
    PresetCache,
    Selection,
    download_for_calibration,
    prepare_preset,
    select_preset,
    with_preset,
)

_LOGGER = logging.getLogger(PROGRAM_NAME)


def configure_process_environment() -> None:
    """Set process-wide environment defaults before initializing native runtimes."""
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "30000")


configure_process_environment()


def _configure_logging(level: str) -> None:
    """Configure process logging once using the validated level."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )


async def _drain_inference(
    lock: asyncio.Lock,
    label: str,
    *,
    timeout: float = Timeout.SHUTDOWN_DRAIN,
) -> None:
    """Wait for one in-flight inference to finish before its model is released."""
    try:
        await asyncio.wait_for(lock.acquire(), timeout)
    except TimeoutError:
        _LOGGER.warning(
            "Timed out after %.1f seconds waiting for in-flight %s inference",
            timeout,
            label,
        )
        return
    lock.release()


async def _run_cleanup_bounded(label: str, cleanup: Callable[[], None], timeout: float) -> bool:
    """Run blocking cleanup in a daemon thread and report whether it finished in time."""
    finished = threading.Event()

    def runner() -> None:
        """Execute one cleanup callback and always release the waiters."""
        try:
            cleanup()
        except Exception:
            _LOGGER.exception("%s cleanup failed", label)
        finally:
            finished.set()

    threading.Thread(
        target=runner,
        name=f"shutdown-{label}",
        daemon=True,
    ).start()
    completed = await asyncio.to_thread(finished.wait, timeout)
    if not completed:
        _LOGGER.warning(
            "%s cleanup did not finish within %.1f seconds; continuing shutdown",
            label,
            timeout,
        )
    return completed


def _log_startup_configuration(
    server_config: ServerConfig,
    cpu_threads: int,
    stt_model: AnySttModel | None = None,
) -> None:
    """Log configured server parameters, directory targets, and model sources."""
    model = stt_model or get_stt_model(server_config.stt_engine)
    _LOGGER.info(
        "Configuration: port=%d threads=%d offline=%s stt_engine=%s tts_engine=%s "
        "tts_voices=%s tts_cache_enabled=%s",
        server_config.port,
        cpu_threads,
        server_config.offline,
        server_config.stt_engine,
        server_config.tts_engine,
        ",".join(voice.id for voice in server_config.tts_voices),
        server_config.tts_cache_enabled,
    )
    _LOGGER.info(
        "Model storage: cache_dir=%s, download_dir=%s",
        server_config.cache_dir,
        server_config.download_dir,
    )
    tts_provider_name = (
        TtsProvider.ZEROTTS
        if server_config.tts_engine == TtsEngine.ZEROTTS
        else TtsProvider.NGHITTS
    )
    _LOGGER.info(
        "Model sources: stt=%s@%s %s_voices=%s",
        model.repo,
        model.revision,
        tts_provider_name.lower(),
        ", ".join(voice.name for voice in server_config.tts_voices),
    )
    if server_config.tts_engine == TtsEngine.ZEROTTS:
        _LOGGER.info("ZeroTTS model: %s", server_config.zerotts_model)
    _LOGGER.info(
        "Transport limits: active_connections=%d event_timeout=%.1fs write_timeout=%.1fs "
        "stt_buffer_mb=%.1f",
        server_config.max_active_connections,
        server_config.event_timeout,
        server_config.write_timeout,
        server_config.max_stt_buffer_bytes / (1024 * 1024),
    )


def _init_zerotts_from_config(
    server_config: ServerConfig,
    tts_path: Path,
    cpu_threads: int,
    voices: tuple[ZeroTtsVoiceSpec, ...],
    *,
    zerotts_resolution: ZeroTtsModelResolution | None = None,
    max_codebooks: int | None = None,
) -> TTSEngine:
    """Initialize ZeroTTS engine respecting server configuration and thread policies.

    Args:
        server_config: Active server runtime configuration.
        tts_path: Directory where TTS assets and models are stored.
        cpu_threads: Allocated CPU thread count.
        voices: Configured ZeroTTS voices.
        zerotts_resolution: Optional resolved model resolution structure.
        max_codebooks: Optional explicit override for maximum acoustic codebooks.

    Returns:
        Configured TTSEngine instance.
    """
    cbk_override = server_config.zerotts_max_codebooks if max_codebooks is None else max_codebooks
    extra_kwargs: dict[str, Any] = {}
    if cbk_override is not None:
        extra_kwargs["max_codebooks"] = cbk_override

    if zerotts_resolution is not None:
        return initialize_zerotts(
            tts_path,
            voices,
            cpu_threads,
            resolution=zerotts_resolution,
            **extra_kwargs,
        )

    gguf_path = resolve_zerotts_model(tts_path, server_config.zerotts_model).gguf_path
    return initialize_zerotts(
        tts_path,
        voices,
        cpu_threads,
        gguf_path=gguf_path,
        **extra_kwargs,
    )


def _initialize_configured_tts(
    server_config: ServerConfig,
    tts_path: Path,
    cpu_threads: int,
    voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...] | None = None,
    *,
    all_voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...] | None = None,
    max_loaded_voices: int | None = None,
    zerotts_resolution: ZeroTtsModelResolution | None = None,
) -> TTSEngine:
    """Initialize the configured TTS engine according to selected engine."""
    selected_voices = server_config.tts_voices if voices is None else voices
    validate_tts_voices_for_engine(selected_voices, server_config.tts_engine)
    if server_config.tts_engine == TtsEngine.ZEROTTS:
        zerotts_voices = tuple(v for v in selected_voices if isinstance(v, ZeroTtsVoiceSpec))
        return _init_zerotts_from_config(
            server_config,
            tts_path,
            cpu_threads,
            zerotts_voices,
            zerotts_resolution=zerotts_resolution,
        )
    nghitts_voices = tuple(v for v in selected_voices if isinstance(v, NghiTtsVoiceSpec))
    configured_nghitts = (
        nghitts_voices
        if all_voices is None
        else tuple(v for v in all_voices if isinstance(v, NghiTtsVoiceSpec))
    )
    if max_loaded_voices is not None and len(configured_nghitts) > len(nghitts_voices):
        return initialize_lazy_tts_voices(
            tts_path,
            nghitts_voices,
            configured_nghitts,
            cpu_threads,
            max_loaded_voices,
        )
    return initialize_tts_voices(
        tts_path,
        configured_nghitts,
        cpu_threads,
    )


def _select_startup_voices(
    configured: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    recent_names: tuple[str, ...],
    max_voices: int | None,
) -> tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...]:
    """Select recent voices first, then configured defaults, within the device limit."""
    if max_voices == 0:
        return ()
    by_name = {voice.name: voice for voice in configured} | {
        voice.id: voice for voice in configured
    }
    selected: list[NghiTtsVoiceSpec | ZeroTtsVoiceSpec] = []
    for name in (*recent_names, *(voice.name for voice in configured)):
        voice = by_name.get(name)
        if voice is not None and voice not in selected:
            selected.append(voice)
    return tuple(selected if max_voices is None else selected[:max_voices])


def _select_loaded_voices(
    configured: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    recent_names: tuple[str, ...],
    tts_engine: str,
    max_voices: int | None,
) -> tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...]:
    """Limit resident NghiTTS models by RAM while retaining all shared ZeroTTS voices."""
    if tts_engine == TtsEngine.ZEROTTS:
        return configured
    return _select_startup_voices(configured, recent_names, max_voices)


def _resolve_effective_zerotts_codebooks(
    server_config: ServerConfig,
    tts_engine: TTSEngine | None = None,
) -> int:
    """Resolve effective codebook count from initialized engine or server configuration.

    Args:
        server_config: Process configuration containing ZeroTTS quality and codebook settings.
        tts_engine: Optional initialized TTS engine instance.

    Returns:
        Effective codebook depth clamped within supported bounds.
    """
    engine_cbks = getattr(tts_engine, "max_codebooks", None)
    if isinstance(engine_cbks, int):
        return max(ZeroTtsCodebook.MIN, min(ZeroTtsCodebook.MAX, engine_cbks))
    if server_config.zerotts_max_codebooks is not None:
        return max(
            ZeroTtsCodebook.MIN,
            min(ZeroTtsCodebook.MAX, server_config.zerotts_max_codebooks),
        )
    return resolve_quality_codebooks(
        server_config.zerotts_quality,
        is_edge=is_zerotts_edge_variant(),
    )


def _tts_cache_namespace(
    server_config: ServerConfig,
    voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    zerotts_model_identity: str | None = None,
    tts_engine: TTSEngine | None = None,
) -> bytes:
    """Fingerprint engine, sentence silence, voice artifacts, and ZeroTTS model for cache safety.

    Args:
        server_config: Server runtime configuration.
        voices: Configured voice specifications.
        zerotts_model_identity: Optional cryptographic fingerprint of the active ZeroTTS model.
        tts_engine: Optional initialized TTS engine instance.

    Returns:
        Deterministic SHA-256 digest bytes identifying the cache namespace.
    """
    digest = hashlib.sha256(server_config.tts_engine.encode("utf-8"))
    if server_config.tts_engine == TtsEngine.ZEROTTS:
        digest.update(ZEROTTS_MODEL.revision.encode("ascii"))
        digest.update(b"runtime:" + ZEROTTS_SOURCE_COMMIT.encode("ascii"))
        if zerotts_model_identity:
            digest.update(zerotts_model_identity.encode("utf-8"))
        for artifact in sorted(ZEROTTS_MODEL.codec_files, key=lambda a: a.local_name):
            digest.update(artifact.sha256.encode("ascii"))
        codec_int8 = getattr(tts_engine, "codec_int8", None)
        if not isinstance(codec_int8, bool):
            codec_int8 = resolve_zerotts_codec_int8(model_name=server_config.zerotts_model)
        digest.update(b"codec-int8:" + (b"1" if codec_int8 else b"0"))
        effective_cbks = _resolve_effective_zerotts_codebooks(server_config, tts_engine)
        digest.update(b"cbk" + effective_cbks.to_bytes(1, "big"))
    if voices:
        # Reordering TTS_VOICE changes which voice the engine treats as the default,
        # so the effective default identity is part of the namespace.
        digest.update(b"default:" + voices[0].id.encode("utf-8"))
    digest.update(server_config.tts_sentence_silence_ms.to_bytes(4, "big"))
    for voice in sorted(voices, key=lambda v: v.id):
        digest.update(voice.id.encode("utf-8"))
        for artifact in sorted(voice.artifacts, key=lambda a: a.local_name):
            digest.update(artifact.sha256.encode("ascii"))
    return digest.digest()


def _remove_obsolete_cache_namespaces(base_dir: Path, current_namespace: str) -> None:
    """Remove persistent cache entries that belong to a previous engine or voice revision."""
    try:
        if not base_dir.is_dir():
            return
        children = list(base_dir.iterdir())
    except OSError as err:
        _LOGGER.debug("Could not list TTS cache directory %s: %s", base_dir, err)
        return
    for child in children:
        if child.name == current_namespace:
            continue
        try:
            if child.is_dir():
                shutil.rmtree(child)
            elif child.suffix == TtsCacheFile.PCM_SUFFIX or child.name.startswith(
                TtsCacheFile.TEMP_PREFIX
            ):
                child.unlink(missing_ok=True)
        except OSError:
            _LOGGER.debug("Could not remove obsolete cache entry: %s", child)


def _initialize_tts_cache(
    server_config: ServerConfig,
    resources: DeviceResources,
    memory_cache_limits: tuple[int, int, int],
    tts_namespace: bytes,
) -> ResultCache:
    """Initialize persistent or RAM-only cache according to configuration and resources."""
    if not server_config.tts_cache_enabled:
        _LOGGER.info("TTS inference cache is disabled")
        return BoundedLruCache[bytes, bytes](
            max_entries=0,
            max_bytes=0,
            max_item_bytes=0,
            max_idle_seconds=0.0,
        )

    memory_entries, memory_bytes, memory_item_bytes = memory_cache_limits
    disk_entries, disk_bytes, disk_item_bytes, cache_idle_seconds = resources.disk_cache_limits()
    memory_cache = BoundedLruCache[bytes, bytes](
        max_entries=memory_entries,
        max_bytes=memory_bytes,
        max_item_bytes=memory_item_bytes,
        max_idle_seconds=cache_idle_seconds,
    )
    tts_namespace_label = tts_namespace.hex()[:16]
    tts_audio_base = server_config.cache_dir / TTS_CACHE_DIR
    _remove_obsolete_cache_namespaces(tts_audio_base, tts_namespace_label)
    try:
        tts_result_cache: ResultCache = PersistentAudioCache(
            tts_audio_base / tts_namespace_label,
            memory_cache,
            max_entries=disk_entries,
            max_bytes=disk_bytes,
            max_item_bytes=disk_item_bytes,
            max_idle_seconds=cache_idle_seconds,
        )
    except OSError as err:
        _LOGGER.warning("Could not initialize persistent TTS cache; using RAM-only cache: %s", err)
        tts_result_cache = memory_cache
    _LOGGER.info(
        "TTS inference cache: memory_tier=%s idle_seconds=%.0f, disk_entries=%d, "
        "disk_max_mb=%.1f, disk_max_item_mb=%.1f, ram_max_mb=%.1f",
        resources.tier,
        cache_idle_seconds,
        disk_entries,
        disk_bytes / (1024 * 1024),
        disk_item_bytes / (1024 * 1024),
        memory_bytes / (1024 * 1024),
    )
    return tts_result_cache


def _log_selected_voices(
    active_voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    configured_voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    tier: str,
) -> None:
    """Log startup voice selection and on-demand loading status."""
    _LOGGER.info(
        "Startup TTS voices selected by recent use: %s",
        ", ".join(voice.name for voice in active_voices),
    )
    if len(active_voices) < len(configured_voices):
        _LOGGER.info(
            "Memory profile %s: loading %d of %d configured NghiTTS voices at startup; "
            "remaining voices load on demand with LRU eviction",
            tier,
            len(active_voices),
            len(configured_voices),
        )


async def _warm_up_tts_safely(
    tts_engine: TTSEngine,
    active_voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    tts_engine_name: str,
) -> None:
    """Warm up TTS engine and ensure engine is closed if warm-up raises an exception."""
    try:
        await asyncio.to_thread(warm_up_tts, tts_engine, active_voices, tts_engine_name)
    except Exception:
        await asyncio.to_thread(tts_engine.close)
        raise


def _download_configured_models(server_config: ServerConfig) -> ModelDownloadResult:
    """Download required STT and TTS models based on server configuration.

    Args:
        server_config: Active server configuration instance.

    Returns:
        Structured mapping of downloaded model asset directories.
    """
    validate_tts_voices_for_engine(server_config.tts_voices, server_config.tts_engine)
    if server_config.tts_engine == TtsEngine.ZEROTTS:
        return download_models(
            cache_dir=server_config.cache_dir,
            download_dir=server_config.download_dir,
            tts_voices=server_config.tts_voices,
            offline=server_config.offline,
            tts_engine=server_config.tts_engine,
            stt_engine=server_config.stt_engine,
            zerotts_quant=server_config.zerotts_model,
        )
    return download_models(
        cache_dir=server_config.cache_dir,
        download_dir=server_config.download_dir,
        tts_voices=server_config.tts_voices,
        offline=server_config.offline,
        tts_engine=server_config.tts_engine,
        stt_engine=server_config.stt_engine,
    )


def _file_sha256(path: Path) -> str:
    """Return a file's lowercase SHA-256 digest."""
    with path.open("rb") as input_file:
        return hashlib.file_digest(input_file, "sha256").hexdigest()


def _resolve_zerotts_identity(
    tts_engine: str,
    zerotts_resolution: ZeroTtsModelResolution | None,
) -> str | None:
    """Resolve GGUF model identity digest for cache namespacing.

    Args:
        tts_engine: Selected TTS engine name.
        zerotts_resolution: Optional resolved ZeroTTS model specification and paths.

    Returns:
        SHA-256 digest, a metadata fallback for unreadable custom files, or None.
    """
    if tts_engine != TtsEngine.ZEROTTS or zerotts_resolution is None:
        return None
    if zerotts_resolution.spec.gguf_model is not None:
        return zerotts_resolution.spec.gguf_model.sha256
    custom_path = zerotts_resolution.gguf_path
    try:
        return f"custom:{_file_sha256(custom_path)}"
    except OSError as err:
        _LOGGER.warning(
            "Could not hash custom ZeroTTS model %s for cache identity: %s",
            custom_path,
            err,
        )
        try:
            stat = custom_path.stat()
        except OSError:
            return f"custom:{custom_path.name}"
        return f"custom:{custom_path.name}:{stat.st_size}:{stat.st_mtime_ns}"


def _create_server_handler_factory(
    server_config: ServerConfig,
    stt_recognizer: STTRecognizer,
    stt_info_event: Event,
    stt_lock: asyncio.Lock,
    stt_model_repo: str,
    stt_buffer_budget: ByteBudget,
    tts_engine: TTSEngine,
    tts_info_event: Event,
    tts_lock: asyncio.Lock,
    tts_result_cache: ResultCache,
    tts_namespace: bytes,
    voice_usage_store: RecentVoiceStore,
    inference_executor: Executor,
    connection_limiter: ConnectionLimiter,
    combined_info_event: Event,
) -> HandlerFactory:
    """Construct combined Wyoming handler factory wrapping STT and TTS services.

    Args:
        server_config: Active server configuration instance.
        stt_recognizer: Shared initialized STT recognizer.
        stt_info_event: Wyoming info event describing the STT service.
        stt_lock: Synchronization lock protecting concurrent STT inference.
        stt_model_repo: HuggingFace model repository name for STT.
        stt_buffer_budget: Byte budget limiter for buffered STT audio chunks.
        tts_engine: Shared initialized TTS engine instance.
        tts_info_event: Wyoming info event describing the TTS service.
        tts_lock: Synchronization lock protecting concurrent TTS inference.
        tts_result_cache: Two-tier RAM/disk cache for synthesized audio clips.
        tts_namespace: Deterministic namespace bytes isolating cached audio.
        voice_usage_store: Persistent usage store recording recently used voices.
        inference_executor: Dedicated thread pool executor for CPU-heavy inference.
        connection_limiter: Connection concurrency tracker and rejection guard.
        combined_info_event: Wyoming info event describing both STT and TTS services.

    Returns:
        Wyoming AsyncServer handler factory callback.
    """
    stt_handler_factory: HandlerFactory = partial(
        SherpaSTTEventHandler,
        stt_recognizer,
        stt_info_event,
        stt_lock,
        stt_model_repo,
        server_config.max_stt_audio_seconds,
        server_config.inference_queue_timeout,
        buffer_budget=stt_buffer_budget,
        event_timeout=server_config.event_timeout,
        write_timeout=server_config.write_timeout,
        inference_executor=inference_executor,
    )
    tts_handler_factory: HandlerFactory = partial(
        TTSEventHandler,
        tts_engine,
        tts_info_event,
        tts_lock,
        tts_result_cache,
        server_config.max_tts_text_chars,
        server_config.inference_queue_timeout,
        event_timeout=server_config.event_timeout,
        write_timeout=server_config.write_timeout,
        sentence_silence_ms=server_config.tts_sentence_silence_ms,
        clause_silence_ms=server_config.tts_clause_silence_ms,
        paragraph_silence_ms=server_config.tts_paragraph_silence_ms,
        inference_executor=inference_executor,
        voice_usage_store=voice_usage_store,
        cache_namespace=tts_namespace,
        max_request_seconds=server_config.max_tts_stream_seconds,
    )
    return partial(
        CombinedEventHandler,
        stt_handler_factory,
        tts_handler_factory,
        combined_info_event,
        connection_limiter=connection_limiter,
        event_timeout=server_config.event_timeout,
        write_timeout=server_config.write_timeout,
    )


def _register_shutdown_signals(
    loop: asyncio.AbstractEventLoop,
    shutdown_event: asyncio.Event | threading.Event,
) -> list[signal.Signals]:
    """Register SIGINT/SIGTERM handlers to trigger graceful shutdown event.

    Args:
        loop: Active asyncio event loop.
        shutdown_event: Event signaled when shutdown signal is captured.

    Returns:
        List of signal numbers successfully attached to the event loop.
    """
    registered: list[signal.Signals] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, shutdown_event.set)
        except NotImplementedError:
            break
        registered.append(signum)
    return registered


async def _shutdown_server(
    server: AsyncServer,
    connection_limiter: ConnectionLimiter,
    stt_lock: asyncio.Lock,
    tts_lock: asyncio.Lock,
    tts_result_cache: ResultCache,
    inference_executor: Executor,
    tts_engine: TTSEngine,
    registered_signals: list[signal.Signals],
    server_started: bool,
) -> None:
    """Drain in-flight inference, stop the server, and release model/cache resources.

    Args:
        server: Running AsyncServer instance.
        connection_limiter: Limiter tracking active connection handlers.
        stt_lock: Synchronization lock protecting STT inference.
        tts_lock: Synchronization lock protecting TTS inference.
        tts_result_cache: RAM/disk cache to flush during shutdown.
        inference_executor: Background executor running inference tasks.
        tts_engine: TTS engine instance to close.
        registered_signals: POSIX signals to detach from the loop.
        server_started: True if server socket listener started accepting connections.
    """
    _LOGGER.info("Stopping Wyoming services")
    loop = asyncio.get_running_loop()
    for signum in registered_signals:
        loop.remove_signal_handler(signum)
    if server_started:
        # Reject new handlers before observing the locks so a newly admitted
        # connection cannot start inference after a service has been drained.
        # Existing clients retain their writers until both independent model calls
        # have completed or timed out.
        connection_limiter.stop_accepting()
        await asyncio.gather(
            _drain_inference(stt_lock, "STT"),
            _drain_inference(tts_lock, "TTS"),
        )
        try:
            await server.stop()
        except Exception as err:
            _LOGGER.exception("Server shutdown failed: %s", err)
        if not await connection_limiter.wait_idle(Timeout.SHUTDOWN_DRAIN):
            _LOGGER.warning(
                "Releasing models while %d client handler(s) are still active",
                connection_limiter.active,
            )

    def clear_cache() -> None:
        """Flush pending disk ages and release the RAM mirror off the event loop."""
        tts_entries, tts_bytes = tts_result_cache.clear()
        _LOGGER.debug(
            "Cleared TTS RAM cache: entries=%d bytes=%d; persistent disk entries retained",
            tts_entries,
            tts_bytes,
        )

    await _run_cleanup_bounded("TTS cache", clear_cache, Timeout.SHUTDOWN_DRAIN)
    executor_stopped = await _run_cleanup_bounded(
        "inference executor",
        inference_executor.shutdown,
        Timeout.SHUTDOWN_DRAIN,
    )
    if executor_stopped:
        await _run_cleanup_bounded("TTS engine", tts_engine.close, Timeout.SHUTDOWN_DRAIN)
    else:
        inference_executor.shutdown(wait=False, cancel_futures=True)
        _LOGGER.warning(
            "Skipping TTS engine cleanup because the inference executor did not stop "
            "within %.1f seconds",
            Timeout.SHUTDOWN_DRAIN,
        )
    _LOGGER.info("Wyoming services stopped")


async def _run_startup[T](
    operation: Callable[[], T], stop: threading.Event, manage_signals: bool
) -> T:
    """Intercept signals only while a supervised job needs cancellation and cleanup."""
    loop = asyncio.get_running_loop()
    signals = _register_shutdown_signals(loop, stop) if manage_signals else []
    try:
        task = asyncio.create_task(asyncio.to_thread(operation))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            stop.set()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if stop.is_set():
            raise CalibrationStoppedError
        return result
    finally:
        for signum in signals:
            loop.remove_signal_handler(signum)


async def _load_selection(
    selection: Selection,
    threads: int,
    voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    max_loaded: int | None,
    calibration: PresetCache | None,
    stop: threading.Event,
    manage_signals: bool,
) -> tuple[Candidate, TTSEngine]:
    """Warm the serving engine, recovering with a verified fallback if necessary."""
    config = selection.selected.config

    async def load(candidate: Candidate) -> TTSEngine:
        """Load only the serving engine, after the calibration process has exited."""
        if stop.is_set():
            raise CalibrationStoppedError
        engine = _initialize_configured_tts(
            candidate.config,
            candidate.paths[TTS_DIR],
            threads,
            voices,
            all_voices=config.tts_voices,
            max_loaded_voices=max_loaded,
            zerotts_resolution=getattr(candidate.paths, "zerotts_resolution", None),
        )
        await _warm_up_tts_safely(engine, voices, config.tts_engine)
        if stop.is_set():
            await asyncio.to_thread(engine.close)
            raise CalibrationStoppedError
        return engine

    chosen = selection.selected
    try:
        return chosen, await load(chosen)
    except CalibrationStoppedError:
        raise
    except Exception:
        if calibration is None:
            raise
        fallback = selection.fallback
        if (
            fallback is None
            and chosen.quality == ZeroTtsQuality.ULTRA
            and (selection.persist or calibration.saved == ZeroTtsQuality.ULTRA)
        ):
            high = with_preset(config, ZeroTtsQuality.HIGH)
            paths = await _run_startup(
                partial(download_for_calibration, high, stop=stop), stop, manage_signals
            )
            fallback = Candidate(high, paths)
            if not fallback.matches():
                raise
        # A worker-verified fallback may be a custom Q8 depth on an offline host.
        if fallback is None:
            raise
        _LOGGER.warning("ZeroTTS startup failed; restoring %s", fallback.quality, exc_info=True)
    # Leave the exception scope so no traceback holds the old codec.
    return fallback, await load(fallback)


async def _start_tts(
    config: ServerConfig,
    paths: ModelDownloadResult,
    threads: int,
    voices: tuple[NghiTtsVoiceSpec | ZeroTtsVoiceSpec, ...],
    max_loaded: int | None,
    calibration: PresetCache | None,
    cancel: threading.Event | None = None,
    *,
    manage_signals: bool = False,
) -> tuple[ServerConfig, TTSEngine, ZeroTtsModelResolution | None]:
    """Warm up and finish any required calibration before creating the listener."""
    start = Candidate(config, paths)
    selection = Selection(start)
    stop = cancel or threading.Event()
    download = partial(download_for_calibration, stop=stop)

    if calibration is not None and getattr(paths, "zerotts_resolution", None) is not None:
        selection = await _run_startup(
            partial(select_preset, start, threads, calibration, download, stop),
            stop,
            manage_signals,
        )

    chosen, engine = await _load_selection(
        selection, threads, voices, max_loaded, calibration, stop, manage_signals
    )
    resolution = getattr(chosen.paths, "zerotts_resolution", None)
    if config.tts_engine != TtsEngine.ZEROTTS or resolution is None:
        return chosen.config, engine, resolution
    from .zerotts_engine import ZeroTtsGgmlEngine

    if not isinstance(engine, ZeroTtsGgmlEngine):
        return chosen.config, engine, resolution
    effective = chosen.effective_config(engine)
    actual = effective.zerotts_quality
    if actual != chosen.config.zerotts_quality:
        _LOGGER.warning("ZeroTTS effective preset differs from requested: %s", actual)
        if (
            calibration is not None
            and calibration.saved == chosen.quality
            and chosen.matches()
            and engine.codec_int8 != (chosen.quality != ZeroTtsQuality.ULTRA)
        ):
            # The saved measurements no longer describe the available decoder.
            await asyncio.to_thread(engine.close)
            del engine
            _LOGGER.info("ZeroTTS codec changed; benchmarking available presets")
            return await _start_tts(
                config,
                paths,
                threads,
                voices,
                max_loaded,
                replace(calibration, saved=None),
                stop,
                manage_signals=manage_signals,
            )
    elif calibration is not None:
        if selection.persist and chosen is selection.selected:
            calibration.save(chosen.quality)
        _LOGGER.info("ZeroTTS auto selected preset: %s model=%s", actual, resolution.gguf_path.name)
    return effective, engine, resolution


async def run_server(
    config: ServerConfig | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Initialize models, bind both services, and shut down gracefully.

    An optional stop_event ends serving after the listener starts, even if already
    set. To interrupt calibration during startup, cancel the run_server task.
    """
    server_config = config or ServerConfig.from_env()
    stt_model = get_stt_model(server_config.stt_engine)
    cpu_threads = resolve_cpu_threads(server_config.cpu_threads)
    _configure_logging(server_config.log_level)
    resources = detect_device_resources()
    memory_cache_limits = resources.ram_cache_limits()
    server_config.cache_dir.mkdir(parents=True, exist_ok=True)
    server_config.download_dir.mkdir(parents=True, exist_ok=True)
    server_config, calibration = prepare_preset(server_config, resources, cpu_threads)
    voice_usage_store = RecentVoiceStore(server_config.cache_dir / "recent_tts_voices.json")
    recent_voice_names = await asyncio.to_thread(voice_usage_store.get_recent)
    active_voices = _select_loaded_voices(
        server_config.tts_voices,
        recent_voice_names,
        server_config.tts_engine,
        resources.max_tts_voices,
    )
    cache_ram_bytes = memory_cache_limits[1] if server_config.tts_cache_enabled else 0
    estimate_model = None
    if server_config.tts_engine == TtsEngine.ZEROTTS:
        # Fresh calibration can load Ultra even when the starting preset uses Q4.
        estimate_model = (
            ZeroTtsFile.Q8_0_GGUF_MODEL
            if calibration is not None and calibration.saved is None
            else server_config.zerotts_model
        )
    warn_if_weak_device(
        resources,
        server_config.tts_engine,
        len(active_voices),
        cpu_threads,
        cache_ram_bytes,
        stt_engine=server_config.stt_engine,
        tts_model=estimate_model,
    )
    _log_selected_voices(active_voices, server_config.tts_voices, str(resources.tier))
    _LOGGER.info("Starting Wyoming Vietnamese server initialization")
    _log_startup_configuration(server_config, cpu_threads, stt_model)

    try:
        paths = _download_configured_models(server_config)
    except HybridConversionError:
        if calibration is None:
            raise
        _LOGGER.warning("Q4 conversion failed; trying the verified Q8 snapshot")
        paths = _download_configured_models(with_preset(server_config, ZeroTtsQuality.ULTRA))
    if any(isinstance(v, LocalZeroTtsVoice) for v in active_voices):
        from .local_voices import prepare_local_voices

        active_voices = prepare_local_voices(
            active_voices, server_config.download_dir, server_config.offline, cpu_threads
        )
        server_config = replace(server_config, tts_voices=active_voices)

    _LOGGER.info("Initializing Speech-to-Text engine (%s)", server_config.stt_engine)
    stt_recognizer = initialize_stt(
        paths[STT_DIR],
        cpu_threads,
        model=stt_model,
    )
    await asyncio.to_thread(warm_up_stt, stt_recognizer)
    stt_info = get_stt_info(stt_model.repo, stt_model.revision, description=stt_model.description)

    _LOGGER.info("Initializing Text-to-Speech engine (%s)", server_config.tts_engine)
    loop = asyncio.get_running_loop()
    try:
        server_config, tts_engine, zerotts_resolution = await _start_tts(
            server_config,
            paths,
            cpu_threads,
            active_voices,
            resources.max_tts_voices,
            calibration,
            manage_signals=stop_event is None,
        )
    except CalibrationStoppedError:
        _LOGGER.info("ZeroTTS calibration cancelled before listener startup")
        return
    zerotts_model_name = (
        zerotts_resolution.gguf_path.name
        if zerotts_resolution is not None
        else server_config.zerotts_model
    )
    tts_info = get_tts_info(
        server_config.tts_voices,
        engine=server_config.tts_engine,
        zerotts_model_name=zerotts_model_name,
        zerotts_quality=server_config.zerotts_quality,
    )

    stt_lock = asyncio.Lock()
    tts_lock = asyncio.Lock()
    connection_limiter = ConnectionLimiter(server_config.max_active_connections)
    stt_buffer_budget = ByteBudget(server_config.max_stt_buffer_bytes)
    zerotts_model_identity = _resolve_zerotts_identity(
        server_config.tts_engine,
        zerotts_resolution,
    )
    tts_namespace = _tts_cache_namespace(
        server_config,
        server_config.tts_voices,
        zerotts_model_identity=zerotts_model_identity,
        tts_engine=tts_engine,
    )
    tts_result_cache = _initialize_tts_cache(
        server_config,
        resources,
        memory_cache_limits,
        tts_namespace,
    )
    inference_executor = create_inference_executor()
    handler_factory = _create_server_handler_factory(
        server_config,
        stt_recognizer,
        stt_info.event(),
        stt_lock,
        stt_model.repo,
        stt_buffer_budget,
        tts_engine,
        tts_info.event(),
        tts_lock,
        tts_result_cache,
        tts_namespace,
        voice_usage_store,
        inference_executor,
        connection_limiter,
        combine_service_info(stt_info, tts_info).event(),
    )

    uri = f"tcp://0.0.0.0:{server_config.port}"
    server = AsyncServer.from_uri(uri)
    shutdown_event = stop_event or asyncio.Event()
    registered_signals = (
        _register_shutdown_signals(loop, shutdown_event) if stop_event is None else []
    )

    server_started = False
    try:
        await server.start(handler_factory)
        server_started = True
        _LOGGER.info("Wyoming STT/TTS service is ready at %s", uri)
        await shutdown_event.wait()
    finally:
        await _shutdown_server(
            server,
            connection_limiter,
            stt_lock,
            tts_lock,
            tts_result_cache,
            inference_executor,
            tts_engine,
            registered_signals,
            server_started,
        )


def main() -> None:
    """Run the service process and translate startup failures into an exit code."""
    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        _LOGGER.info("Shutdown requested")
    except Exception:
        if not logging.getLogger().handlers:
            _configure_logging("INFO")
        _LOGGER.critical("Wyoming server startup or execution failed", exc_info=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
