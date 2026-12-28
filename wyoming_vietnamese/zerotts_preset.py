"""One-time ZeroTTS streaming calibration before accepting client requests."""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import platform
import signal
import socket
import threading
from collections.abc import Callable, Generator
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from stat import S_ISREG
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from .const import (
    DEFAULT_ZEROTTS_AUTO,
    TTS_DIR,
    ZEROTTS_SOURCE_COMMIT,
    TtsEngine,
    ZeroTtsCodebook,
    ZeroTtsFile,
    ZeroTtsQuality,
    ZeroTtsVariant,
)
from .cpu import _cpu_count_affinity_set, cpu_bandwidth_quota, detect_cpu_variant
from .download import ModelDownloadResult
from .tts_model import (
    ZEROTTS_MODEL,
    ZEROTTS_Q4_MODEL,
    ZeroTtsVoiceSpec,
    resolve_quality_codebooks,
    resolve_quality_zerotts_model,
)

if TYPE_CHECKING:
    from .config import ServerConfig
    from .resources import DeviceResources
    from .zerotts_engine import ZeroTtsGgmlEngine

_LOGGER = logging.getLogger(__name__)
_MEASUREMENT_TIMEOUT = 30.0
_STARTUP_TIMEOUT = 90.0
_QUIET_SECONDS = 3
_COOLDOWN_TIMEOUT = 20
_BACKGROUND_CPU_LIMIT = 0.20
_CONFIRMATION_PAUSE = 2.0
_LIB_DIR = Path(__file__).resolve().parent.parent / "lib"
_TIERS = (
    ZeroTtsQuality.ULTRA,
    ZeroTtsQuality.HIGH,
    ZeroTtsQuality.BALANCED,
    ZeroTtsQuality.MEDIUM,
    ZeroTtsQuality.LOW,
)
_PROBES = (
    (1234, "Nhiệt độ phòng khách là hai mươi sáu độ."),
    (5678, "Tất cả đèn trong nhà đã tắt."),
    (9012, "Bây giờ là bảy giờ sáng."),
)


def with_preset(config: ServerConfig, quality: ZeroTtsQuality) -> ServerConfig:
    """Apply a measured preset before model resolution, discovery and audio caching."""
    return replace(
        config,
        zerotts_quality=quality,
        zerotts_model=resolve_quality_zerotts_model(quality),
        zerotts_max_codebooks=resolve_quality_codebooks(quality),
    )


@dataclass
class PresetCache:
    """Persist a measured tier independently of synthesized audio and transient CPU load."""

    path: Path
    signature: str
    saved: ZeroTtsQuality | None = None
    _io_failed: bool = False

    def _fingerprint(self) -> str:
        """Include the libraries present at lookup or after successful preparation."""
        return f"{self.signature}:{_runtime_signature()}"

    def load(self) -> ZeroTtsQuality | None:
        """Ignore stale, unreadable or incomplete records."""
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(record, dict):
                if record.get("signature") != self._fingerprint():
                    _LOGGER.info("ZeroTTS preset cache signature changed; recalibrating")
                    return None
                quality = ZeroTtsQuality(record.get("preset"))
                if quality != ZeroTtsQuality.AUTO:
                    return quality
        except FileNotFoundError:
            return None
        except OSError as err:
            self._io_failed = True
            _LOGGER.warning("Disabling ZeroTTS preset cache for this startup: %s", err)
        except (ValueError, TypeError, RecursionError) as err:
            _LOGGER.warning("Ignoring invalid ZeroTTS preset cache: %s", err)
        return None

    def save(self, quality: ZeroTtsQuality) -> None:
        """Replace the record atomically; a read-only cache must not prevent startup."""
        if self._io_failed:
            return
        try:
            record = json.dumps({"signature": self._fingerprint(), "preset": quality})
            with TemporaryDirectory(dir=self.path.parent) as tmp:
                pending = Path(tmp) / self.path.name
                pending.write_text(record, encoding="utf-8")
                pending.replace(self.path)
        except OSError as err:
            self._io_failed = True
            _LOGGER.warning("Cannot persist ZeroTTS preset: %s", err)


def initial_preset(resources: DeviceResources, threads: int) -> ZeroTtsQuality:
    """Estimate the starting point using available cores and instruction support."""
    cores = min(threads, resources.physical_cpu_count or resources.cpu_count)
    variant = resources.cpu_variant
    if cores <= 1 or (cores <= 2 and resources.cpu_weak):
        return ZeroTtsQuality.LOW
    if variant == ZeroTtsVariant.AVX512 and cores >= 6:
        return ZeroTtsQuality.ULTRA
    if variant in (ZeroTtsVariant.AVX2, ZeroTtsVariant.AVX512) and cores >= 6:
        return ZeroTtsQuality.HIGH
    if cores >= 4 and variant in (
        ZeroTtsVariant.AVX2,
        ZeroTtsVariant.AVX512,
        ZeroTtsVariant.ARM_DOTPROD,
    ):
        return ZeroTtsQuality.BALANCED
    return ZeroTtsQuality.MEDIUM


def _cpu_model() -> str:
    """Distinguish CPUs sharing the same instruction set and core count."""
    try:
        data = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.processor()
    keys = {"model name", "cpu implementer", "cpu part", "hardware"}
    fields = {
        line.strip() for line in data.splitlines() if line.partition(":")[0].strip().lower() in keys
    }
    return "|".join(sorted(fields)) or platform.processor()


def _library_digest(path: Path) -> str:
    """Ignore packaging timestamps while detecting even same-size replacements."""
    try:
        if not S_ISREG(path.stat().st_mode):
            return "missing"
        with path.open("rb") as library:
            return hashlib.file_digest(library, "sha256").hexdigest()
    except FileNotFoundError:
        return "missing"
    except PermissionError:
        return "unreadable"


def _runtime_signature() -> str:
    """Track native overrides and the ordered fallback libraries available to GGML."""
    from .zerotts_engine import get_zerotts_candidate_lib_paths, zerotts_runtime_dependencies

    digests: dict[Path, str] = {}

    def digest(path: Path) -> str:
        """Hash each resolved file once per snapshot, including symlink aliases."""
        resolved = path.resolve()
        if resolved not in digests:
            digests[resolved] = _library_digest(resolved)
        return digests[resolved]

    candidates = []
    for variant, path in get_zerotts_candidate_lib_paths():
        value = digest(path)
        if value == "missing":
            continue
        candidates.append(f"{variant}:{path}:{value}")
        if value == "unreadable":
            continue
        # The loader looks beside the target of libzerotts.so, not beside its symlink.
        dependencies, missing = zerotts_runtime_dependencies(path.resolve().parent)
        if missing:
            candidates.append(f"incomplete:{','.join(missing)}")
        for dependency in dependencies:
            candidates.append(f"{dependency}:{digest(dependency)}")
    return "|".join(candidates)


def prepare_preset(
    config: ServerConfig, resources: DeviceResources, threads: int
) -> tuple[ServerConfig, PresetCache | None]:
    """Bypass calibration on manual settings or a matching saved selection."""
    if (
        config.tts_engine != TtsEngine.ZEROTTS
        or config.zerotts_quality != ZeroTtsQuality.AUTO
        or config.zerotts_model != DEFAULT_ZEROTTS_AUTO
        or config.zerotts_max_codebooks is not None
    ):
        return config, None
    prefix = (
        f"v3:{_cpu_model()}:{resources.cpu_arch}:{resources.cpu_variant}:{resources.cpu_count}:"
        f"{resources.physical_cpu_count}:{threads}:{cpu_bandwidth_quota()}:{ZEROTTS_SOURCE_COMMIT}:"
        f"{ZEROTTS_MODEL.revision}:{ZEROTTS_Q4_MODEL.revision}"
    )
    cache = PresetCache(config.cache_dir / "zerotts_preset.json", prefix)
    saved = cache.load()
    if saved is not None:
        _LOGGER.info("Requested saved ZeroTTS preset: %s", saved)
        return with_preset(config, saved), replace(cache, saved=saved)
    start = initial_preset(resources, threads)
    _LOGGER.info(
        "ZeroTTS auto: benchmarking to find the optimal preset (CPU=%s, threads=%d, start=%s)",
        resources.cpu_variant,
        threads,
        start,
    )
    return with_preset(config, start), cache


def _probe(engine: ZeroTtsGgmlEngine, seed: int, text: str) -> tuple[float, float]:
    """Measure real-time factor and first chunk delay without accessing the audio cache."""
    start = perf_counter()
    first = None
    samples = 0
    with closing(engine.infer_stream(text, seed=seed)) as stream:
        for chunk in stream:
            if first is None and chunk.size:
                first = perf_counter() - start
            samples += chunk.size
    if not samples or first is None:
        raise RuntimeError("Empty ZeroTTS calibration stream")
    return (perf_counter() - start) * engine.sample_rate / samples, first


class CalibrationStoppedError(Exception):
    """Startup was cancelled while waiting for a benchmark process."""


class RuntimePreparationError(Exception):
    """A shared runtime build failed; changing model depth cannot repair it."""


def _build_runtime() -> Path:
    """Publish a local runtime under the same variant directory used by the loader."""
    from tools.build_zerotts import build_zerotts_ggml_lib

    return build_zerotts_ggml_lib(
        _LIB_DIR,
        variant=detect_cpu_variant(),
        publish_subdir=True,
        supervised=True,
    )


def _fetch_models(config: ServerConfig) -> ModelDownloadResult:
    """Import the entry point by package name in the spawned interpreter."""
    from .__main__ import _download_configured_models

    return _download_configured_models(config)


def _startup_job(pipe: Connection, job: Callable[[], Path | ModelDownloadResult]) -> None:
    """Isolate blocking downloads and the entire compiler tree from the server."""
    with pipe:
        try:
            os.setsid()
            pipe.send(job())
        except Exception as err:
            pipe.send(str(err))


def _check_stop(stop: threading.Event | None) -> None:
    """Interrupt startup before starting or waiting for more work."""
    if stop is not None and stop.is_set():
        raise CalibrationStoppedError


def _wait_for_job(
    process: BaseProcess, reader: Connection, stop: threading.Event | None, timeout: float | None
) -> Path | ModelDownloadResult:
    """Require both a valid response and a clean exit within the same deadline."""
    deadline = perf_counter() + timeout if timeout is not None else None
    result: Path | ModelDownloadResult | None = None
    while result is None or process.exitcode is None:
        _check_stop(stop)
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("ZeroTTS runtime preparation timed out")
        if result is None:
            if not reader.poll(0.1):
                continue
            response = reader.recv()
            if not isinstance(response, (Path, ModelDownloadResult)):
                raise RuntimeError(f"ZeroTTS startup job failed: {response}")
            result = response
        process.join(0.1)
    if process.exitcode:
        raise RuntimeError("ZeroTTS startup job did not exit cleanly")
    return result


def _supervise(
    job: Callable[[], Path | ModelDownloadResult],
    stop: threading.Event | None,
    timeout: float | None = None,
    cleanup: Callable[[int], None] | None = None,
) -> Path | ModelDownloadResult:
    """Bound startup work without tying event loop shutdown to a blocking transfer."""
    _check_stop(stop)
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    with reader, writer:
        process = ctx.Process(target=_startup_job, args=(writer, job))
        process.start()
        writer.close()
        try:
            result = _wait_for_job(process, reader, stop, timeout)
        except BaseException:
            # The child calls setsid before starting any compiler. A stop before
            # setsid still needs the direct kill, even if no group exists yet.
            pid = process.pid
            if process.is_alive():
                process.kill()
            if pid is not None:
                with suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGKILL)
            process.join()
            process.close()
            if cleanup is not None and pid is not None:
                cleanup(pid)
            raise
        process.close()
        return result


def _clean_build(pid: int) -> None:
    """Restore only the interrupted builder's files after its process group is gone."""
    from .zerotts_engine import _clean_zerotts_build_workspace

    _clean_zerotts_build_workspace(_LIB_DIR, pid)
    _clean_zerotts_build_workspace(_LIB_DIR / detect_cpu_variant(), pid)


def download_for_calibration(
    config: ServerConfig, stop: threading.Event | None
) -> ModelDownloadResult:
    """Download an alternative GGUF with a cancellable owner."""
    result = _supervise(partial(_fetch_models, config), stop)
    if not isinstance(result, ModelDownloadResult):
        raise RuntimeError("Missing ZeroTTS download result")
    return result


class CooldownStatus(StrEnum):
    """Distinguish unavailable counters from unreliable measurements."""

    SETTLED = "settled"
    BUSY = "busy"
    UNAVAILABLE = "unavailable"
    INTERRUPTED = "interrupted"


def _cpu_ticks(affinity: set[int] | None = None) -> tuple[int, int] | None:
    """Sample the allowed CPUs, excluding guest counters already counted by Linux."""
    pending = {f"cpu{cpu}" for cpu in affinity} if affinity else {"cpu"}
    total = idle = 0
    try:
        with Path("/proc/stat").open(encoding="ascii") as stats:
            for line in stats:
                if not line.startswith("cpu"):
                    break
                fields = line.split()
                if fields[0] not in pending:
                    continue
                if len(fields) < 5:
                    return None
                ticks = [int(value) for value in fields[1:9]]
                total += sum(ticks)
                # Count I/O wait as pressure during image and model downloads.
                idle += ticks[3]
                pending.remove(fields[0])
                if not pending:
                    return total, idle
    except OSError, ValueError:
        return None
    return None


def _quiet_interval(previous: tuple[int, int], current: tuple[int, int]) -> bool:
    """Reject invalid deltas and require load strictly below the threshold."""
    total = current[0] - previous[0]
    idle = current[1] - previous[1]
    return total > 0 and 0 <= idle <= total and (total - idle) / total < _BACKGROUND_CPU_LIMIT


@dataclass(frozen=True)
class _Channel:
    """Exchange one small JSON line at a time, bounding even incomplete reads."""

    sock: socket.socket
    stop: threading.Event | None = None
    int8: bool = False
    adjustable: bool = True

    def pause(self, seconds: float) -> None:
        """Let background work settle without delaying shutdown."""
        if (self.stop or threading.Event()).wait(seconds):
            raise CalibrationStoppedError

    def wait_for_idle(self) -> CooldownStatus:
        """Wait for consecutive quiet intervals without bridging gaps in CPU samples."""
        affinity = _cpu_count_affinity_set()
        previous = _cpu_ticks(affinity)
        if previous is None:
            _LOGGER.info("CPU counters unavailable; using minimum ZeroTTS cooldown")
            self.pause(_QUIET_SECONDS)
            return CooldownStatus.UNAVAILABLE
        status = CooldownStatus.BUSY
        quiet = 0
        for elapsed in range(_COOLDOWN_TIMEOUT):
            self.pause(1)
            current = _cpu_ticks(affinity)
            if current is None:
                status = CooldownStatus.INTERRUPTED
            if previous is not None and current is not None and _quiet_interval(previous, current):
                quiet += 1
                if quiet == _QUIET_SECONDS:
                    _LOGGER.info("ZeroTTS benchmark: CPU settled after %d seconds", elapsed + 1)
                    return CooldownStatus.SETTLED
            else:
                quiet = 0
            previous = current
        _LOGGER.warning("ZeroTTS cooldown ended after %d seconds: %s", _COOLDOWN_TIMEOUT, status)
        return status

    def send(self, value: object) -> None:
        """Send a single result or command with a bounded write."""
        self.sock.settimeout(1)
        self.sock.sendall(json.dumps(value).encode() + b"\n")

    def recv(self, timeout: float) -> object:
        """Apply the deadline to the whole record, including partial messages."""
        deadline = perf_counter() + timeout
        data = bytearray()
        while len(data) < 4096:
            _check_stop(self.stop)
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError(f"ZeroTTS worker exceeded {timeout:g} seconds")
            self.sock.settimeout(min(remaining, 0.2))
            try:
                chunk = self.sock.recv(4096)
            except TimeoutError:
                continue
            if not chunk:
                raise EOFError("ZeroTTS worker disconnected")
            data.extend(chunk)
            if data.endswith(b"\n"):
                return json.loads(data)
        raise ValueError("Oversized ZeroTTS worker message")


def _worker(
    sock: socket.socket,
    assets: Path,
    model: Path,
    voices: tuple[ZeroTtsVoiceSpec, ...],
    threads: int,
    initial: ZeroTtsQuality,
) -> None:
    """Own native resources in a disposable process, reusing them across Q4 depths."""
    from .tts import initialize_zerotts, warm_up_tts
    from .zerotts_engine import (
        _ZEROTTS_BUILD_TIMEOUT_SECONDS,
        ZeroTtsBuildRequiredError,
        resolve_zerotts_ggml_lib,
    )

    with sock:
        channel = _Channel(sock)
        try:
            try:
                runtime = resolve_zerotts_ggml_lib(allow_build=False)
            except ZeroTtsBuildRequiredError:
                channel.send("build")
                path = channel.recv(_ZEROTTS_BUILD_TIMEOUT_SECONDS + _STARTUP_TIMEOUT)
                if not isinstance(path, str):
                    return
                runtime = resolve_zerotts_ggml_lib(Path(path), allow_build=False)
            adjustable = hasattr(runtime, "zerotts_set_max_codebooks")
            channel.send("adjustable" if adjustable else "fixed")
            if channel.recv(_STARTUP_TIMEOUT) != "initialize":
                return
            with closing(
                initialize_zerotts(
                    assets,
                    voices,
                    threads,
                    gguf_path=model,
                    max_codebooks=(
                        resolve_quality_codebooks(initial) if adjustable else ZeroTtsCodebook.MAX
                    ),
                    runtime=runtime,
                )
            ) as engine:
                warm_up_tts(engine, voices[:1], TtsEngine.ZEROTTS)
                channel.send("ready" if engine.codec_int8 else "fp32")
                while True:
                    quality = channel.recv(60)
                    if not isinstance(quality, str):
                        return
                    if adjustable:
                        depth = resolve_quality_codebooks(ZeroTtsQuality(quality))
                        engine.set_startup_codebooks(depth)
                    results = [_probe(engine, seed, text) for seed, text in _PROBES]
                    channel.send((median(r for r, _ in results), median(t for _, t in results)))
        except EOFError, BrokenPipeError:
            return
        except Exception as err:
            channel.send(str(err)[:200])


@contextmanager
def _session(
    config: ServerConfig,
    paths: ModelDownloadResult,
    threads: int,
    stop: threading.Event | None = None,
) -> Generator[_Channel]:
    """Bound initialization and always reap the worker before loading another model."""
    target = paths.zerotts_resolution
    if target is None:
        raise RuntimeError("Missing resolved ZeroTTS model")
    voices = tuple(v for v in config.tts_voices if isinstance(v, ZeroTtsVoiceSpec))
    ctx = multiprocessing.get_context("spawn")
    parent, child = socket.socketpair()
    with parent, child:
        process = ctx.Process(
            target=_worker,
            args=(
                child,
                paths[TTS_DIR],
                target.gguf_path,
                voices,
                threads,
                ZeroTtsQuality(config.zerotts_quality),
            ),
            daemon=True,
        )
        process.start()
        child.close()
        try:
            channel = _Channel(parent, stop)
            capability = channel.recv(_STARTUP_TIMEOUT)
            if capability == "build":
                from .zerotts_engine import _ZEROTTS_BUILD_TIMEOUT_SECONDS

                try:
                    built = _supervise(
                        _build_runtime, stop, _ZEROTTS_BUILD_TIMEOUT_SECONDS, _clean_build
                    )
                    if not isinstance(built, Path) or not built.is_file():
                        raise RuntimeError("ZeroTTS build produced no library")
                    channel.send(str(built))
                    capability = channel.recv(_STARTUP_TIMEOUT)
                except (RuntimeError, OSError, EOFError) as err:
                    raise RuntimePreparationError(str(err)) from err
            if capability not in ("adjustable", "fixed"):
                raise RuntimePreparationError(f"Could not prepare ZeroTTS: {capability}")
            channel.send("initialize")
            status = channel.recv(_STARTUP_TIMEOUT)
            if status not in ("ready", "fp32"):
                raise RuntimeError(f"ZeroTTS benchmark initialization failed: {status}")
            yield replace(channel, int8=status == "ready", adjustable=capability == "adjustable")
        finally:
            parent.close()
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join(5)
            if process.is_alive():
                raise RuntimeError("Could not stop ZeroTTS benchmark process")
            process.close()


def _measure_round(
    channel: _Channel, quality: ZeroTtsQuality, previous: ZeroTtsQuality | None
) -> ZeroTtsQuality:
    """Measure the current preset and suggest staying or moving one step."""
    channel.send(quality)
    result = channel.recv(_MEASUREMENT_TIMEOUT)
    if not isinstance(result, (list, tuple)) or len(result) != 2:
        raise RuntimeError(f"ZeroTTS benchmark failed: {result}")
    rtf, first = result
    _LOGGER.info("ZeroTTS preset %s: RTF=%.3f, first audio=%.0f ms", quality, rtf, first * 1000)
    index = _TIERS.index(quality)
    if rtf > 0.80 or first > 0.5:
        if quality == ZeroTtsQuality.LOW:
            _LOGGER.warning("ZeroTTS low preset still exceeds the streaming target")
            return quality
        return _TIERS[index + 1]
    if index and rtf < 0.65 and first < 0.4 and previous != _TIERS[index - 1]:
        return _TIERS[index - 1]
    return quality


def benchmark(
    channel: _Channel, quality: ZeroTtsQuality, previous: ZeroTtsQuality | None
) -> ZeroTtsQuality:
    """Require two slow rounds before reducing quality under transient load."""
    suggested = _measure_round(channel, quality, previous)
    if _TIERS.index(suggested) <= _TIERS.index(quality):
        return suggested
    _LOGGER.info("ZeroTTS preset %s exceeded target; confirming before downgrade", quality)
    channel.pause(_CONFIRMATION_PAUSE)
    if _measure_round(channel, quality, previous) == suggested:
        return suggested
    _LOGGER.info("ZeroTTS preset %s had mixed results; measuring a third round", quality)
    channel.pause(_CONFIRMATION_PAUSE)
    if _measure_round(channel, quality, previous) == suggested:
        return suggested
    return quality


@dataclass(frozen=True)
class Candidate:
    """Keep a preset paired with the verified files that actually implement it."""

    config: ServerConfig
    paths: ModelDownloadResult

    @property
    def quality(self) -> ZeroTtsQuality:
        """Return the requested non-auto tier."""
        return ZeroTtsQuality(self.config.zerotts_quality)

    def matches(self) -> bool:
        """Reject unpinned and substituted models for calibration and cache reuse."""
        target = self.paths.zerotts_resolution
        spec = ZEROTTS_MODEL if self.quality == ZeroTtsQuality.ULTRA else ZEROTTS_Q4_MODEL
        return (
            target is not None
            and target.gguf_path.name == self.config.zerotts_model
            and target.spec.gguf_model == spec.gguf_model
        )

    def effective_config(self, engine: ZeroTtsGgmlEngine) -> ServerConfig:
        """Report only a preset implemented by the actual model, codec and depth."""
        resolution = self.paths.zerotts_resolution
        if resolution is not None and resolution.gguf_path == engine.gguf_path:
            for tier in _TIERS:
                if resolve_quality_codebooks(
                    tier
                ) == engine.max_codebooks and engine.codec_int8 == (tier != ZeroTtsQuality.ULTRA):
                    candidate = Candidate(with_preset(self.config, tier), self.paths)
                    if candidate.matches():
                        return candidate.config
        return replace(
            self.config,
            zerotts_model=str(engine.gguf_path),
            zerotts_quality="custom",
            zerotts_max_codebooks=engine.max_codebooks,
        )


@dataclass(frozen=True)
class Selection:
    """A selected startup configuration, optional recovery target and persistence policy."""

    selected: Candidate
    fallback: Candidate | None = None
    persist: bool = False

    def apply_cooldown_policy(
        self, initial: ZeroTtsQuality, cooldown: CooldownStatus | None
    ) -> Selection:
        """Keep a downgrade temporary if CPU load never settled during sampling."""
        if (
            self.persist
            and cooldown
            in (CooldownStatus.BUSY, CooldownStatus.INTERRUPTED, CooldownStatus.UNAVAILABLE)
            and _TIERS.index(self.selected.quality) > _TIERS.index(initial)
        ):
            _LOGGER.warning("Skipping ZeroTTS downgrade cache: cooldown %s", cooldown)
            return Selection(self.selected, self.fallback, persist=False)
        return self


@dataclass
class _Search:
    """Track verified candidates separately from attempted tiers across model changes."""

    current: Candidate
    substituted: bool
    persist: bool
    prior: ZeroTtsQuality | None = None
    last_good: Candidate | None = None
    adjustable: bool = True

    def configure(self, channel: _Channel) -> None:
        """Match the first measurement to the loaded runtime's capabilities."""
        expected_int8 = self.current.config.zerotts_model == ZeroTtsFile.Q4_HYBRID_GGUF_MODEL
        if channel.int8 != expected_int8:
            self.persist = False
        self.adjustable = channel.adjustable
        if not self.adjustable:
            quality = ZeroTtsQuality.HIGH if expected_int8 else ZeroTtsQuality.ULTRA
            self.current = Candidate(with_preset(self.current.config, quality), self.current.paths)

    def can_downgrade(self) -> bool:
        """Fixed depth permits only a switch from the requested Q8 to Q4."""
        quality = self.current.quality
        return quality != ZeroTtsQuality.LOW and (
            self.adjustable or (quality == ZeroTtsQuality.ULTRA and not self.substituted)
        )

    def measure(self, channel: _Channel) -> ZeroTtsQuality:
        """Skip confirmation when a slow round cannot change the selection."""
        measure = benchmark if self.can_downgrade() else _measure_round
        return measure(channel, self.current.quality, self.prior)

    def measured(self, suggested: ZeroTtsQuality) -> Selection | ZeroTtsQuality:
        """Stop at the target, a runtime limit, or a reversal of direction."""
        quality = self.current.quality
        if not self.can_downgrade() and _TIERS.index(suggested) > _TIERS.index(quality):
            _LOGGER.warning("Full-depth ZeroTTS exceeds target; cannot reduce depth")
            return Selection(self.current, self.last_good, self.persist)
        if suggested == quality or (self.substituted and suggested == ZeroTtsQuality.ULTRA):
            return Selection(self.current, self.last_good, self.persist)
        if suggested == self.prior and self.last_good is not None:
            return Selection(self.last_good, persist=self.persist)
        self.last_good = self.current
        return suggested

    def failed(self, err: Exception) -> Selection | ZeroTtsQuality:
        """Roll back a failed upgrade or try the next lower unmeasured tier."""
        quality = self.current.quality
        _LOGGER.warning("ZeroTTS calibration failed at %s: %s", quality, err)
        if self.last_good and _TIERS.index(self.last_good.quality) > _TIERS.index(quality):
            return Selection(self.last_good)
        if not self.can_downgrade():
            if self.last_good is None:
                raise RuntimeError("No ZeroTTS preset completed calibration") from err
            return Selection(self.last_good)
        self.persist = False
        return _TIERS[_TIERS.index(quality) + 1]

    def switch_model(
        self, config: ServerConfig, download: Callable[[ServerConfig], ModelDownloadResult]
    ) -> Selection | None:
        """Switch verified files or keep probing smaller Q8 depths when Q4 is unavailable."""
        try:
            candidate = Candidate(config, download(config))
            if not candidate.matches():
                raise RuntimeError(f"{config.zerotts_model} unavailable")
        except CalibrationStoppedError:
            raise
        except Exception as err:
            _LOGGER.warning("Cannot switch ZeroTTS preset: %s", err)
            if self.current.quality != ZeroTtsQuality.ULTRA or not self.adjustable:
                if self.last_good is None:
                    raise RuntimeError("No usable ZeroTTS model for calibration") from err
                return Selection(self.last_good)
            # Q8/16 was already attempted. The next distinct Q8 depth is 14.
            self.substituted = True
            self.persist = False
            self.prior = ZeroTtsQuality.HIGH
            self.current = Candidate(self.at_depth(ZeroTtsQuality.BALANCED), self.current.paths)
        else:
            self.prior, self.current = self.current.quality, candidate
        return None

    def at_depth(self, quality: ZeroTtsQuality) -> ServerConfig:
        """Keep the available GGUF when measuring a substituted model."""
        config = with_preset(self.current.config, quality)
        if self.substituted:
            config = replace(config, zerotts_model=self.current.config.zerotts_model)
        return config


def select_preset(
    start: Candidate,
    threads: int,
    cache: PresetCache,
    download: Callable[[ServerConfig], ModelDownloadResult],
    stop: threading.Event | None = None,
) -> Selection:
    """Follow measured performance in one direction without revisiting previous tiers."""
    current = start
    substituted = not start.matches()
    if substituted:
        target = start.paths.zerotts_resolution
        if target is None:
            return Selection(start)
        actual = (
            ZeroTtsQuality.ULTRA
            if target.gguf_path.name == ZeroTtsFile.Q8_0_GGUF_MODEL
            else ZeroTtsQuality.HIGH
        )
        current = Candidate(with_preset(start.config, actual), start.paths)
        if not current.matches():
            return Selection(start)
        if actual == ZeroTtsQuality.ULTRA:
            # With only Q8 available, retain the CPU-selected depth and measure
            # custom Q8/FP32 depths without retrying the unavailable Q4 model.
            current = Candidate(
                replace(start.config, zerotts_model=target.gguf_path.name), start.paths
            )
        _LOGGER.warning("Model substituted; benchmarking %s without changing cache", actual)
    elif cache.saved == start.quality:
        return Selection(start)

    search = _Search(current, substituted, persist=not substituted)
    return _measure_presets(search, threads, download, stop)


def _measure_presets(
    search: _Search,
    threads: int,
    download: Callable[[ServerConfig], ModelDownloadResult],
    stop: threading.Event | None,
) -> Selection:
    """Reuse one worker per model and release it before any replacement download."""
    channel = None
    initial = search.current.quality
    cooldown = None
    with ExitStack() as stack:
        while True:
            _check_stop(stop)
            try:
                if channel is None:
                    current = search.current
                    channel = stack.enter_context(
                        _session(current.config, current.paths, threads, stop)
                    )
                    search.configure(channel)
                if cooldown is None:
                    cooldown = channel.wait_for_idle()
                suggested = search.measure(channel)
            except (OSError, EOFError, RuntimeError, ValueError) as err:
                stack.close()
                channel = None
                decision = search.failed(err)
            else:
                decision = search.measured(suggested)
            if isinstance(decision, Selection):
                return decision.apply_cooldown_policy(initial, cooldown)
            config = search.at_depth(decision)
            if config.zerotts_model == search.current.config.zerotts_model:
                search.prior = search.current.quality
                search.current = Candidate(config, search.current.paths)
                continue
            stack.close()
            channel = None
            _check_stop(stop)
            if result := search.switch_model(config, download):
                return result
