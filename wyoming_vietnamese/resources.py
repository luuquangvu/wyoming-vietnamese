"""Container-aware hardware classification and runtime resource policy."""

from __future__ import annotations

import logging
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

import psutil

from .const import ZEROTTS_EDGE_VARIANTS, SttEngine, TtsEngine, ZeroTtsVariant
from .cpu import (
    available_cpu_count,
    available_physical_cpu_count,
    detect_cpu_variant,
    get_host_cpu_flags,
)
from .tts_model import normalize_zerotts_model

_LOGGER = logging.getLogger(__name__)
_GIB = 1024**3
_MIB = 1024**2
# Whole-service request-peak RSS measured locally with CPU_THREADS=4/8 and one
# resident voice. Values are rounded up to the next 16 MiB to leave allocation
# headroom while staying close to observed process usage. ZeroTTS Q8_0 adds
# roughly 74-80 MiB over the Q4-Hybrid model on the same STT/TTS pair.
_SERVICE_MEMORY_ESTIMATES: Mapping[tuple[str, str], int] = MappingProxyType(
    {
        (SttEngine.ZIPFORMER, TtsEngine.NGHITTS): 320 * _MIB,
        (SttEngine.GIPFORMER, TtsEngine.NGHITTS): 368 * _MIB,
        (SttEngine.ZIPFORMER, TtsEngine.ZEROTTS): 672 * _MIB,
        (SttEngine.GIPFORMER, TtsEngine.ZEROTTS): 720 * _MIB,
        # Budget conservatively at the larger existing tier until both pairs are profiled.
        (SttEngine.TINYASR, TtsEngine.NGHITTS): 368 * _MIB,
        (SttEngine.TINYASR, TtsEngine.ZEROTTS): 720 * _MIB,
    }
)
_NGHITTS_ADDITIONAL_VOICE_BYTES = 96 * _MIB
_ZEROTTS_Q8_ADDITIONAL_BYTES = 80 * _MIB
# Headroom policy grounded in earlyoom's default 10% available-memory threshold
# (capped at 1 GiB per earlyoom's documented example) plus Kubernetes' 100 MiB
# Linux hard-eviction floor. MemAvailable already accounts for current OS/page
# cache usage and kernel watermarks, so this is extra headroom for host jitter,
# allocator spikes, and fragmentation rather than a second full OS reservation.
_SYSTEM_RESERVE_RATE_PERCENT = 10
_SYSTEM_RESERVE_CAP_BYTES = _GIB
_SYSTEM_RESERVE_EVICTION_BYTES = 100 * _MIB
_SYSTEM_RESERVE_FLOOR_BYTES = 256 * _MIB


class DeviceTier(StrEnum):
    """Broad device classes used to scale optional TTS resources."""

    WEAK = "weak"
    AVERAGE = "average"
    STRONG = "strong"


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    """Memory thresholds and TTS resource limits for one tier."""

    memory_below_bytes: int | None
    max_tts_voices: int | None
    max_ram_cache_entries: int
    max_ram_cache_bytes: int
    max_ram_cache_item_bytes: int
    max_disk_cache_entries: int
    max_disk_cache_bytes: int
    max_disk_cache_item_bytes: int
    cache_idle_seconds: float


DEVICE_POLICIES: Mapping[DeviceTier, DevicePolicy] = MappingProxyType(
    {
        DeviceTier.WEAK: DevicePolicy(
            memory_below_bytes=2 * _GIB,
            max_tts_voices=1,
            max_ram_cache_entries=64,
            max_ram_cache_bytes=16 * 1024 * 1024,
            max_ram_cache_item_bytes=2 * 1024 * 1024,
            max_disk_cache_entries=256,
            max_disk_cache_bytes=128 * 1024 * 1024,
            max_disk_cache_item_bytes=8 * 1024 * 1024,
            cache_idle_seconds=2_592_000.0,
        ),
        DeviceTier.AVERAGE: DevicePolicy(
            memory_below_bytes=6 * _GIB,
            max_tts_voices=2,
            max_ram_cache_entries=256,
            max_ram_cache_bytes=64 * 1024 * 1024,
            max_ram_cache_item_bytes=8 * 1024 * 1024,
            max_disk_cache_entries=1_024,
            max_disk_cache_bytes=256 * 1024 * 1024,
            max_disk_cache_item_bytes=8 * 1024 * 1024,
            cache_idle_seconds=2_592_000.0,
        ),
        DeviceTier.STRONG: DevicePolicy(
            memory_below_bytes=None,
            max_tts_voices=None,
            max_ram_cache_entries=2_048,
            max_ram_cache_bytes=512 * 1024 * 1024,
            max_ram_cache_item_bytes=8 * 1024 * 1024,
            max_disk_cache_entries=2_048,
            max_disk_cache_bytes=512 * 1024 * 1024,
            max_disk_cache_item_bytes=8 * 1024 * 1024,
            cache_idle_seconds=2_592_000.0,
        ),
    }
)


@dataclass(frozen=True, slots=True)
class DeviceResources:
    """Detected CPU, memory, and runtime capability classification."""

    cpu_count: int
    memory_bytes: int | None
    memory_capacity_bytes: int | None
    tier: DeviceTier
    cpu_arch: str
    cpu_variant: str
    cpu_weak: bool
    physical_cpu_count: int | None = None

    @property
    def max_tts_voices(self) -> int | None:
        """Return the TTS voices to keep resident, or None for all configured voices."""
        return DEVICE_POLICIES[self.tier].max_tts_voices

    def ram_cache_limits(self) -> tuple[int, int, int]:
        """Return in-memory audio-cache entry, total-byte, and item-byte limits."""
        policy = DEVICE_POLICIES[self.tier]
        return (
            policy.max_ram_cache_entries,
            policy.max_ram_cache_bytes,
            min(policy.max_ram_cache_bytes, policy.max_ram_cache_item_bytes),
        )

    def disk_cache_limits(self) -> tuple[int, int, int, float]:
        """Return persistent audio-cache entry, byte, item-byte, and idle limits."""
        policy = DEVICE_POLICIES[self.tier]
        return (
            policy.max_disk_cache_entries,
            policy.max_disk_cache_bytes,
            policy.max_disk_cache_item_bytes,
            policy.cache_idle_seconds,
        )


def _host_available_memory_bytes() -> int | None:
    """Return currently available host RAM through psutil's cross-platform API."""
    try:
        memory_bytes = int(psutil.virtual_memory().available)
    except OSError, ValueError, NotImplementedError, psutil.Error:
        return None
    return memory_bytes if memory_bytes >= 0 else None


def _host_memory_capacity_bytes() -> int | None:
    """Return total host RAM through psutil's cross-platform system memory API."""
    try:
        memory_bytes = int(psutil.virtual_memory().total)
    except OSError, ValueError, NotImplementedError, psutil.Error:
        return None
    return memory_bytes if memory_bytes > 0 else None


def _read_memory_limit(path: Path) -> int | None:
    """Read a positive cgroup memory limit, ignoring unlimited sentinels."""
    try:
        raw_limit = path.read_text(encoding="ascii").strip()
        limit = int(raw_limit)
    except OSError, ValueError:
        return None
    return None if limit <= 0 or limit >= 1 << 60 else limit


def _read_memory_usage(path: Path) -> int | None:
    """Read current cgroup memory use, or return None when it is unavailable."""
    try:
        usage = int(path.read_text(encoding="ascii").strip())
    except OSError, ValueError:
        return None
    return usage if usage >= 0 else None


def _parse_proc_memory_paths(proc_cgroup: Path) -> tuple[list[str], list[str]]:
    """Extract cgroup v2 and v1 memory-controller paths from procfs."""
    v2_paths: list[str] = []
    v1_paths: list[str] = []
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return v2_paths, v1_paths
    for line in lines:
        parts = line.strip().split(":")
        if len(parts) != 3:
            continue
        _, controllers, raw_path = parts
        relative_path = raw_path.strip().lstrip("/")
        if not relative_path:
            if not controllers:
                v2_paths.append("")
            elif "memory" in controllers.split(","):
                v1_paths.append("")
            continue
        if not controllers:
            v2_paths.append(relative_path)
        elif "memory" in controllers.split(","):
            v1_paths.append(relative_path)
    return v2_paths, v1_paths


def _hierarchy_memory_available(
    root: Path,
    relative_paths: list[str],
    limit_filename: str,
    usage_filename: str,
) -> list[int]:
    """Calculate remaining memory under each cgroup limit in the process hierarchy."""
    available: list[int] = []
    for relative_path in relative_paths:
        current = root / relative_path
        while current.is_relative_to(root):
            limit = _read_memory_limit(current / limit_filename)
            usage = _read_memory_usage(current / usage_filename)
            if limit is not None and usage is not None:
                available.append(max(0, limit - usage))
            if current == root:
                break
            current = current.parent
    return available


def _hierarchy_memory_limits(root: Path, relative_paths: list[str], filename: str) -> list[int]:
    """Read finite memory limits from each process cgroup and its parents."""
    limits: list[int] = []
    for relative_path in relative_paths:
        current = root / relative_path
        while current.is_relative_to(root):
            if (limit := _read_memory_limit(current / filename)) is not None:
                limits.append(limit)
            if current == root:
                break
            current = current.parent
    return limits


def _linux_available_memory_bytes() -> list[int]:
    """Return remaining memory for active Linux cgroup v1 and v2 limits."""
    cgroup_root = Path("/sys/fs/cgroup")
    if not cgroup_root.is_dir():
        return []
    v2_paths, v1_paths = _parse_proc_memory_paths(Path("/proc/self/cgroup"))
    available = _hierarchy_memory_available(
        cgroup_root,
        v2_paths,
        "memory.max",
        "memory.current",
    )
    for mount in (cgroup_root / "memory", cgroup_root / "memory,memory"):
        if mount.is_dir():
            available.extend(
                _hierarchy_memory_available(
                    mount,
                    v1_paths,
                    "memory.limit_in_bytes",
                    "memory.usage_in_bytes",
                )
            )
    return available


def _linux_memory_capacity_bytes() -> list[int]:
    """Return finite cgroup v1 and v2 memory caps for the current process."""
    cgroup_root = Path("/sys/fs/cgroup")
    if not cgroup_root.is_dir():
        return []
    v2_paths, v1_paths = _parse_proc_memory_paths(Path("/proc/self/cgroup"))
    limits = _hierarchy_memory_limits(cgroup_root, v2_paths, "memory.max")
    for mount in (cgroup_root / "memory", cgroup_root / "memory,memory"):
        if mount.is_dir():
            limits.extend(_hierarchy_memory_limits(mount, v1_paths, "memory.limit_in_bytes"))
    return limits


def available_memory_bytes() -> int | None:
    """Return the minimum currently available host or container memory."""
    host_available = _host_available_memory_bytes()
    candidates = [host_available] if host_available is not None else []
    if sys.platform == "linux":
        candidates.extend(_linux_available_memory_bytes())
    return min(candidates, default=None)


def memory_capacity_bytes() -> int | None:
    """Return the minimum detectable host or container memory capacity."""
    host_capacity = _host_memory_capacity_bytes()
    candidates = [host_capacity] if host_capacity is not None else []
    if sys.platform == "linux":
        candidates.extend(_linux_memory_capacity_bytes())
    return min(candidates, default=None)


_EDGE_ZEROTTS_VARIANTS: frozenset[str] = frozenset(
    str(variant).lower() for variant in ZEROTTS_EDGE_VARIANTS
)
_UNKNOWN_CPU_VARIANTS: frozenset[str] = frozenset({"", "unknown"})
_WEAK_CPU_HIGH_THREAD_THRESHOLD = 4


def _system_reserve_bytes(device_memory_bytes: int | None) -> int:
    """Return extra available-RAM headroom for host jitter and eviction safety.

    Uses 10% of device memory (earlyoom's default available-memory threshold)
    capped at 1 GiB, adds the 100 MiB Linux hard-eviction baseline, and keeps a
    256 MiB floor on very small devices.
    """
    if device_memory_bytes is None or device_memory_bytes <= 0:
        return _SYSTEM_RESERVE_FLOOR_BYTES
    memory_mib = device_memory_bytes // _MIB
    percent_mib = (memory_mib * _SYSTEM_RESERVE_RATE_PERCENT + 50) // 100
    percent_bytes = min(percent_mib * _MIB, _SYSTEM_RESERVE_CAP_BYTES)
    return max(
        _SYSTEM_RESERVE_FLOOR_BYTES,
        percent_bytes + _SYSTEM_RESERVE_EVICTION_BYTES,
    )


class _MissingMemoryEstimateError(ValueError):
    """An engine pair has no measured service memory estimate."""


def _service_memory_components(
    tts_engine: str,
    voice_count: int,
    device_memory_bytes: int | None,
    ram_cache_bytes: int,
    *,
    stt_engine: str,
    tts_model: str | None,
) -> tuple[int, int, int, int]:
    """Break down required memory into service peak, RAM cache, reserve, and voices."""
    if voice_count < 1:
        raise ValueError("voice_count must be at least one")
    if ram_cache_bytes < 0:
        raise ValueError("ram_cache_bytes must not be negative")
    normalized_tts = tts_engine.strip().lower()
    normalized_stt = stt_engine.strip().lower()
    try:
        service_bytes = _SERVICE_MEMORY_ESTIMATES[(normalized_stt, normalized_tts)]
    except KeyError as err:
        raise _MissingMemoryEstimateError(
            f"Unsupported STT/TTS engine pair for memory estimate: "
            f"stt_engine={stt_engine!r}, tts_engine={tts_engine!r}"
        ) from err
    policy = DEVICE_POLICIES[_classify(device_memory_bytes)]
    resident_voice_count = voice_count
    if normalized_tts == TtsEngine.NGHITTS:
        # Weak/average tiers keep only 1/2 NghiTTS voices resident; stronger
        # devices with no cap load every configured voice eagerly.
        if policy.max_tts_voices is not None:
            resident_voice_count = min(voice_count, policy.max_tts_voices)
        service_bytes += (resident_voice_count - 1) * _NGHITTS_ADDITIONAL_VOICE_BYTES
    elif tts_model is not None:
        model = tts_model.strip().lower()
        if model in {"auto", "default"}:
            model = normalize_zerotts_model(model) or model
        if "q8" in Path(model).name:
            service_bytes += _ZEROTTS_Q8_ADDITIONAL_BYTES
    return (
        service_bytes,
        ram_cache_bytes,
        _system_reserve_bytes(device_memory_bytes),
        resident_voice_count,
    )


def minimum_startup_memory_bytes(
    tts_engine: str,
    voice_count: int,
    device_memory_bytes: int | None,
    ram_cache_bytes: int,
    *,
    stt_engine: str = SttEngine.ZIPFORMER,
    tts_model: str | None = None,
) -> int:
    """Return whole-service peak RSS, RAM cache, and system-reserve estimate.

    The per-engine estimate covers the complete process (STT and TTS residents,
    Python/ONNX/native runtime, and request-time peaks) for the selected startup
    configuration. NghiTTS voices are capped by the device tier's resident-voice
    policy, ZeroTTS Q8_0 models add their measured delta over Q4-Hybrid, and the
    memory tier's system reserve is included for crash-risk prediction.
    """
    service_bytes, ram_cache_bytes, system_reserve_bytes, _ = _service_memory_components(
        tts_engine,
        voice_count,
        device_memory_bytes,
        ram_cache_bytes,
        stt_engine=stt_engine,
        tts_model=tts_model,
    )
    return service_bytes + ram_cache_bytes + system_reserve_bytes


def _format_mebibytes(value: int | None) -> str:
    """Format a byte count as whole MiB, or ``unknown`` when unavailable."""
    return f"{value / _MIB:.0f}" if value is not None else "unknown"


def _is_weak_cpu(cpu_arch: str, cpu_variant: str) -> bool:
    """Return whether CPU capability is confirmed weak; unknown probes are not weak."""
    normalized_arch = cpu_arch.strip().lower()
    normalized_variant = cpu_variant.strip().lower()
    if normalized_variant in _UNKNOWN_CPU_VARIANTS:
        return False
    if normalized_arch in {"aarch64", "arm64"}:
        return normalized_variant != ZeroTtsVariant.ARM_DOTPROD.value
    if normalized_arch.startswith("arm"):
        return True
    return normalized_variant == ZeroTtsVariant.COMPAT.value


def _engine_cpu_risk_reason(tts_engine: str, cpu_variant: str) -> str | None:
    """Return a distinct warning reason for edge versus unknown ZeroTTS variants."""
    if tts_engine != TtsEngine.ZEROTTS:
        return None
    normalized_variant = cpu_variant.strip().lower()
    if normalized_variant in _EDGE_ZEROTTS_VARIANTS:
        return f"{tts_engine} on edge CPU variant {cpu_variant.strip()}"
    if normalized_variant in _UNKNOWN_CPU_VARIANTS:
        return f"{tts_engine} on unknown CPU variant"
    return None


def _engine_cpu_risk(tts_engine: str, cpu_variant: str) -> bool:
    """Return whether the selected TTS engine is likely slow on detected CPU."""
    return _engine_cpu_risk_reason(tts_engine, cpu_variant) is not None


def _thread_reduction_action(
    resources: DeviceResources,
    cpu_threads: int,
) -> str | None:
    """Suggest fewer threads only when CPU_THREADS exceeds physical cores on SMT CPUs."""
    physical_cpu_count = resources.physical_cpu_count
    if physical_cpu_count is None or physical_cpu_count < 1:
        return None
    if resources.cpu_count <= physical_cpu_count:
        return None
    if cpu_threads <= physical_cpu_count:
        return None
    return f"reduce CPU_THREADS (currently {cpu_threads}; try {physical_cpu_count})"


def warn_if_weak_device(
    resources: DeviceResources,
    tts_engine: str,
    voice_count: int,
    cpu_threads: int,
    ram_cache_bytes: int,
    *,
    stt_engine: str = "unknown",
    tts_model: str | None = None,
) -> None:
    """Warn early when hardware, memory headroom, or engine fit risks trouble."""
    estimate_stt_engine = (
        SttEngine.ZIPFORMER if stt_engine.strip().lower() == "unknown" else stt_engine
    )
    try:
        service_bytes, ram_cache_bytes, system_reserve_bytes, resident_voice_count = (
            _service_memory_components(
                tts_engine,
                voice_count,
                resources.memory_capacity_bytes,
                ram_cache_bytes,
                stt_engine=estimate_stt_engine,
                tts_model=tts_model,
            )
        )
    except _MissingMemoryEstimateError as err:
        _LOGGER.warning("Skipping startup resource estimate: %s", err)
        return
    required_bytes = service_bytes + ram_cache_bytes + system_reserve_bytes
    available_bytes = resources.memory_bytes
    if available_bytes is None:
        memory_unknown = True
        low_memory = False
        low_headroom = False
    else:
        memory_unknown = False
        low_memory = available_bytes < required_bytes
        low_headroom = _classify(available_bytes) == DeviceTier.WEAK
    memory_pressure = low_memory or low_headroom
    memory_capacity_unknown = resources.memory_capacity_bytes is None
    memory_tier_weak = resources.tier == DeviceTier.WEAK
    confirmed_low_total_memory = memory_tier_weak and not memory_capacity_unknown
    cpu_limited = resources.cpu_count <= 2
    engine_risk_reason = _engine_cpu_risk_reason(tts_engine, resources.cpu_variant)
    engine_risk = engine_risk_reason is not None
    weak_cpu_high_threads = resources.cpu_weak and cpu_threads > _WEAK_CPU_HIGH_THREAD_THRESHOLD
    if not (
        memory_capacity_unknown
        or memory_tier_weak
        or memory_pressure
        or memory_unknown
        or cpu_limited
        or engine_risk
        or weak_cpu_high_threads
    ):
        return

    reasons: list[str] = []
    if resources.cpu_weak:
        reasons.append("weak CPU")
    if cpu_limited:
        reasons.append("2 or fewer available CPUs")
    if memory_capacity_unknown:
        reasons.append("total RAM unknown")
    elif memory_tier_weak:
        reasons.append("low total memory")
    if memory_unknown:
        reasons.append("available RAM unknown")
    elif low_memory:
        reasons.append("low available RAM")
    elif low_headroom:
        reasons.append("low memory headroom")
    if engine_risk_reason is not None:
        reasons.append(engine_risk_reason)
    if weak_cpu_high_threads:
        reasons.append(f"high CPU_THREADS={cpu_threads} on weak CPU")

    critical_risk = (
        confirmed_low_total_memory
        or low_memory
        or weak_cpu_high_threads
        or (engine_risk and (resources.cpu_weak or cpu_limited))
    )
    risk_sentences: list[str] = []
    if critical_risk:
        risk_sentences.append(
            "Heavy inference may run slower than real time or exhaust memory; the process or "
            "device may freeze or be killed without a Python traceback."
        )
    elif resources.cpu_weak or cpu_limited or engine_risk:
        risk_sentences.append("Inference may run slower than real time on this hardware or engine.")
    if low_headroom and not critical_risk:
        risk_sentences.append(
            "Available memory headroom is low; heavy inference may exhaust memory or "
            "cause swapping."
        )
    if memory_capacity_unknown:
        risk_sentences.append(
            "Total RAM could not be determined; memory limits use conservative defaults."
        )
    if memory_unknown:
        risk_sentences.append(
            "Available RAM could not be determined, so startup memory headroom is unknown."
        )
    risk = " ".join(risk_sentences)

    actions: list[str] = []
    cpu_pressure = resources.cpu_weak or cpu_limited or engine_risk
    if cpu_pressure and (reduction_action := _thread_reduction_action(resources, cpu_threads)):
        actions.append(reduction_action)
    if confirmed_low_total_memory or memory_pressure:
        actions.append("reduce voice/cache/audio load or free memory")
    if memory_unknown:
        actions.append("verify available memory")
    if engine_risk:
        actions.append("use a lighter TTS engine/model")
    if critical_risk:
        actions.append("move the service to stronger hardware if problems persist")
    if not actions:
        actions.append("monitor inference latency and memory use")
    guidance = "; ".join(actions)

    weak_hardware = confirmed_low_total_memory or low_memory or cpu_limited or resources.cpu_weak
    if weak_hardware:
        prefix = "Weak hardware detected"
    elif low_headroom:
        prefix = "Low memory headroom detected"
    elif memory_capacity_unknown or memory_unknown:
        prefix = "Memory information unavailable"
    else:
        prefix = "Engine/CPU compatibility warning"
    _LOGGER.warning(
        "%s (%s): memory_tier=%s cpu_count=%d physical_cpu_count=%s cpu_arch=%s "
        "cpu_variant=%s cpu_weak=%s cpu_threads=%d available_memory_mb=%s "
        "memory_capacity_mb=%s stt_engine=%s tts_engine=%s tts_model=%s voices=%d "
        "estimated_service_mb=%.0f ram_cache_max_mb=%.0f system_reserve_mb=%.0f "
        "required_available_mb=%.0f. %s %s",
        prefix,
        ", ".join(reasons),
        resources.tier,
        resources.cpu_count,
        resources.physical_cpu_count if resources.physical_cpu_count is not None else "unknown",
        resources.cpu_arch or "unknown",
        resources.cpu_variant or "unknown",
        resources.cpu_weak,
        cpu_threads,
        _format_mebibytes(available_bytes),
        _format_mebibytes(resources.memory_capacity_bytes),
        stt_engine,
        tts_engine,
        tts_model or "default",
        resident_voice_count,
        service_bytes / _MIB,
        ram_cache_bytes / _MIB,
        system_reserve_bytes / _MIB,
        required_bytes / _MIB,
        risk,
        guidance,
    )


def _classify(memory_bytes: int | None) -> DeviceTier:
    """Classify memory capacity, treating unavailable measurements conservatively."""
    if memory_bytes is None:
        return DeviceTier.WEAK
    for tier in (DeviceTier.WEAK, DeviceTier.AVERAGE):
        memory_below_bytes = DEVICE_POLICIES[tier].memory_below_bytes
        if memory_below_bytes is not None and memory_bytes <= memory_below_bytes:
            return tier
    return DeviceTier.STRONG


def detect_device_resources() -> DeviceResources:
    """Inspect process-visible CPU and RAM and log the resulting resource tier."""
    cpu_count = available_cpu_count()
    physical_cpu_count = available_physical_cpu_count()
    memory_bytes = available_memory_bytes()
    capacity_bytes = memory_capacity_bytes()
    cpu_arch = platform.machine().strip().lower()
    cpu_flags = get_host_cpu_flags()
    cpu_variant = str(detect_cpu_variant(cpu_flags)) if cpu_flags else "unknown"
    cpu_weak = _is_weak_cpu(cpu_arch, cpu_variant)
    tier = _classify(capacity_bytes)
    _LOGGER.info(
        "Detected device resources: memory_tier=%s cpu_count=%d physical_cpu_count=%s "
        "cpu_arch=%s cpu_variant=%s cpu_weak=%s available_memory_mb=%s "
        "memory_capacity_mb=%s",
        tier,
        cpu_count,
        physical_cpu_count if physical_cpu_count is not None else "unknown",
        cpu_arch or "unknown",
        cpu_variant or "unknown",
        cpu_weak,
        _format_mebibytes(memory_bytes),
        _format_mebibytes(capacity_bytes),
    )
    return DeviceResources(
        cpu_count,
        memory_bytes,
        capacity_bytes,
        tier,
        cpu_arch,
        cpu_variant,
        cpu_weak,
        physical_cpu_count,
    )
