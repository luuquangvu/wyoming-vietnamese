"""Tests for container-aware resource detection and TTS scaling policy."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from wyoming_vietnamese import resources
from wyoming_vietnamese.resources import DeviceResources, DeviceTier


@pytest.mark.parametrize(
    ("memory_bytes", "expected"),
    [
        (1024**3, DeviceTier.WEAK),
        (2 * 1024**3, DeviceTier.WEAK),
        (4 * 1024**3, DeviceTier.AVERAGE),
        (6 * 1024**3, DeviceTier.AVERAGE),
        (8 * 1024**3, DeviceTier.STRONG),
        (16 * 1024**3, DeviceTier.STRONG),
        (None, DeviceTier.WEAK),
    ],
)
def test_classify_memory_tier(memory_bytes: int | None, expected: DeviceTier) -> None:
    """Classify memory tiers independently of CPU capacity."""
    assert resources._classify(memory_bytes) is expected


@pytest.mark.parametrize(
    ("memory_mib", "expected_mib"),
    [
        (512, 256),
        (1_024, 256),
        (2_048, 305),
        (2_918, 392),
        (4_096, 510),
        (6_144, 714),
        (8_192, 919),
        (16_384, 1_124),
        (32_768, 1_124),
    ],
)
def test_system_reserve_scales_with_percentage_floor_and_cap(
    memory_mib: int,
    expected_mib: int,
) -> None:
    """Scale reserve as 10% of RAM plus 100 MiB eviction floor, capped and floored."""
    assert resources._system_reserve_bytes(memory_mib * 1024**2) == expected_mib * 1024**2
    assert resources._system_reserve_bytes(None) == 256 * 1024**2
    assert resources._system_reserve_bytes(0) == 256 * 1024**2


def test_read_memory_limit_ignores_invalid_and_unlimited_values(tmp_path: Path) -> None:
    """Read finite positive cgroup memory limits and ignore invalid sentinels."""
    limit_path = tmp_path / "memory.limit"
    assert resources._read_memory_limit(limit_path) is None
    for content in ("max", "0", "-1", str(1 << 60), "invalid"):
        limit_path.write_text(content, encoding="ascii")
        assert resources._read_memory_limit(limit_path) is None
    limit_path.write_text(str(512 * 1024**2), encoding="ascii")
    assert resources._read_memory_limit(limit_path) == 512 * 1024**2
    limit_path.write_text(" 1048576\n", encoding="ascii")
    assert resources._read_memory_limit(limit_path) == 1048576


def test_available_memory_uses_smallest_host_or_cgroup_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Account for other processes and cgroup usage when measuring available RAM."""
    monkeypatch.setattr(resources, "_host_available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(resources, "_linux_available_memory_bytes", lambda: [2 * 1024**3])
    assert resources.available_memory_bytes() == 2 * 1024**3

    monkeypatch.setattr(resources.sys, "platform", "darwin")
    assert resources.available_memory_bytes() == 8 * 1024**3
    monkeypatch.setattr(resources, "_host_available_memory_bytes", lambda: None)
    assert resources.available_memory_bytes() is None


def test_parse_proc_memory_paths(tmp_path: Path) -> None:
    """Parse memory controller paths from both cgroup versions."""
    proc_cgroup = tmp_path / "cgroup"
    proc_cgroup.write_text(
        "0::/docker/container\n"
        "1:cpu,cpuacct:/cpu/container\n"
        "2:memory:/memory/container\n"
        "malformed\n",
        encoding="utf-8",
    )
    assert resources._parse_proc_memory_paths(proc_cgroup) == (
        ["docker/container"],
        ["memory/container"],
    )


def test_hierarchy_memory_available_uses_leaf_and_parent(tmp_path: Path) -> None:
    """Find remaining memory under the leaf and its parent cgroup limits."""
    root = tmp_path / "cgroup"
    child = root / "parent" / "child"
    child.mkdir(parents=True)
    (root / "memory.max").write_text("max", encoding="ascii")
    (root / "parent" / "memory.max").write_text(str(4 * 1024**3), encoding="ascii")
    (root / "parent" / "memory.current").write_text(str(1 * 1024**3), encoding="ascii")
    (child / "memory.max").write_text(str(2 * 1024**3), encoding="ascii")
    (child / "memory.current").write_text(str(512 * 1024**2), encoding="ascii")
    assert resources._hierarchy_memory_available(
        root,
        ["parent/child"],
        "memory.max",
        "memory.current",
    ) == [
        2 * 1024**3 - 512 * 1024**2,
        4 * 1024**3 - 1 * 1024**3,
    ]


def test_linux_memory_available_checks_cgroup_v2_and_v1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Inspect process leaf paths for both cgroup layouts."""
    root = tmp_path / "cgroup"
    (root / "tenant").mkdir(parents=True)
    (root / "tenant" / "memory.max").write_text(str(3 * 1024**3), encoding="ascii")
    (root / "tenant" / "memory.current").write_text(str(1 * 1024**3), encoding="ascii")
    v1_root = root / "memory"
    (v1_root / "tenant").mkdir(parents=True)
    (v1_root / "tenant" / "memory.limit_in_bytes").write_text(str(2 * 1024**3), encoding="ascii")
    (v1_root / "tenant" / "memory.usage_in_bytes").write_text(str(512 * 1024**2), encoding="ascii")
    proc_cgroup = tmp_path / "proc-cgroup"
    proc_cgroup.write_text("0::/tenant\n1:memory:/tenant\n", encoding="utf-8")
    original_path = Path

    def mapped_path(*parts: str) -> Path:
        if parts == ("/sys/fs/cgroup",):
            return root
        if parts == ("/proc/self/cgroup",):
            return proc_cgroup
        return original_path(*parts)

    monkeypatch.setattr(resources, "Path", mapped_path)
    assert resources._linux_available_memory_bytes() == [
        2 * 1024**3,
        2 * 1024**3 - 512 * 1024**2,
    ]
    assert resources._linux_memory_capacity_bytes() == [3 * 1024**3, 2 * 1024**3]


def test_host_available_memory_uses_psutil_on_any_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read currently available host RAM through psutil on any platform."""
    monkeypatch.setattr(
        resources.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=40_960),
    )
    monkeypatch.setattr(resources.sys, "platform", "unknown")
    assert resources._host_available_memory_bytes() == 40_960


def test_host_available_memory_handles_probe_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return an unknown value when psutil cannot inspect available host RAM."""

    def fail_probe() -> SimpleNamespace:
        raise OSError("memory probe failed")

    monkeypatch.setattr(resources.psutil, "virtual_memory", fail_probe)
    assert resources._host_available_memory_bytes() is None


def test_device_resource_policy_scales_voice_and_cache_limits() -> None:
    """Scale voice warmup by device tier and cache limits by memory tier."""
    weak = DeviceResources(2, 1024**3, 1024**3, DeviceTier.WEAK, "x86_64", "sse4", False)
    average = DeviceResources(
        4, 3 * 1024**3, 4 * 1024**3, DeviceTier.AVERAGE, "x86_64", "sse4", False
    )
    strong = DeviceResources(
        8, 8 * 1024**3, 16 * 1024**3, DeviceTier.STRONG, "x86_64", "avx2", False
    )

    assert weak.max_tts_voices == 1
    assert weak.ram_cache_limits() == (64, 16 * 1024**2, 2 * 1024**2)
    assert weak.disk_cache_limits() == (256, 128 * 1024**2, 8 * 1024**2, 2_592_000.0)
    assert average.max_tts_voices == 2
    assert average.ram_cache_limits() == (256, 64 * 1024**2, 8 * 1024**2)
    assert average.disk_cache_limits() == (1_024, 256 * 1024**2, 8 * 1024**2, 2_592_000.0)
    assert strong.max_tts_voices is None
    assert strong.ram_cache_limits() == (2_048, 512 * 1024**2, 8 * 1024**2)
    assert strong.disk_cache_limits() == (2_048, 512 * 1024**2, 8 * 1024**2, 2_592_000.0)


@pytest.mark.parametrize(
    (
        "stt_engine",
        "tts_engine",
        "voice_count",
        "tts_model",
        "device_memory_gib",
        "ram_cache_mib",
        "expected_mib",
    ),
    [
        ("zipformer", "nghitts", 1, None, 16, 64, 1_508),
        ("gipformer", "nghitts", 1, None, 16, 64, 1_556),
        ("tinyasr", "nghitts", 1, None, 16, 64, 1_524),
        ("zipformer", "nghitts", 2, None, 16, 0, 1_540),
        ("zipformer", "nghitts", 5, None, 1, 16, 592),
        ("zipformer", "nghitts", 5, None, 4, 64, 990),
        ("zipformer", "nghitts", 5, None, 16, 512, 2_340),
        ("zipformer", "zerotts", 1, None, 16, 64, 1_860),
        ("gipformer", "zerotts", 1, None, 4, 64, 1_294),
        ("tinyasr", "zerotts", 1, None, 4, 64, 1_230),
        ("zipformer", "zerotts", 1, "zerotts-q8_0.gguf", 16, 64, 1_940),
        ("gipformer", "zerotts", 1, "zerotts-q8_0.gguf", 1, 0, 1_056),
        ("zipformer", "zerotts", 8, None, 16, 512, 2_308),
    ],
)
def test_minimum_startup_memory_estimates_whole_service_by_startup_config(
    stt_engine: str,
    tts_engine: str,
    voice_count: int,
    tts_model: str | None,
    device_memory_gib: int,
    ram_cache_mib: int,
    expected_mib: int,
) -> None:
    """Estimate service peak, resident-voice cap, RAM cache, and system reserve."""
    assert (
        resources.minimum_startup_memory_bytes(
            tts_engine,
            voice_count,
            device_memory_gib * 1024**3,
            ram_cache_mib * 1024**2,
            stt_engine=stt_engine,
            tts_model=tts_model,
        )
        == expected_mib * 1024**2
    )


@pytest.mark.parametrize(("variant", "service_mib"), [("avx2", 752), ("compat", 672)])
def test_automatic_model_memory(
    monkeypatch: pytest.MonkeyPatch, variant: str, service_mib: int
) -> None:
    """Use the same CPU-dependent model as the download when calibration is bypassed."""
    monkeypatch.setattr("wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: variant)
    for selector in ("auto", "default"):
        required = resources.minimum_startup_memory_bytes(
            "zerotts", 1, 1024**3, 0, tts_model=selector
        )
        assert required == (service_mib + 256) * 1024**2


def test_missing_estimate_is_advisory(caplog: pytest.LogCaptureFixture) -> None:
    """An unmeasured pair must not abort startup."""
    device = DeviceResources(4, None, None, DeviceTier.WEAK, "arm64", "compat", True)
    resources.warn_if_weak_device(device, "nghitts", 1, 4, 0, stt_engine="new-stt")
    assert "Unsupported STT/TTS engine pair" in caplog.text


def test_minimum_startup_memory_rejects_unknown_engine_pair() -> None:
    """Reject unsupported STT/TTS configurations instead of reporting a generic estimate."""
    with pytest.raises(ValueError, match="Unsupported STT/TTS engine pair"):
        resources.minimum_startup_memory_bytes(
            "unknown-tts",
            1,
            16 * 1024**3,
            0,
            stt_engine="zipformer",
        )
    with pytest.raises(ValueError, match="Unsupported STT/TTS engine pair"):
        resources.minimum_startup_memory_bytes(
            "nghitts",
            1,
            16 * 1024**3,
            0,
            stt_engine="unknown-stt",
        )


@pytest.mark.parametrize(
    ("cpu_arch", "cpu_variant", "expected"),
    [
        ("aarch64", "compat", True),
        ("arm64", "compat", True),
        (" AARCH64 ", " COMPAT ", True),
        ("aarch64", "arm_dotprod", False),
        ("armv7l", "compat", True),
        ("x86_64", "sse4", False),
        ("x86_64", "avx2", False),
        ("x86_64", "compat", True),
        ("x86_64", "unknown", False),
        ("x86_64", "", False),
        ("aarch64", "unknown", False),
    ],
)
def test_is_weak_cpu(
    cpu_arch: str,
    cpu_variant: str,
    expected: bool,
) -> None:
    """Classify confirmed weak ISA capabilities while leaving unknown probes unclassified."""
    assert resources._is_weak_cpu(cpu_arch, cpu_variant) is expected


@pytest.mark.parametrize(
    ("tts_engine", "cpu_variant", "expected"),
    [
        ("zerotts", "compat", True),
        ("zerotts", " SSE4 ", True),
        ("zerotts", "avx", True),
        ("zerotts", "unknown", True),
        ("zerotts", "", True),
        ("zerotts", "avx2", False),
        ("zerotts", "arm_dotprod", False),
        ("nghitts", "compat", False),
    ],
)
def test_engine_cpu_risk(
    tts_engine: str,
    cpu_variant: str,
    expected: bool,
) -> None:
    """Flag ZeroTTS on edge/unknown CPU variants without penalizing NghiTTS."""
    assert resources._engine_cpu_risk(tts_engine, cpu_variant) is expected


@pytest.mark.parametrize(
    ("tts_engine", "cpu_variant", "expected"),
    [
        ("zerotts", "compat", "zerotts on edge CPU variant compat"),
        ("zerotts", "sse4", "zerotts on edge CPU variant sse4"),
        ("zerotts", "avx", "zerotts on edge CPU variant avx"),
        ("zerotts", "unknown", "zerotts on unknown CPU variant"),
        ("zerotts", "", "zerotts on unknown CPU variant"),
        ("zerotts", "avx2", None),
        ("zerotts", "arm_dotprod", None),
        ("nghitts", "sse4", None),
    ],
)
def test_engine_cpu_risk_reason_separates_edge_and_unknown_variants(
    tts_engine: str,
    cpu_variant: str,
    expected: str | None,
) -> None:
    """Describe edge and unknown CPU variant risks distinctly."""
    assert resources._engine_cpu_risk_reason(tts_engine, cpu_variant) == expected


@pytest.mark.parametrize(
    ("cpu_count", "physical_cpu_count", "cpu_threads", "expected"),
    [
        (4, 2, 4, "reduce CPU_THREADS (currently 4; try 2)"),
        (8, 4, 8, "reduce CPU_THREADS (currently 8; try 4)"),
        (4, 4, 4, None),
        (4, 2, 2, None),
        (4, None, 4, None),
        (4, 0, 4, None),
    ],
)
def test_thread_reduction_action_only_targets_smt_oversubscription(
    cpu_count: int,
    physical_cpu_count: int | None,
    cpu_threads: int,
    expected: str | None,
) -> None:
    """Suggest lowering threads only when virtual SMT threads exceed physical cores."""
    device = DeviceResources(
        cpu_count,
        8 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "sse4",
        False,
        physical_cpu_count,
    )
    assert resources._thread_reduction_action(device, cpu_threads) == expected


def test_four_core_device_with_sixteen_gib_ram_uses_strong_policy() -> None:
    """CPU count does not lower resident voice or cache capacity when RAM is ample."""
    device = DeviceResources(
        4, 16 * 1024**3, 16 * 1024**3, DeviceTier.STRONG, "x86_64", "sse4", False
    )

    assert device.max_tts_voices is None
    assert device.ram_cache_limits() == (2_048, 512 * 1024**2, 8 * 1024**2)
    assert device.disk_cache_limits() == (2_048, 512 * 1024**2, 8 * 1024**2, 2_592_000.0)


def test_detect_device_resources_logs_profile(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Combine CPU and memory probes and report their resource classification."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: 4)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(resources.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: {"avx2"})
    monkeypatch.setattr(resources, "detect_cpu_variant", lambda _flags: "avx2")
    with caplog.at_level("INFO", logger=resources.__name__):
        detected = resources.detect_device_resources()
    assert detected == DeviceResources(
        8,
        8 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
        4,
    )
    assert "tier=strong" in caplog.text
    assert "memory_tier=strong" in caplog.text
    assert "cpu_count=8" in caplog.text
    assert "physical_cpu_count=4" in caplog.text
    assert "cpu_arch=x86_64" in caplog.text
    assert "cpu_variant=avx2" in caplog.text
    assert "cpu_weak=False" in caplog.text


def test_detect_device_resources_logs_unknown_physical_core_count(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Report unknown physical core count without breaking resource logging."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: None)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(resources.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: {"avx2"})
    monkeypatch.setattr(resources, "detect_cpu_variant", lambda _flags: "avx2")
    with caplog.at_level("INFO", logger=resources.__name__):
        detected = resources.detect_device_resources()
    assert detected.physical_cpu_count is None
    assert "Detected device resources:" in caplog.text
    assert "cpu_count=8" in caplog.text
    assert "physical_cpu_count=unknown" in caplog.text


def test_detect_device_resources_marks_weak_arm_as_weak(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Detect an Amlogic S912-like AArch64 host without DotProd as weak CPU."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda **_kwargs: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 1180 * 1024**2)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 2918 * 1024**2)
    monkeypatch.setattr(resources.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: {"asimd"})
    monkeypatch.setattr(resources, "detect_cpu_variant", lambda _flags: "compat")
    with caplog.at_level("INFO", logger=resources.__name__):
        detected = resources.detect_device_resources()
    assert detected.tier is DeviceTier.AVERAGE
    assert detected.cpu_weak is True
    assert detected.cpu_arch == "aarch64"
    assert detected.cpu_variant == "compat"
    assert "memory_tier=average" in caplog.text
    assert "cpu_weak=True" in caplog.text


def test_detect_device_resources_keeps_capacity_tier_when_available_memory_is_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep persistent cache/voice policy stable even under transient memory pressure."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda **_kwargs: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 1024**3)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(resources.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: {"avx2"})
    monkeypatch.setattr(resources, "detect_cpu_variant", lambda _flags: "avx2")
    detected = resources.detect_device_resources()
    assert detected.tier is DeviceTier.STRONG
    assert detected.cpu_weak is False


def test_detect_device_resources_without_available_memory_keeps_capacity_tier(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fall back to capacity tier and log unknown when available RAM is unreadable."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda **_kwargs: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: None)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 4 * 1024**3)
    monkeypatch.setattr(resources.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: {"sse4_1", "sse4_2", "popcnt"})
    monkeypatch.setattr(resources, "detect_cpu_variant", lambda _flags: "sse4")
    with caplog.at_level("INFO", logger=resources.__name__):
        detected = resources.detect_device_resources()
    assert detected.tier is DeviceTier.AVERAGE
    assert detected.memory_bytes is None
    assert "available_memory_mb=unknown" in caplog.text


def test_detect_device_resources_treats_unavailable_cpu_flags_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Do not mark a Windows or FreeBSD host as weak when CPU flags cannot be probed."""
    monkeypatch.setattr(resources, "available_cpu_count", lambda **_kwargs: 8)
    monkeypatch.setattr(resources, "available_physical_cpu_count", lambda: 8)
    monkeypatch.setattr(resources, "available_memory_bytes", lambda: 8 * 1024**3)
    monkeypatch.setattr(resources, "memory_capacity_bytes", lambda: 16 * 1024**3)
    monkeypatch.setattr(resources.platform, "machine", lambda: "amd64")
    monkeypatch.setattr(resources, "get_host_cpu_flags", lambda: set())
    monkeypatch.setattr(
        resources,
        "detect_cpu_variant",
        lambda *_args, **_kwargs: pytest.fail("variant should not be probed without CPU flags"),
    )
    with caplog.at_level("INFO", logger=resources.__name__):
        detected = resources.detect_device_resources()
    assert detected == DeviceResources(
        8,
        8 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "amd64",
        "unknown",
        False,
        8,
    )
    assert "cpu_variant=unknown" in caplog.text
    assert "cpu_weak=False" in caplog.text


def test_warn_if_weak_device_skips_strong_hardware(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stay quiet when CPU capability, RAM capacity, and free memory are adequate."""
    device = DeviceResources(
        8,
        8 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 8, 64 * 1024**2)
    assert "Weak hardware detected" not in caplog.text
    assert "Engine/CPU compatibility warning" not in caplog.text


def test_warn_if_weak_device_skips_documented_pi4_default_config(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Avoid a crash warning for Pi 4 with ample RAM and the documented light engine."""
    device = DeviceResources(
        4,
        3584 * 1024**2,
        4 * 1024**3,
        DeviceTier.AVERAGE,
        "arm64",
        "compat",
        True,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "nghitts",
            1,
            4,
            64 * 1024**2,
            stt_engine="zipformer",
        )
    assert not caplog.records


def test_warn_if_weak_device_reports_s912_weak_arm_and_guidance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn before model loading when an S912-like weak device risks silent crashes."""
    device = DeviceResources(
        8,
        1180 * 1024**2,
        2918 * 1024**2,
        DeviceTier.AVERAGE,
        "aarch64",
        "compat",
        True,
        8,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "nghitts",
            1,
            8,
            64 * 1024**2,
            stt_engine="zipformer",
        )
    assert (
        "Weak hardware detected (weak CPU, low memory headroom, "
        "high CPU_THREADS=8 on weak CPU)" in caplog.text
    )
    assert "memory_tier=average" in caplog.text
    assert "cpu_arch=aarch64" in caplog.text
    assert "cpu_variant=compat" in caplog.text
    assert "physical_cpu_count=8" in caplog.text
    assert "cpu_threads=8" in caplog.text
    assert "stt_engine=zipformer" in caplog.text
    assert "tts_engine=nghitts" in caplog.text
    assert "tts_model=default" in caplog.text
    assert "estimated_service_mb=320" in caplog.text
    assert "ram_cache_max_mb=64" in caplog.text
    assert "system_reserve_mb=392" in caplog.text
    assert "required_available_mb=776" in caplog.text
    assert "estimated_tts_minimum_mb" not in caplog.text
    assert "without a Python traceback" in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "move the service to stronger hardware if problems persist" in caplog.text


def test_warn_if_weak_device_reports_low_available_memory_without_thread_advice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn on low memory without blaming threads on a strong CPU."""
    device = DeviceResources(
        8,
        320 * 1024**2,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 8, 64 * 1024**2)
    assert "Weak hardware detected (low available RAM)" in caplog.text
    assert "stt_engine=unknown" in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "reduce voice/cache/audio load or free memory" in caplog.text
    assert "without a Python traceback" in caplog.text


def test_warn_if_weak_device_reports_estimate_for_configured_pair_and_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Report the estimate for the active STT/TTS pair and ZeroTTS model variant."""
    device = DeviceResources(
        8,
        1024**2,
        2918 * 1024**2,
        DeviceTier.AVERAGE,
        "aarch64",
        "compat",
        True,
        8,
    )
    for tts_engine, tts_model, service_mib, required_mib in (
        ("zerotts", "zerotts-q4-hybrid.gguf", 672, 1_128),
        ("zerotts", "zerotts-q8_0.gguf", 752, 1_208),
    ):
        caplog.clear()
        with caplog.at_level("WARNING", logger=resources.__name__):
            resources.warn_if_weak_device(
                device,
                tts_engine,
                1,
                4,
                64 * 1024**2,
                stt_engine="zipformer",
                tts_model=tts_model,
            )
        assert f"tts_model={tts_model}" in caplog.text
        assert f"estimated_service_mb={service_mib}" in caplog.text
        assert "system_reserve_mb=392" in caplog.text
        assert f"required_available_mb={required_mib}" in caplog.text


def test_warn_if_weak_device_applies_nghitts_resident_voice_cap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cap NghiTTS resident-voice memory to the average-tier limit of two voices."""
    device = DeviceResources(
        8,
        700 * 1024**2,
        4 * 1024**3,
        DeviceTier.AVERAGE,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "nghitts",
            5,
            8,
            64 * 1024**2,
            stt_engine="zipformer",
        )
    assert "voices=2" in caplog.text
    assert "estimated_service_mb=416" in caplog.text
    assert "ram_cache_max_mb=64" in caplog.text
    assert "system_reserve_mb=510" in caplog.text
    assert "required_available_mb=990" in caplog.text
    assert "Weak hardware detected (low available RAM)" in caplog.text


def test_warn_if_weak_device_predicts_crash_below_service_and_system_reserve(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Predict OOM risk when available RAM covers service RSS but not system reserve."""
    device = DeviceResources(
        8,
        700 * 1024**2,
        2918 * 1024**2,
        DeviceTier.AVERAGE,
        "aarch64",
        "compat",
        True,
        8,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "nghitts",
            1,
            8,
            64 * 1024**2,
            stt_engine="zipformer",
        )
    assert "estimated_service_mb=320" in caplog.text
    assert "system_reserve_mb=392" in caplog.text
    assert "required_available_mb=776" in caplog.text
    assert "Weak hardware detected (weak CPU, low available RAM" in caplog.text
    assert "without a Python traceback" in caplog.text


def test_warn_if_weak_device_reports_unknown_memory_separately(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Describe unknown available RAM accurately instead of reporting low memory."""
    device = DeviceResources(
        8,
        None,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 4, 64 * 1024**2)
    assert "Memory information unavailable (available RAM unknown)" in caplog.text
    assert "Weak hardware detected" not in caplog.text
    assert "low available RAM" not in caplog.text
    assert "available_memory_mb=unknown" in caplog.text
    assert "Available RAM could not be determined" in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "verify available memory" in caplog.text


def test_warn_if_weak_device_reports_zero_tts_engine_cpu_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn when ZeroTTS selects an edge CPU variant even on a RAM-rich host."""
    device = DeviceResources(
        4,
        9 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "sse4",
        False,
        2,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "zerotts",
            2,
            4,
            64 * 1024**2,
            stt_engine="gipformer",
        )
    assert "Engine/CPU compatibility warning (zerotts on edge CPU variant sse4)" in caplog.text
    assert "Inference may run slower than real time" in caplog.text
    assert "without a Python traceback" not in caplog.text
    assert "physical_cpu_count=2" in caplog.text
    assert "reduce CPU_THREADS (currently 4; try 2)" in caplog.text
    assert "use a lighter TTS engine/model" in caplog.text


def test_warn_if_weak_device_skips_thread_reduction_without_smt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Avoid advising fewer threads when CPU_THREADS already matches physical cores."""
    device = DeviceResources(
        4,
        9 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "sse4",
        False,
        4,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "zerotts",
            2,
            4,
            64 * 1024**2,
            stt_engine="gipformer",
        )
    assert "Engine/CPU compatibility warning (zerotts on edge CPU variant sse4)" in caplog.text
    assert "physical_cpu_count=4" in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "use a lighter TTS engine/model" in caplog.text


def test_warn_if_weak_device_uses_physical_core_target_on_smt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cap thread guidance to physical cores rather than a fixed low thread count."""
    device = DeviceResources(
        8,
        9 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "sse4",
        False,
        4,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "zerotts",
            2,
            8,
            64 * 1024**2,
            stt_engine="gipformer",
        )
    assert "reduce CPU_THREADS (currently 8; try 4)" in caplog.text


def test_warn_if_weak_device_reports_unknown_cpu_variant_separately(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Describe unknown variants separately while retaining SMT thread guidance."""
    device = DeviceResources(
        8,
        9 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "unknown",
        False,
        4,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(
            device,
            "zerotts",
            2,
            8,
            64 * 1024**2,
            stt_engine="gipformer",
        )
    assert "Engine/CPU compatibility warning (zerotts on unknown CPU variant)" in caplog.text
    assert "edge CPU variant" not in caplog.text
    assert "reduce CPU_THREADS (currently 8; try 4)" in caplog.text
    assert "use a lighter TTS engine/model" in caplog.text


def test_warn_if_weak_device_reports_low_total_memory_with_cache_disabled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Handle a weak-memory host without cache and with already-low threads."""
    device = DeviceResources(
        4,
        1536 * 1024**2,
        1536 * 1024**2,
        DeviceTier.WEAK,
        "x86_64",
        "sse4",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 2, 0)
    assert "Weak hardware detected (low total memory, low memory headroom)" in caplog.text
    assert "ram_cache_max_mb=0" in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "reduce voice/cache/audio load or free memory" in caplog.text
    assert "without a Python traceback" in caplog.text


def test_warn_if_weak_device_reports_low_memory_headroom_on_strong_host(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn about tight headroom without claiming the hardware itself is weak."""
    device = DeviceResources(
        8,
        1900 * 1024**2,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 8, 64 * 1024**2)
    assert "Low memory headroom detected (low memory headroom)" in caplog.text
    assert "Weak hardware detected" not in caplog.text
    assert "without a Python traceback" not in caplog.text
    assert "move the service to stronger hardware" not in caplog.text
    assert "reduce CPU_THREADS" not in caplog.text
    assert "reduce voice/cache/audio load or free memory" in caplog.text


def test_warn_if_weak_device_reports_limited_cpu_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn when only two CPUs are available even without weak ISA flags."""
    device = DeviceResources(
        2,
        8 * 1024**3,
        16 * 1024**3,
        DeviceTier.STRONG,
        "x86_64",
        "avx2",
        False,
    )
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 2, 64 * 1024**2)
    assert "Weak hardware detected (2 or fewer available CPUs)" in caplog.text
    assert "Inference may run slower than real time" in caplog.text
    assert "monitor inference latency and memory use" in caplog.text


def test_warn_if_weak_device_handles_unknown_metadata(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Warn with unknown markers when CPU architecture and memory cannot be read."""
    device = DeviceResources(4, None, None, DeviceTier.WEAK, "", "unknown", False)
    with caplog.at_level("WARNING", logger=resources.__name__):
        resources.warn_if_weak_device(device, "nghitts", 1, 4, 0)
    assert (
        "Memory information unavailable (total RAM unknown, available RAM unknown)" in caplog.text
    )
    assert "Weak hardware detected" not in caplog.text
    assert "low total memory" not in caplog.text
    assert "without a Python traceback" not in caplog.text
    assert "cpu_arch=unknown" in caplog.text
    assert "cpu_variant=unknown" in caplog.text
    assert "available_memory_mb=unknown" in caplog.text
    assert "memory_capacity_mb=unknown" in caplog.text
