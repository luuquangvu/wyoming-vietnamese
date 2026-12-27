"""Tests for one-time ZeroTTS preset selection."""

import asyncio
import logging
import multiprocessing
import os
import signal
import socket
import subprocess
import threading
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from wyoming_vietnamese import zerotts_preset as presets
from wyoming_vietnamese.__main__ import _start_tts
from wyoming_vietnamese.config import ServerConfig
from wyoming_vietnamese.const import ZeroTtsQuality
from wyoming_vietnamese.download import ModelDownloadResult
from wyoming_vietnamese.tts_model import ZEROTTS_MODEL, ZEROTTS_Q4_MODEL, ZeroTtsModelResolution
from wyoming_vietnamese.zerotts_engine import ZeroTtsGgmlEngine


def test_cache_validation_and_overrides(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only valid results for the same runtime are reused."""
    env = {"TTS_ENGINE": "zerotts", "CACHE_DIR": str(tmp_path)}
    config = ServerConfig.from_env(env)
    resources = Mock(cpu_arch="x86_64", cpu_variant="avx2", cpu_count=8, physical_cpu_count=4)
    with caplog.at_level(logging.INFO):
        _, cache = presets.prepare_preset(config, resources, 4)
    assert "benchmarking to find the optimal preset" in caplog.text
    assert cache is not None
    cache.path.write_text("broken")
    assert cache.load() is None
    cache.save(ZeroTtsQuality.MEDIUM)
    for invalid in ("auto", "other"):
        cache.path.write_text(cache.path.read_text().replace("medium", invalid))
        assert cache.load() is None
        cache.save(ZeroTtsQuality.MEDIUM)
    cache.save(ZeroTtsQuality.MEDIUM)
    with monkeypatch.context() as runtime:
        library = tmp_path / "compat.so"
        library.write_bytes(b"alternate runtime")
        runtime.setenv("ZEROTTS_LIB_PATH", str(library))
        _, changed = presets.prepare_preset(config, resources, 4)
        assert changed is not None
        assert changed.saved is None
    _, restored = presets.prepare_preset(config, resources, 4)
    assert restored is not None
    assert restored.saved == ZeroTtsQuality.MEDIUM
    _, changed = presets.prepare_preset(config, resources, 2)
    assert changed is not None
    assert changed.saved is None
    monkeypatch.setattr(presets, "_cpu_model", lambda: "different CPU")
    _, changed = presets.prepare_preset(config, resources, 4)
    assert changed is not None
    assert changed.saved is None
    for override in ({"ZEROTTS_MODEL": "q8_0"}, {"ZEROTTS_MAX_CODEBOOKS": "16"}):
        manual = ServerConfig.from_env(env | override)
        assert presets.prepare_preset(manual, resources, 4) == (manual, None)
    for depth in (8, 12, 16):
        manual = replace(config, zerotts_max_codebooks=depth)
        assert presets.prepare_preset(manual, resources, 4) == (manual, None)
    assert cache.load() == ZeroTtsQuality.MEDIUM
    monkeypatch.setattr(Path, "replace", Mock(side_effect=PermissionError))
    cache.save(ZeroTtsQuality.HIGH)
    assert cache.load() == ZeroTtsQuality.MEDIUM


def test_local_build_finalizes_cache_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build after lookup should be reused exactly until that library changes."""
    config = ServerConfig.from_env({"TTS_ENGINE": "zerotts", "CACHE_DIR": str(tmp_path)})
    resources = Mock(cpu_arch="x86_64", cpu_variant="avx2", cpu_count=4, physical_cpu_count=4)
    library = tmp_path / "libzerotts.so"
    monkeypatch.setenv("ZEROTTS_LIB_PATH", str(library))
    _, cache = presets.prepare_preset(config, resources, 4)
    assert cache is not None
    library.write_bytes(b"compiled")
    cache.save(ZeroTtsQuality.HIGH)
    _, restart = presets.prepare_preset(config, resources, 4)
    assert restart is not None
    assert restart.saved == "high"
    library.write_bytes(b"replacement")
    _, changed = presets.prepare_preset(config, resources, 4)
    assert changed is not None
    assert changed.saved is None


@pytest.mark.parametrize("name", ["libggml-base.so.0", "libggml-cpu.so.0", "libggml.so.0"])
def test_cache_tracks_resolved_ggml_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Only GGML files beside the resolved runtime affect the cached measurement."""
    variant = tmp_path / "compat"
    variant.mkdir()
    library = variant / "libzerotts.so"
    library.touch()
    link = tmp_path / library.name
    link.symlink_to(library)
    monkeypatch.setenv("ZEROTTS_LIB_PATH", str(link))
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    cache.save(ZeroTtsQuality.HIGH)
    (tmp_path / name).touch()
    assert cache.load() == ZeroTtsQuality.HIGH

    dependency = variant / name
    dependency.touch()
    assert cache.load() is None
    cache.save(ZeroTtsQuality.HIGH)
    stamp = dependency.stat().st_mtime_ns
    dependency.write_bytes(b"new")
    os.utime(dependency, ns=(stamp, stamp))
    assert cache.load() is None
    cache.save(ZeroTtsQuality.HIGH)
    os.utime(dependency, ns=(stamp, stamp + 2_000_000_000))
    assert cache.load() is None
    cache.save(ZeroTtsQuality.HIGH)
    dependency.unlink()
    assert cache.load() is None


@pytest.mark.parametrize(
    ("current", "previous", "pair", "expected"),
    [
        ("ultra", None, (0.5, 0.2), "ultra"),
        ("ultra", None, (0.9, 0.1), "high"),
        ("high", None, (0.8, 0.5), "high"),
        ("high", None, (0.65, 0.2), "high"),
        ("high", None, (0.55, 0.4), "high"),
        ("high", None, (0.6, 0.6), "balanced"),
        ("balanced", None, (0.5, 0.2), "high"),
        ("balanced", "high", (0.5, 0.2), "balanced"),
        ("medium", None, (0.81, 0.2), "low"),
        ("low", None, (1.2, 0.8), "low"),
    ],
)
def test_benchmark(
    current: str,
    previous: str | None,
    pair: tuple[float, float],
    expected: str,
) -> None:
    """Use the measured median to move one tier without oscillation."""
    channel = Mock()
    channel.recv.return_value = pair
    prior = ZeroTtsQuality(previous) if previous else None
    assert presets.benchmark(channel, ZeroTtsQuality(current), prior) == expected
    channel.send.assert_called_once_with(current)


def test_stream_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compute RTF from the complete stream and close empty probes."""
    engine = Mock(sample_rate=100)
    stream = Mock()
    stream.__iter__ = Mock(return_value=iter([np.ones(100), np.ones(100)]))
    engine.infer_stream.return_value = stream
    monkeypatch.setattr(presets, "perf_counter", Mock(side_effect=[0, 0.25, 1, 1, 2, 3]))
    assert presets._probe(engine, 12, "test") == (0.5, 0.25)
    stream.__iter__ = Mock(return_value=iter([]))
    with pytest.raises(RuntimeError, match="Empty"):
        presets._probe(engine, 12, "test")
    assert stream.close.call_count == 2


@pytest.mark.parametrize(
    ("variant", "cores", "expected"),
    [
        ("avx512", 8, "ultra"),
        ("avx2", 6, "high"),
        ("avx2", 4, "balanced"),
        ("arm_dotprod", 4, "balanced"),
        ("unknown", 4, "medium"),
        ("compat", 1, "low"),
    ],
)
def test_cpu_prediction(variant: str, cores: int, expected: str) -> None:
    """Respect physical core limits even when SMT exposes more workers."""
    resources = Mock(cpu_variant=variant, cpu_count=16, physical_cpu_count=cores)
    assert presets.initial_preset(resources, 16) == expected
    assert presets.initial_preset(resources, 1) == "low"


@pytest.mark.parametrize(
    ("times", "order", "selected"),
    [
        ([0.7], [14], "balanced"),
        ([0.9, 0.55], [14, 12], "medium"),
        ([0.9, 0.9, 0.75], [14, 12, 10], "low"),
        ([0.5, 0.95], [14, 16], "balanced"),
        ([0.5, 0.6, 0.7], [14, 16, 16], "ultra"),
        ([0.5, 0.6, 0.9], [14, 16, 16], "high"),
    ],
)
async def test_directional_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    times: list[float],
    order: list[int],
    selected: str,
) -> None:
    """Start in the middle, stop on target and never benchmark a preset twice."""
    config = ServerConfig.from_env({"TTS_ENGINE": "zerotts", "ZEROTTS_QUALITY": "balanced"})
    cache = presets.PresetCache(tmp_path / "preset.json", "test")

    def paths_for(
        candidate: ServerConfig, *, stop: threading.Event | None = None
    ) -> ModelDownloadResult:
        """Supply local artifacts for each requested variant."""
        spec = ZEROTTS_MODEL if candidate.zerotts_quality == "ultra" else ZEROTTS_Q4_MODEL
        res = ZeroTtsModelResolution(spec, tmp_path / candidate.zerotts_model)
        return ModelDownloadResult(tmp_path, tmp_path, zerotts_resolution=res)

    def build(candidate: ServerConfig, *args: object, **kwargs: object) -> Mock:
        """Record native depth changes across engine replacements."""
        engine = Mock(spec=ZeroTtsGgmlEngine, max_codebooks=candidate.zerotts_max_codebooks)
        engine.gguf_path = tmp_path / candidate.zerotts_model
        engine.codec_int8 = candidate.zerotts_quality != "ultra"
        return engine

    channel = Mock(int8=True)
    channel.recv.side_effect = [(t, 0.2) for t in times]

    def session(candidate: ServerConfig, *args: object) -> nullcontext[Mock]:
        """Select codec based on the actual model requested by the search."""
        channel.int8 = candidate.zerotts_quality != "ultra"
        return nullcontext(channel)

    monkeypatch.setattr(presets, "_session", session)
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", build)
    monkeypatch.setattr("wyoming_vietnamese.__main__.download_for_calibration", paths_for)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", Mock())
    result, engine, resolution = await _start_tts(
        config, paths_for(config), 4, config.tts_voices, None, cache
    )
    assert result.zerotts_quality == selected == cache.load()
    assert resolution is not None
    assert result.zerotts_model == resolution.gguf_path.name
    assert isinstance(engine, ZeroTtsGgmlEngine)
    assert engine.max_codebooks == presets.resolve_quality_codebooks(selected)
    depths = [presets.resolve_quality_codebooks(c.args[0]) for c in channel.send.call_args_list]
    assert depths == order


def _candidate(tmp_path: Path, quality: str) -> presets.Candidate:
    """Prepare a candidate with its pinned GGUF metadata."""
    config = ServerConfig.from_env({"TTS_ENGINE": "zerotts", "ZEROTTS_QUALITY": quality})
    spec = ZEROTTS_MODEL if quality == "ultra" else ZEROTTS_Q4_MODEL
    res = ZeroTtsModelResolution(spec, tmp_path / config.zerotts_model)
    paths = ModelDownloadResult(tmp_path, tmp_path, zerotts_resolution=res)
    return presets.Candidate(config, paths)


def _stalled_worker(sock: socket.socket, *args: object) -> None:
    """Simulate native inference blocked before its first chunk."""
    channel = presets._Channel(sock)
    channel.send("adjustable")
    channel.recv(5)
    channel.send("ready")
    channel.recv(5)
    sock.sendall(b"[0.")
    threading.Event().wait(60)


def test_worker_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill and reap a real stalled subprocess independently of chunk delivery."""
    before = set(multiprocessing.active_children())
    start = _candidate(tmp_path, "medium")
    monkeypatch.setattr(presets, "_worker", _stalled_worker)
    monkeypatch.setattr(presets, "_MEASUREMENT_TIMEOUT", 0.1)
    with presets._session(start.config, start.paths, 2) as channel, pytest.raises(TimeoutError):
        presets.benchmark(channel, start.quality, None)
    assert set(multiprocessing.active_children()) == before


@pytest.mark.parametrize(
    "failure", ["download", "substitute", "worker", "init", "warmup", "timeout"]
)
async def test_failed_upgrade_retains_high(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Never publish a temporary failure as a permanent calibration."""
    high = _candidate(tmp_path, "high")
    ultra = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    cache.save(ZeroTtsQuality.LOW)
    channel = Mock(int8=True)
    channel.recv.side_effect = [(0.4, 0.1), (0.7, 0.2)]
    if failure == "timeout":
        channel.recv.side_effect = [(0.4, 0.1), TimeoutError()]
    session = Mock(return_value=nullcontext(channel))
    if failure == "worker":
        session.side_effect = [nullcontext(channel), RuntimeError("worker crashed")]
    monkeypatch.setattr(presets, "_session", session)
    download = Mock(return_value=high.paths if failure == "substitute" else ultra.paths)
    if failure == "download":
        download.side_effect = OSError("network unavailable")
    monkeypatch.setattr("wyoming_vietnamese.__main__.download_for_calibration", download)
    good = Mock(spec=ZeroTtsGgmlEngine, codec_int8=True, max_codebooks=16)
    good.gguf_path = tmp_path / high.config.zerotts_model
    bad = Mock(spec=ZeroTtsGgmlEngine)
    init = Mock(return_value=good)
    warm = Mock()
    if failure == "init":
        init.side_effect = [RuntimeError("init failed"), good]
    elif failure == "warmup":
        init.side_effect = [bad, good]
        warm.side_effect = [RuntimeError("warm-up failed"), None]
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", warm)
    config, engine, _ = await _start_tts(
        high.config, high.paths, 4, high.config.tts_voices, None, cache
    )
    assert engine is good
    assert config.zerotts_quality == "high"
    download.assert_called_once()
    assert download.call_args.args[0].zerotts_quality == "ultra"
    assert init.call_args.args[0] == high.config
    assert channel.recv.call_count == (2 if failure in ("init", "warmup", "timeout") else 1)
    assert cache.load() == "low"
    if failure == "warmup":
        bad.close.assert_called_once()


def test_cached_substitution_and_codec_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reassess offline substitutions without overwriting a successful calibration."""
    high = _candidate(tmp_path, "high")
    ultra = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test", ZeroTtsQuality.ULTRA)
    cache.save(ZeroTtsQuality.ULTRA)
    channel = Mock()
    channel.recv.return_value = (0.7, 0.2)
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    selected = presets.select_preset(presets.Candidate(ultra.config, high.paths), 4, cache, Mock())
    assert selected.selected.quality == "high"
    assert not selected.persist
    assert cache.load() == "ultra"
    engine = Mock(
        gguf_path=tmp_path / high.config.zerotts_model, codec_int8=False, max_codebooks=16
    )
    assert selected.selected.effective_config(engine).zerotts_quality == "custom"


def test_timeout_discards_session_and_steps_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled probe is never reused for another depth or for serving."""
    start = _candidate(tmp_path, "balanced")
    blocked = Mock(int8=True)
    blocked.recv.side_effect = [(0.9, 0.2), TimeoutError()]
    replacement = Mock(int8=True)
    replacement.recv.return_value = (0.7, 0.2)
    session = Mock(side_effect=[nullcontext(blocked), nullcontext(replacement)])
    monkeypatch.setattr(presets, "_session", session)
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    result = presets.select_preset(start, 4, cache, Mock())
    assert result.selected.quality == "low"
    assert result.persist
    replacement.send.assert_called_once_with("low")


def test_worker_reuses_model_and_discards_outliers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check actual worker protocol, median timing and orderly release."""
    channel = MagicMock()
    monkeypatch.setattr(presets, "_Channel", Mock(return_value=channel))
    channel.recv.side_effect = ["initialize", ZeroTtsQuality.BALANCED, ZeroTtsQuality.HIGH, None]
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", Mock())
    engine = Mock(codec_int8=True)
    init = Mock(return_value=engine)
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_zerotts", init)
    monkeypatch.setattr("wyoming_vietnamese.tts.warm_up_tts", Mock())
    readings = [(0.2, 0.1), (5, 2), (0.3, 0.12), (0.6, 0.4), (0.5, 0.2), (8, 1)]
    monkeypatch.setattr(presets, "_probe", Mock(side_effect=readings))
    presets._worker(channel, tmp_path, tmp_path / "q4", (), 4, ZeroTtsQuality.BALANCED)
    init.assert_called_once()
    assert [c.args[0] for c in channel.send.call_args_list] == [
        "adjustable",
        "ready",
        (0.3, 0.12),
        (0.6, 0.4),
    ]
    assert [c.args[0] for c in engine.set_startup_codebooks.call_args_list] == [14, 16]
    engine.close.assert_called_once()


def test_worker_failed_before_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Initialization deadline applies even when no complete response is received."""
    start = _candidate(tmp_path, "balanced")
    monkeypatch.setattr(presets, "_STARTUP_TIMEOUT", 0.0)
    monkeypatch.setattr(presets, "_worker", _stalled_worker)
    with pytest.raises(TimeoutError), presets._session(start.config, start.paths, 4):
        pytest.fail("worker was not ready")


def test_fixed_depth_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A runtime without the optional setter initializes and measures full depth."""
    channel = MagicMock()
    channel.recv.side_effect = ["initialize", "low", None]
    monkeypatch.setattr(presets, "_Channel", Mock(return_value=channel))
    runtime = Mock(return_value=object())
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", runtime)
    init = Mock(return_value=Mock(codec_int8=True))
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_zerotts", init)
    monkeypatch.setattr("wyoming_vietnamese.tts.warm_up_tts", Mock())
    monkeypatch.setattr(presets, "_probe", Mock(return_value=(0.9, 0.2)))
    presets._worker(channel, tmp_path, tmp_path / "q4", (), 1, ZeroTtsQuality.LOW)
    runtime.assert_called_once_with(allow_build=False)
    assert init.call_args.kwargs["max_codebooks"] == 16
    init.return_value.set_startup_codebooks.assert_not_called()
    assert [c.args[0] for c in channel.send.call_args_list] == ["fixed", "ready", (0.9, 0.2)]


@pytest.mark.parametrize("q8_only", [True, False])
def test_fixed_depth_measured_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, q8_only: bool
) -> None:
    """Do not walk nonexistent smaller depths, even if full depth is slow."""
    low = _candidate(tmp_path, "low")
    start = presets.Candidate(low.config, _candidate(tmp_path, "ultra").paths) if q8_only else low
    channel = Mock(int8=not q8_only, adjustable=False)
    channel.recv.side_effect = [(1.0, 0.3)]
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    selected = presets.select_preset(start, 1, cache, Mock())
    assert selected.selected.quality == ("ultra" if q8_only else "high")
    assert selected.selected.config.zerotts_max_codebooks == 16
    assert selected.persist != q8_only
    channel.send.assert_called_once_with(selected.selected.quality)


def _blocked_transfer(config: ServerConfig) -> ModelDownloadResult:
    """Signal that the spawned download has started before blocking indefinitely."""
    (config.cache_dir / "downloading").touch()
    threading.Event().wait(30)
    raise TimeoutError


@pytest.mark.parametrize("recovery", [True, False])
@pytest.mark.parametrize("cancel_task", [True, False])
async def test_cancel_model_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recovery: bool, cancel_task: bool
) -> None:
    """Interrupt a real blocked child on either upgrade or serving fallback."""
    before = set(multiprocessing.active_children())
    start = _candidate(tmp_path, "ultra" if recovery else "high")
    cache = presets.PresetCache(
        tmp_path / "preset.json", "test", start.quality if recovery else None
    )
    channel = Mock(int8=True, adjustable=True)
    channel.recv.return_value = (0.4, 0.2)
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    monkeypatch.setattr(presets, "_fetch_models", _blocked_transfer)
    init = Mock(side_effect=RuntimeError("cannot load ultra"))
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    stop = threading.Event()
    config = replace(start.config, cache_dir=tmp_path)
    startup = asyncio.create_task(
        _start_tts(config, start.paths, 4, config.tts_voices, None, cache, stop)
    )
    try:
        async with asyncio.timeout(10):
            while not (tmp_path / "downloading").exists():
                await asyncio.sleep(0.01)
    finally:
        if cancel_task:
            startup.cancel()
        else:
            stop.set()
    with pytest.raises(asyncio.CancelledError if cancel_task else presets.CalibrationStoppedError):
        await asyncio.wait_for(startup, 3)
    assert init.call_count == int(recovery)
    assert set(multiprocessing.active_children()) == before
    assert not cache.path.exists()


async def test_signal_scope_during_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Release the calibration signal handlers before blocking native initialization."""
    start = _candidate(tmp_path, "high")
    cache = presets.PresetCache(tmp_path / "preset.json", "test", start.quality)
    loop = asyncio.get_running_loop()
    add = Mock()
    remove = Mock()
    monkeypatch.setattr(loop, "add_signal_handler", add)
    monkeypatch.setattr(loop, "remove_signal_handler", remove)

    def initialize(*args: object, **kwargs: object) -> Mock:
        """Check handler lifetime at the point where the event loop can block."""
        add.assert_any_call(signal.SIGTERM, stop.set)
        remove.assert_any_call(signal.SIGTERM)
        return Mock()

    stop = threading.Event()
    init = Mock(side_effect=initialize)
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", Mock())
    await _start_tts(
        start.config,
        start.paths,
        4,
        start.config.tts_voices,
        None,
        cache,
        stop,
        manage_signals=True,
    )
    stop.set()
    with pytest.raises(presets.CalibrationStoppedError):
        await _start_tts(start.config, start.paths, 4, start.config.tts_voices, None, None, stop)
    init.assert_called_once()


async def test_stop_during_warmup_closes_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A late stop must release the engine without starting fallback or serving."""
    start = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test", start.quality)
    stop = threading.Event()
    engine = Mock()
    init = Mock(return_value=engine)
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", lambda *_: stop.set())
    with pytest.raises(presets.CalibrationStoppedError):
        await _start_tts(start.config, start.paths, 4, start.config.tts_voices, None, cache, stop)
    init.assert_called_once()
    engine.close.assert_called_once()


def _fake_build(marker: Path, output: socket.socket) -> Path:
    """Hold a compiler descendant open until its process group is killed."""
    with subprocess.Popen(["sleep", "30"], stdout=output.fileno()) as compiler:
        marker.write_text(str(compiler.pid))
        compiler.wait()
    return marker


def test_build_deadline_kills_descendants(tmp_path: Path) -> None:
    """A compiler inheriting the managed session must not survive the build timeout."""
    marker = tmp_path / "compiler"
    reader, writer = socket.socketpair()
    with reader, writer:
        with pytest.raises(TimeoutError):
            presets._supervise(partial(_fake_build, marker, writer), None, 3)
        assert marker.exists()
        writer.close()
        reader.settimeout(2)
        assert reader.recv(1) == b""


def _timed_out_build(output: socket.socket) -> Path:
    """Simulate CMake timing out with a compiler still holding its output open."""
    subprocess.run(
        ["sh", "-c", "sleep 30 & echo started; wait"],
        stdout=output.fileno(),
        stderr=subprocess.PIPE,
        check=True,
        timeout=1,
    )
    raise RuntimeError("Build unexpectedly completed")


def test_inner_build_timeout_kills_descendants() -> None:
    """An inner subprocess timeout must also trigger group cleanup by the supervisor."""
    reader, writer = socket.socketpair()
    with reader, writer:
        with pytest.raises(RuntimeError, match="timed out"):
            presets._supervise(partial(_timed_out_build, writer), None, 10)
        writer.close()
        reader.settimeout(2)
        assert reader.recv(32) == b"started\n"
        assert reader.recv(1) == b""


def _needs_build(sock: socket.socket, *args: object) -> None:
    """Request a build and require its published output before model initialization."""
    channel = presets._Channel(sock)
    channel.send("build")
    path = channel.recv(10)
    assert isinstance(path, str)
    assert Path(path).is_file()
    channel.send("adjustable")
    assert channel.recv(5) == "initialize"
    channel.send("ready")


def test_runtime_build_has_separate_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An isolated build gets the existing build budget before the model timeout starts."""
    from tools.build_zerotts import _CMAKE_BUILD_TIMEOUT_SECONDS

    start = _candidate(tmp_path, "balanced")
    runtime = tmp_path / "libzerotts.so"
    runtime.touch()
    build = Mock(return_value=runtime)
    monkeypatch.setattr(presets, "_worker", _needs_build)
    monkeypatch.setattr(presets, "_supervise", build)
    with presets._session(start.config, start.paths, 4) as channel:
        assert channel.adjustable
    assert build.call_args.args[2] >= _CMAKE_BUILD_TIMEOUT_SECONDS > presets._STARTUP_TIMEOUT


def test_failed_candidates_never_become_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash followed by a timeout must not route service back to the crashed model."""
    start = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    download = Mock(return_value=_candidate(tmp_path, "high").paths)
    channel = Mock(int8=True)
    channel.recv.return_value = (0.55, 0.2)
    session = Mock(side_effect=[EOFError(), TimeoutError(), nullcontext(channel)])
    monkeypatch.setattr(presets, "_session", session)
    selection = presets.select_preset(start, 4, cache, download)
    assert selection.selected.quality == "balanced"
    assert selection.fallback is None
    assert not selection.persist
    monkeypatch.setattr(presets, "_session", Mock(side_effect=EOFError()))
    with pytest.raises(RuntimeError, match="No ZeroTTS preset"):
        presets.select_preset(start, 4, cache, download)


def test_q8_only_keeps_edge_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline Q8 substitution should respect a weak CPU's codebook budget."""
    low = _candidate(tmp_path, "low")
    ultra = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    channel = Mock(int8=False)
    channel.recv.return_value = (1.2, 0.6)
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    download = Mock()
    start = presets.Candidate(low.config, ultra.paths)
    result = presets.select_preset(start, 1, cache, download)
    assert result.selected.config.zerotts_max_codebooks == 10
    assert result.selected.config.zerotts_model == ultra.config.zerotts_model
    assert not result.persist
    download.assert_not_called()
    channel.send.assert_called_once_with("low")


async def test_q8_only_rolls_back_measured_custom_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rollback may use an offline Q8 depth even when it is not a named preset."""
    balanced = _candidate(tmp_path, "balanced")
    ultra = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    channel = Mock(int8=False)
    channel.recv.side_effect = [(0.4, 0.2), (0.7, 0.2)]
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    working = Mock(spec=ZeroTtsGgmlEngine, max_codebooks=14, codec_int8=False)
    working.gguf_path = tmp_path / ultra.config.zerotts_model
    init = Mock(side_effect=[RuntimeError("failed to load"), working])
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", Mock())
    result, engine, _ = await _start_tts(
        balanced.config, ultra.paths, 4, balanced.config.tts_voices, None, cache
    )
    assert engine is working
    assert result.zerotts_quality == "custom"
    assert result.zerotts_max_codebooks == 14
    assert cache.load() is None


async def test_no_retry_of_failed_alternative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No live native initialization of a model that failed in every worker."""
    ultra = _candidate(tmp_path, "ultra")
    high = _candidate(tmp_path, "high")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    channel = Mock(int8=False)
    channel.recv.return_value = (0.9, 0.2)
    session = Mock(side_effect=[nullcontext(channel), *[EOFError() for _ in range(4)]])
    monkeypatch.setattr(presets, "_session", session)
    init = Mock(side_effect=RuntimeError("serving engine failed"))
    download = Mock(return_value=high.paths)
    monkeypatch.setattr("wyoming_vietnamese.__main__.download_for_calibration", download)
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    with pytest.raises(RuntimeError, match="serving engine failed"):
        await _start_tts(ultra.config, ultra.paths, 4, ultra.config.tts_voices, None, cache)
    init.assert_called_once()
    download.assert_called_once()


@pytest.mark.parametrize("first", [(0.95, 0.25), TimeoutError()])
def test_ultra_offline_tries_smaller_q8_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: tuple[float, float] | TimeoutError
) -> None:
    """When Q4 is missing, reduce Q8 depth without repeating the 16-book probe."""
    ultra = _candidate(tmp_path, "ultra")
    cache = presets.PresetCache(tmp_path / "preset.json", "test")
    channel = Mock(int8=False)
    channel.recv.side_effect = [first, (0.4, 0.1)]
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    result = presets.select_preset(ultra, 4, cache, Mock(return_value=ultra.paths))
    assert result.selected.config.zerotts_max_codebooks == 14
    assert result.selected.config.zerotts_model == ultra.config.zerotts_model
    assert not result.persist
    assert channel.send.call_count == 2


async def test_saved_int8_unavailable_recalibrates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An FP32 substitution invalidates cached INT8 timings for this boot."""
    high = _candidate(tmp_path, "high")
    cache = presets.PresetCache(tmp_path / "preset.json", "test", high.quality)
    cache.save(high.quality)
    channel = Mock(int8=False)
    channel.recv.side_effect = [(0.9, 0.4), (0.72, 0.3)]
    monkeypatch.setattr(presets, "_session", Mock(return_value=nullcontext(channel)))
    engines = [
        Mock(
            spec=ZeroTtsGgmlEngine,
            max_codebooks=depth,
            codec_int8=False,
            gguf_path=tmp_path / high.config.zerotts_model,
        )
        for depth in (16, 14)
    ]
    init = Mock(side_effect=engines)
    monkeypatch.setattr("wyoming_vietnamese.__main__._initialize_configured_tts", init)
    monkeypatch.setattr("wyoming_vietnamese.__main__.warm_up_tts", Mock())
    result, engine, _ = await _start_tts(
        high.config, high.paths, 4, high.config.tts_voices, None, cache
    )
    engines[0].close.assert_called_once()
    assert engine is engines[1]
    assert result.zerotts_quality == "custom"
    assert result.zerotts_max_codebooks == 14
    assert cache.load() == "high"
