"""Opt-in integration tests against a real ZeroTTS model and native library.

Enable with::

    WYOMING_VIETNAMESE_RUN_ZEROTTS_INTEGRATION=1 \
    uv run --locked pytest tests/test_zerotts_integration.py -q -n0 --no-cov

The asset root defaults to ``scratch/models`` and the native library is
discovered under ``scratch/lib``. Override them with
``WYOMING_VIETNAMESE_ZEROTTS_ASSETS`` and ``WYOMING_VIETNAMESE_ZEROTTS_LIB``.
"""

from __future__ import annotations

import gc
import os
import time
import weakref
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from wyoming_vietnamese.const import ZeroTtsFile
from wyoming_vietnamese.tts_model import ZEROTTS_VOICES_BY_ID
from wyoming_vietnamese.zerotts_engine import (
    ZeroTtsGgmlEngine,
    get_zerotts_candidate_lib_paths,
)

pytestmark = pytest.mark.timeout(300)

_RUN_ENV = "WYOMING_VIETNAMESE_RUN_ZEROTTS_INTEGRATION"
_ASSETS_ENV = "WYOMING_VIETNAMESE_ZEROTTS_ASSETS"
_LIB_ENV = "WYOMING_VIETNAMESE_ZEROTTS_LIB"
_GGUF_ENV = "WYOMING_VIETNAMESE_ZEROTTS_GGUF"
_RECOVERY_TIMEOUT_SECONDS = 30.0


def _integration_enabled() -> bool:
    """Return whether opt-in integration testing is enabled."""
    return os.environ.get(_RUN_ENV, "").lower() in {"1", "true", "yes"}


def _asset_root() -> Path:
    """Return the configured or default real-model asset directory."""
    configured = os.environ.get(_ASSETS_ENV)
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parent.parent / "scratch" / "models"


def _lib_root() -> Path:
    """Return the default native library directory for integration assets."""
    return Path(__file__).resolve().parent.parent / "scratch" / "lib"


def _native_library(lib_root: Path | None = None) -> Path | None:
    """Return the configured native library or the first available candidate."""
    if configured := os.environ.get(_LIB_ENV):
        candidate = Path(configured)
        return candidate if candidate.is_file() else None
    root = _lib_root() if lib_root is None else lib_root
    for _variant, candidate in get_zerotts_candidate_lib_paths(base_dir=root):
        if candidate.is_file() and candidate.is_relative_to(root):
            return candidate
    # Keep the documented search for plain libraries and custom subdirectories.
    candidates = sorted(
        candidate for candidate in root.glob("**/libzerotts.so") if candidate.is_file()
    )
    return candidates[0] if candidates else None


def _gguf_path(assets: Path) -> Path | None:
    """Return the configured GGUF or the preferred real model file."""
    if configured := os.environ.get(_GGUF_ENV):
        candidate = Path(configured)
        return candidate if candidate.is_file() else None
    for name in ("zerotts-q8_0.gguf", "zerotts-second-order-q5_0.gguf"):
        preferred = assets / name
        if preferred.is_file():
            return preferred
    candidates = sorted(assets.glob("*.gguf"))
    return candidates[0] if candidates else None


def _required_assets() -> tuple[Path, Path, Path]:
    """Return real assets, failing when an enabled run is incomplete."""
    if not _integration_enabled():
        pytest.skip(f"set {_RUN_ENV}=1 to run real ZeroTTS integration tests")
    assets = _asset_root()
    if not assets.is_dir():
        pytest.fail(f"real ZeroTTS asset directory is missing: {assets}")
    library = _native_library()
    if library is None:
        configured_lib = os.environ.get(_LIB_ENV)
        if configured_lib:
            pytest.fail(f"configured ZeroTTS native library is missing: {configured_lib}")
        pytest.fail(
            "real ZeroTTS native library is missing; set "
            f"{_LIB_ENV} or place libzerotts.so under {_lib_root()}"
        )
    gguf = _gguf_path(assets)
    if gguf is None:
        configured_gguf = os.environ.get(_GGUF_ENV)
        if configured_gguf:
            pytest.fail(f"configured ZeroTTS GGUF model is missing: {configured_gguf}")
        pytest.fail(f"real ZeroTTS GGUF model is missing from: {assets}")
    if not (assets / "voices" / "maichi" / "voice.npz").is_file():
        pytest.fail(f"real ZeroTTS Mai Chi voice pack is missing from: {assets / 'voices'}")
    if not (assets / "onnx" / "codec").is_dir():
        pytest.fail(f"real ZeroTTS ONNX codec is missing from: {assets / 'onnx' / 'codec'}")
    return assets, library, gguf


@pytest.mark.parametrize("relative", ["libzerotts.so", "custom/libzerotts.so"])
def test_native_library_falls_back_to_documented_glob(
    relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test plain and nested libraries under scratch/lib remain discoverable."""
    monkeypatch.delenv(_LIB_ENV, raising=False)
    lib_root = tmp_path / "lib"
    library = lib_root / relative
    library.parent.mkdir(parents=True)
    library.write_bytes(b"library")
    assert _native_library(lib_root) == library


def test_native_library_fallback_skips_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a directory named like a library does not hide a usable file."""
    monkeypatch.delenv(_LIB_ENV, raising=False)
    lib_root = tmp_path / "lib"
    (lib_root / "aaa" / "libzerotts.so").mkdir(parents=True)
    library = lib_root / "zzz" / "libzerotts.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"library")
    assert _native_library(lib_root) == library


def test_native_library_default_search_ignores_assets_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test the default library lookup does not follow the assets override."""
    monkeypatch.delenv(_LIB_ENV, raising=False)
    lib_root = tmp_path / "lib"
    library = lib_root / "libzerotts.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"library")
    monkeypatch.setattr(f"{__name__}._lib_root", lambda: lib_root)
    monkeypatch.setenv(_ASSETS_ENV, str(tmp_path / "assets" / "models"))
    assert _native_library() == library


@pytest.fixture(
    params=[(True, True), (True, False), (False, True), (False, False)],
    ids=["pipeline-int8", "pipeline-fp32", "sequential-int8", "sequential-fp32"],
)
def real_engine(request: pytest.FixtureRequest) -> Iterator[ZeroTtsGgmlEngine]:
    """Build a real engine for both streaming execution modes."""
    assets, library, gguf = _required_assets()
    requested_pipelined, int8 = request.param
    if int8 and not (assets / "onnx" / "codec" / ZeroTtsFile.DECODE_STEP_INT8_ONNX).is_file():
        pytest.skip("optional ZeroTTS INT8 codec is missing")
    # Pipelining is derived from the thread budget: two threads pipeline while
    # one thread runs sequentially.
    engine = ZeroTtsGgmlEngine(
        model_dir=assets,
        gguf_path=gguf,
        voices=(ZEROTTS_VOICES_BY_ID["maichi"],),
        num_threads=2 if requested_pipelined else 1,
        codec_int8=int8,
        custom_lib_path=library,
    )
    try:
        assert engine.codec_int8 is int8
        if engine.pipelined is not requested_pipelined:
            total_threads = engine.total_threads
            if requested_pipelined:
                pytest.skip(
                    "pipelining was requested but is unavailable with "
                    f"total_threads={total_threads}; run on a host with at least two CPUs"
                )
            pytest.fail(
                f"engine unexpectedly enabled pipelining with total_threads={total_threads}"
            )
        loaded_name = getattr(engine._lib, "_name", None)
        loaded_path = Path(str(loaded_name)).resolve() if loaded_name else None
        if loaded_path != library.resolve():
            pytest.fail(
                f"selected native library {library} was not loaded; engine loaded {loaded_name!r}"
            )
        yield engine
    finally:
        engine.close()


def _synthesize(engine: ZeroTtsGgmlEngine, text: str) -> list[np.ndarray]:
    """Fully consume one real synthesis stream."""
    return list(engine.infer_stream(text, voice="Mai Chi"))


def _reservation_reusable(engine: ZeroTtsGgmlEngine) -> bool:
    """Return whether a new stream can acquire the context lease immediately."""
    with engine._busy_lock:
        worker = engine._busy_worker
        done = engine._busy_done
        return worker is None or not engine._worker_active(worker, done)


def _wait_for_recovery(
    engine: ZeroTtsGgmlEngine,
    stream_ref: Callable[[], object | None],
) -> None:
    """Wait until the abandoned stream and its reservation are fully released."""
    deadline = time.monotonic() + _RECOVERY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        gc.collect()
        if stream_ref() is None and _reservation_reusable(engine) and not engine._abandoned_streams:
            return
        time.sleep(0.01)
    pytest.fail("abandoned real ZeroTTS session did not release its context")


def test_real_stream_synthesis_and_context_reuse(real_engine: ZeroTtsGgmlEngine) -> None:
    """Test real synthesis returns audio and the context can be reused."""
    first = _synthesize(real_engine, "Xin chào. Tạm biệt.")
    assert first
    assert sum(chunk.size for chunk in first) > 0
    assert all(np.isfinite(chunk).all() for chunk in first)

    second = _synthesize(real_engine, "Tiếp theo.")
    assert second
    assert sum(chunk.size for chunk in second) > 0


def test_real_abandoned_stream_finalizer_recovers_context(
    real_engine: ZeroTtsGgmlEngine,
) -> None:
    """Test a real abandoned generator is finalized and the context recovers."""
    stream = real_engine.infer_stream(
        "Xin chào. Đây là một câu dài để kiểm tra dọn dẹp phiên thật.",
        voice="Mai Chi",
    )
    first = next(stream)
    assert first.size > 0
    stream_ref = weakref.ref(stream)

    del stream
    _wait_for_recovery(real_engine, stream_ref)

    assert stream_ref() is None
    assert real_engine._ctx is not None
    recovered = _synthesize(real_engine, "Đã phục hồi.")
    assert recovered
    assert sum(chunk.size for chunk in recovered) > 0
