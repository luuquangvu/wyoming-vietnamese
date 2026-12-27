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
import hashlib
import os
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from wyoming_vietnamese.const import ZeroTtsFile
from wyoming_vietnamese.cpu import available_cpu_count
from wyoming_vietnamese.download import _verify_configured_zerotts_voices
from wyoming_vietnamese.tts_model import (
    ZEROTTS_MODEL,
    ZEROTTS_Q4_MODEL,
    ZEROTTS_VOICES,
    ZEROTTS_VOICES_BY_ID,
)
from wyoming_vietnamese.zerotts_engine import (
    ZeroTtsGgmlEngine,
    get_zerotts_candidate_lib_paths,
)

if TYPE_CHECKING:
    from zerotts.cloning import VoiceCloner

pytestmark = pytest.mark.timeout(300)

_RUN_ENV = "WYOMING_VIETNAMESE_RUN_ZEROTTS_INTEGRATION"
_ASSETS_ENV = "WYOMING_VIETNAMESE_ZEROTTS_ASSETS"
_LIB_ENV = "WYOMING_VIETNAMESE_ZEROTTS_LIB"
_GGUF_ENV = "WYOMING_VIETNAMESE_ZEROTTS_GGUF"
_CLONING_ENV = "WYOMING_VIETNAMESE_ZEROTTS_CLONING_MODELS"
_RECOVERY_TIMEOUT_SECONDS = 30.0
_QUALITY_CASES = (
    (1234, "Xin chào, nhiệt độ phòng khách hiện tại là hai mươi sáu độ."),
    (5678, "Tất cả đèn trong nhà đã tắt, chúc bạn ngủ ngon."),
    (9012, "Bây giờ là bảy giờ sáng, đã đến lúc thức dậy rồi."),
    (1357, "Cửa chính vẫn đang mở, bạn nhớ kiểm tra trước khi ra ngoài nhé."),
    (2468, "Độ ẩm trong phòng ngủ đã giảm xuống còn sáu mươi phần trăm."),
)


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
        if configured_lib := os.environ.get(_LIB_ENV):
            pytest.fail(f"configured ZeroTTS native library is missing: {configured_lib}")
        pytest.fail(
            "real ZeroTTS native library is missing; set "
            f"{_LIB_ENV} or place libzerotts.so under {_lib_root()}"
        )
    gguf = _gguf_path(assets)
    if gguf is None:
        if configured_gguf := os.environ.get(_GGUF_ENV):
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
    if requested_pipelined and available_cpu_count() < 2:
        pytest.skip("pipelining needs two available CPUs")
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
        assert engine.pipelined is requested_pipelined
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


def _check_speech(audio: np.ndarray, sample_rate: int, seed: int) -> None:
    """Check prompt duration against measured ranges and reject defective signals."""
    assert audio.ndim == 1
    assert np.isfinite(audio).all()
    # Observed extrema across both pinned models, with two frames of tolerance.
    limits = {
        1234: (2.48, 4.16),
        5678: (2.40, 3.28),
        9012: (2.48, 3.92),
        1357: (2.88, 4.48),
        2468: (2.64, 3.76),
    }
    lower, upper = limits[seed]
    assert lower - 0.161 <= audio.size / sample_rate <= upper + 0.161
    # Normalized float samples can exceed full scale on isolated peaks.
    assert np.mean(np.abs(audio) >= 1.0) < 0.01
    assert abs(float(np.mean(audio))) < 0.02
    assert np.std(audio) > 0.01


@pytest.mark.parametrize(
    ("int8", "depth"), [(False, 16), (True, 16), (True, 14), (True, 12), (True, 10)]
)
def test_real_stream_audio_parity(int8: bool, depth: int) -> None:
    """Compare complete waveforms with identical GGML and codec thread counts."""
    assets, library, gguf = _required_assets()
    if available_cpu_count() < 2:
        pytest.skip("pipeline comparison needs two available CPUs")
    if int8 and not (assets / "onnx" / "codec" / ZeroTtsFile.DECODE_STEP_INT8_ONNX).is_file():
        pytest.skip("optional ZeroTTS INT8 codec is missing")
    outputs: list[bytes] = []
    for threads in (1, 2):
        with closing(
            ZeroTtsGgmlEngine(
                model_dir=assets,
                gguf_path=gguf,
                voices=(ZEROTTS_VOICES_BY_ID["maichi"],),
                custom_lib_path=library,
                num_threads=threads,
                codec_int8=int8,
                max_codebooks=depth,
            )
        ) as engine:
            assert engine.pipelined == (threads == 2)
            assert engine.codec_int8 == int8
            assert engine.max_codebooks == depth
            seed, text = _QUALITY_CASES[0]
            stream = engine.infer_stream(text, voice="maichi", seed=seed)
            audio = np.concatenate(list(stream))
            _check_speech(audio, engine.sample_rate, seed)
            outputs.append(audio.tobytes())
    assert outputs[0] == outputs[1]


@pytest.fixture(scope="module")
def speaker_references() -> tuple[VoiceCloner, np.ndarray]:
    """Verify the complete voice catalog before loading the offline encoders."""
    models = os.environ.get(_CLONING_ENV)
    if not models:
        pytest.skip(f"set {_CLONING_ENV} to the directory containing zerotts-cloning")
    assets, _, _ = _required_assets()
    decoder = assets / "onnx" / "codec" / ZeroTtsFile.DECODE_STEP_INT8_ONNX
    assert decoder.is_file(), f"speaker checks require {decoder}"
    _verify_configured_zerotts_voices(assets, assets, ZEROTTS_VOICES)
    from wyoming_vietnamese.clone_worker import _load_cloner

    references = []
    for voice in ZEROTTS_VOICES:
        with np.load(assets / voice.artifact.remote_name) as pack:
            references.append(pack["voice_emb"].ravel())
    matrix = np.stack(references)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    assert np.isfinite(matrix).all()
    return _load_cloner(Path(models), offline=True, threads=1), matrix


def _check_speaker_scores(scores: np.ndarray, allowed_misses: dict[str, int]) -> None:
    """Check catalog accuracy and whether swapping any two voices improves their joint score."""
    assert np.isfinite(scores).all()
    own = np.diagonal(scores, axis1=1, axis2=2)
    # Observed minimum 0.9860 on the pinned corpus; also catch uniform degradation.
    assert own.min() >= 0.985
    margins = own[:, :, None] - scores
    indices = np.arange(len(ZEROTTS_VOICES))
    margins[:, indices, indices] = np.inf
    nearest = np.argmin(margins, axis=2)
    wins = margins.min(axis=2) > 0
    misses = [
        (_QUALITY_CASES[p][0], ZEROTTS_VOICES[i].id, ZEROTTS_VOICES[nearest[p, i]].id)
        for p, i in np.argwhere(~wins)
    ]
    print(f"Top-1: {wins.sum()}/{wins.size}; misses (seed, voice, rival): {misses}")

    # A pack close to several other speakers can win one-sided comparisons.
    # Test each pair in both directions on the same prompt. Identical outputs
    # tie the swapped assignment, so even a single collapsed pair is detected.
    joint = margins + margins.transpose(0, 2, 1)
    for i, voice in enumerate(ZEROTTS_VOICES):
        for j in range(i + 1, len(ZEROTTS_VOICES)):
            assert np.median(joint[:, i, j]) > 0, (
                f"ambiguous pair: {voice.id}, {ZEROTTS_VOICES[j].id}",
                joint[:, i, j],
            )
        assert (~wins[:, i]).sum() <= allowed_misses.get(voice.id, 0), misses


def test_speaker_scores_detect_collapsed_pair() -> None:
    """Even a passing catalog average must not hide two indistinguishable voices."""
    scores = np.stack([np.eye(len(ZEROTTS_VOICES)) for _ in _QUALITY_CASES])
    _check_speaker_scores(scores, {})
    scores[:3, :2, :2] = 1
    with pytest.raises(AssertionError, match="ambiguous pair"):
        _check_speaker_scores(scores, {"baotrang": 3})


def test_speaker_scores_reject_shifted_errors() -> None:
    """Improvements for one speaker cannot compensate for regression in another."""
    scores = np.stack([np.eye(len(ZEROTTS_VOICES)) for _ in _QUALITY_CASES])
    scores[:4, 0, 1] = 1.01
    with pytest.raises(AssertionError, match="maichi"):
        _check_speaker_scores(scores, {"baotrang": 3, "kimoanh": 1})


def test_real_startup_depth_rollback() -> None:
    """A changed depth affects real synthesis and rollback restores the original bytes."""
    assets, library, gguf = _required_assets()
    with closing(
        ZeroTtsGgmlEngine(
            model_dir=assets,
            gguf_path=gguf,
            voices=(ZEROTTS_VOICES_BY_ID["maichi"],),
            custom_lib_path=library,
            num_threads=2,
            max_codebooks=14,
        )
    ) as engine:
        seed, text = _QUALITY_CASES[0]
        results: dict[int, bytes] = {}
        for depth in (14, 16, 14, 12, 10, 12, 14, 16):
            engine.set_startup_codebooks(depth)
            assert engine.max_codebooks == depth
            audio = np.concatenate(list(engine.infer_stream(text, seed=seed))).tobytes()
            assert results.setdefault(depth, audio) == audio
        assert len(set(results.values())) == 4


@pytest.fixture(scope="module")
def q4_model() -> bool:
    """Select a measured baseline by GGUF content, independent of its filename."""
    if not os.environ.get(_CLONING_ENV):
        pytest.skip(f"set {_CLONING_ENV} to enable speaker checks")
    _, _, gguf = _required_assets()
    with gguf.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    for model in (ZEROTTS_Q4_MODEL, ZEROTTS_MODEL):
        if model.gguf_model and digest == model.gguf_model.sha256:
            return model is ZEROTTS_Q4_MODEL
    pytest.fail(f"No speaker baseline for unrecognized GGUF digest: {digest}")


@pytest.mark.parametrize(
    ("codebooks", "int8"), [(16, False), (16, True), (14, True), (12, True), (10, True)]
)
@pytest.mark.timeout(1200)
def test_real_speaker_identity(
    codebooks: int, int8: bool, q4_model: bool, speaker_references: tuple[VoiceCloner, np.ndarray]
) -> None:
    """Compare all synthesized voices against the entire pinned reference catalog."""
    assets, library, gguf = _required_assets()
    cloner, matrix = speaker_references
    if not q4_model and int8 and codebooks >= 14:
        pytest.skip("14/16 INT8 presets use Q4-Hybrid")
    scores = np.empty((len(_QUALITY_CASES), len(ZEROTTS_VOICES), len(ZEROTTS_VOICES)))
    with closing(
        ZeroTtsGgmlEngine(
            model_dir=assets,
            gguf_path=gguf,
            voices=ZEROTTS_VOICES,
            custom_lib_path=library,
            num_threads=2,
            codec_int8=int8,
            max_codebooks=codebooks,
        )
    ) as engine:
        assert engine.codec_int8 == int8
        assert engine.max_codebooks == codebooks
        for i, voice in enumerate(ZEROTTS_VOICES):
            for p, (seed, text) in enumerate(_QUALITY_CASES):
                audio = np.concatenate(list(engine.infer_stream(text, voice=voice.id, seed=seed)))
                _check_speech(audio, engine.sample_rate, seed)
                embedding, _ = cloner.encode_wav(audio)
                scores[p, i] = matrix @ (embedding.ravel() / np.linalg.norm(embedding))

    # Measured baseline on the five prompts above. Q8 with reduced codebooks
    # is a custom configuration; low and medium use Q4-Hybrid by default.
    q4_misses = {14: {"baotrang": 1}, 12: {"baotrang": 2}, 10: {"baotrang": 3, "kimoanh": 1}}
    q8_misses = {12: {"baotrang": 2, "hamy": 1}, 10: {"baotrang": 4, "giahuy": 1, "hamy": 1}}
    _check_speaker_scores(scores, (q4_misses if q4_model else q8_misses).get(codebooks, {}))


def test_real_abandoned_stream_finalizer_recovers_context(
    real_engine: ZeroTtsGgmlEngine,
) -> None:
    """An abandoned stream must release its context without altering subsequent audio."""
    reference = np.concatenate(_synthesize(real_engine, "Đã phục hồi."))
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
    recovered = np.concatenate(_synthesize(real_engine, "Đã phục hồi."))
    assert recovered.tobytes() == reference.tobytes()
