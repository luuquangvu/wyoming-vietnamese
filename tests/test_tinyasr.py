"""TinyASR offline layout, native lifecycle, and Wyoming transcript tests."""

import gzip
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from wyoming_vietnamese.download import (
    _cleanup_stale_temporary_files,
    _structure_stt_files,
    _stt_layout_ready,
)
from wyoming_vietnamese.stt import get_stt_info, initialize_stt, transcribe_audio, warm_up_stt
from wyoming_vietnamese.stt_model import TINYASR_MODEL, TinyAsrArtifact
from wyoming_vietnamese.tinyasr import TinyAsrRecognizer


def test_tinyasr_layout(tmp_path: Path) -> None:
    """Verify both pins, offline reuse, recovery and failed replacement cleanup."""
    dest = tmp_path / "tinyasr"
    dest.mkdir()
    (tmp_path / "models").mkdir()

    def stage(item: TinyAsrArtifact) -> TinyAsrArtifact:
        data = item.local_name.encode()
        packed = gzip.compress(data)
        (tmp_path / item.remote_name).write_bytes(packed)
        return replace(
            item, sha256=sha256(packed).hexdigest(), unpacked_sha256=sha256(data).hexdigest()
        )

    model, vad = map(stage, TINYASR_MODEL.artifacts)
    spec = replace(TINYASR_MODEL, artifacts=(model, vad))
    assert spec.allow_patterns == ("models/vi.tzf.gz", "models/silero_vad.onnx.gz")
    assert not _stt_layout_ready(dest, spec)
    # Container restarts may reuse the interrupted writer's PID.
    (dest / f".vi.tzf.{os.getpid()}.tmp").write_bytes(b"interrupted")
    _cleanup_stale_temporary_files(tmp_path)
    paths = _structure_stt_files(tmp_path, dest, spec)
    assert paths == [dest / "vi.tzf", dest / "silero_vad.onnx"]
    assert _stt_layout_ready(dest, spec)
    paths[1].write_bytes(b"corrupt")
    assert not _stt_layout_ready(dest, spec)
    _structure_stt_files(tmp_path, dest, spec)
    bad = replace(model, unpacked_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="unpacked SHA-256"):
        _structure_stt_files(tmp_path, dest, replace(spec, artifacts=(bad, vad)))
    (tmp_path / vad.remote_name).write_bytes(b"bad download")
    with pytest.raises(RuntimeError, match="recorded SHA-256"):
        _structure_stt_files(tmp_path, dest, spec)
    assert _stt_layout_ready(dest, spec)
    assert set(dest.iterdir()) == set(paths)


def test_tinyasr_discovery() -> None:
    """Advertise the selected offline backend and its actual model."""
    program = get_stt_info(TINYASR_MODEL.repo, TINYASR_MODEL.revision).asr[0]
    assert program.attribution.name == "dkaraush"
    assert program.models[0].description == TINYASR_MODEL.description
    assert program.models[0].version == TINYASR_MODEL.revision
    assert not program.supports_transcript_streaming
    assert program.requires_external_vad


@patch("wyoming_vietnamese.tinyasr.ct.CDLL")
def test_tinyasr_transcribe(load: Mock, tmp_path: Path) -> None:
    """Use private decoders, consume every piece and honor the native join flag."""
    lib = load.return_value
    lib.tinyasr_version.return_value = 10
    lib.tinyasr_load_file.return_value = 10_000_000_000
    lib.tinyasr_file_new.side_effect = [101, 102, 103, None]
    lib.tinyasr_file_next.side_effect = [
        None,
        json.dumps([{"text": "Đặt"}, {"text": "26"}, {"text": ",5", "join": True}]).encode(),
        json.dumps([{"text": "độ."}]).encode(),
        None,
        b"invalid",
    ]
    recognizer = initialize_stt(tmp_path, 1, model=TINYASR_MODEL)
    assert isinstance(recognizer, TinyAsrRecognizer)
    lib.tinyasr_set_threads.assert_called_once_with(10_000_000_000, 1)
    warm_up_stt(recognizer)
    samples = np.zeros(128)[::2]
    assert transcribe_audio(recognizer, samples) == "đặt 26,5 độ"
    assert lib.tinyasr_file_push.call_args.args[2] == 64
    with pytest.raises(json.JSONDecodeError):
        transcribe_audio(recognizer, samples)
    with pytest.raises(RuntimeError, match="decoder failed"):
        transcribe_audio(recognizer, samples)
    with pytest.raises(ValueError, match="mono"):
        transcribe_audio(recognizer, np.zeros((3, 2)))
    assert [c.args[0] for c in lib.tinyasr_file_free.call_args_list] == [101, 102, 103]
    lib.tinyasr_free.assert_not_called()
    del recognizer
    lib.tinyasr_free.assert_called_once_with(10_000_000_000)


@patch("wyoming_vietnamese.tinyasr.ct.CDLL")
def test_tinyasr_load_errors(load: Mock, tmp_path: Path) -> None:
    """Reject mismatched native versions and failed loads before inference."""
    lib = load.return_value
    lib.tinyasr_version.return_value = 9
    with pytest.raises(RuntimeError, match="version 10"):
        initialize_stt(tmp_path, model=TINYASR_MODEL)
    lib.tinyasr_version.return_value = 10
    lib.tinyasr_load_file.return_value = None
    with pytest.raises(RuntimeError, match="load failed"):
        initialize_stt(tmp_path, model=TINYASR_MODEL)
    lib.tinyasr_set_threads.assert_not_called()


def test_native_tinyasr_offline() -> None:
    """Exercise the real native ABI with local Vietnamese speech and isolated sessions."""
    if os.getenv("WYOMING_VIETNAMESE_RUN_TINYASR_INTEGRATION") != "1":
        pytest.skip("requires native TinyASR and prepared TinyASR/NghiTTS assets")

    from wyoming_vietnamese.tts import initialize_tts
    from wyoming_vietnamese.tts_model import DEFAULT_NGHITTS_VOICE

    root = Path(os.environ["DOWNLOAD_DIR"])
    directory = root / "stt" / "tinyasr"
    assert _stt_layout_ready(directory, TINYASR_MODEL)
    recognizer = initialize_stt(directory, 2, model=TINYASR_MODEL)
    warm_up_stt(recognizer)
    tts = initialize_tts(root / "tts" / "nghitts" / DEFAULT_NGHITTS_VOICE.id, 2)
    try:
        samples = np.concatenate(list(tts.infer_stream("Bật đèn phòng ngủ")))
        positions = np.arange(0, samples.size, tts.sample_rate / 16000)
        pcm = np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
    finally:
        tts.close()
    text = transcribe_audio(recognizer, pcm)
    assert "đèn phòng ngủ" in text
    assert transcribe_audio(recognizer, np.zeros(16000, dtype=np.float32)) == ""
    assert transcribe_audio(recognizer, pcm) == text
