"""Local ZeroTTS voice lifecycle and lazy encoder behavior."""

import hashlib
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from wyoming_vietnamese import clone_worker, local_voices
from wyoming_vietnamese.__main__ import _tts_cache_namespace
from wyoming_vietnamese.config import ServerConfig
from wyoming_vietnamese.tts import get_tts_info
from wyoming_vietnamese.tts_model import (
    EncoderSpec,
    LocalZeroTtsVoice,
    ZeroTtsArtifact,
    normalize_voice_id,
)


def _config(root: Path, voices: str = "home, maichi") -> ServerConfig:
    """Use a temporary read-only input layout and model volume."""
    return ServerConfig.from_env(
        {
            "TTS_ENGINE": "zerotts",
            "TTS_VOICE": voices,
            "DOWNLOAD_DIR": str(root),
            "ZEROTTS_VOICES_DIR": str(root / "voices"),
        }
    )


def _embedding(value: float = 1) -> np.ndarray:
    """Create an embedding with the pinned voice encoder shape."""
    return np.full((1, 10, 768), value, dtype=np.float32)


def test_presets_do_not_resolve_local_files(tmp_path: Path) -> None:
    """Skip folder discovery and worker setup for preset-only configurations."""
    with (
        patch.object(local_voices, "find_local_voices") as find,
        patch.dict("sys.modules", {"slugify": None}),
    ):
        assert _config(tmp_path, "maichi").tts_voices[0].id == "maichi"
        assert ServerConfig.from_env({}).tts_engine == "nghitts"
        find.assert_not_called()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Đức Anh", "duc-anh"),
        ("Trợ lý phòng khách", "tro-ly-phong-khach"),
        ("Minh__Anh (01)", "minh-anh-01"),
        ("123,456", "123-456"),
        ("张伟", "zhang-wei"),
        ("🎙️", ""),
    ],
)
def test_voice_slug(name: str, expected: str) -> None:
    """Preserve Vietnamese IDs, transliterate other scripts and reject empty slugs."""
    assert normalize_voice_id(name) == expected
    assert normalize_voice_id(expected) == expected


def test_normalized_sources_and_legacy_pack(tmp_path: Path) -> None:
    """Resolve accented file names and imported directories while preserving original paths."""
    folder = tmp_path / "voices"
    imported = folder / "Giọng Mẹ" / "voice.npz"
    imported.parent.mkdir(parents=True)
    np.savez(imported, voice_emb=_embedding())
    recording = folder / "Đặng  Minh_Anh (01).M4A"
    recording.write_bytes(b"sample")
    config = _config(tmp_path, "ĐẶNG_Minh--Anh_01, giong-me, maichi")
    assert [v.id for v in config.tts_voices] == ["dang-minh-anh-01", "giong-me", "maichi"]
    first = config.tts_voices[0]
    assert isinstance(first, LocalZeroTtsVoice)
    assert first.recording == recording
    assert first.pack.name == "dang-minh-anh-01.npz"
    legacy = tmp_path / "zerotts-voices/dang_minh_anh_01.npz"
    clone_worker._save_pack(legacy, _embedding(), local_voices.recording_key(recording))
    recording.unlink()
    saved = _config(tmp_path, "dang-minh-anh-01, giong-me")
    with patch.object(local_voices, "_run_worker") as worker:
        prepared = local_voices.prepare_local_voices(saved.tts_voices, tmp_path, True, 1)
        assert [v.id for v in prepared] == ["dang-minh-anh-01", "giong-me"]
        worker.assert_not_called()


def test_normalization_collisions(tmp_path: Path) -> None:
    """Never choose between ambiguous sources or accept repeated normalized selectors."""
    folder = tmp_path / "voices"
    folder.mkdir()
    (folder / "Đức Anh.wav").touch()
    (folder / "duc__anh.MP3").touch()
    with pytest.raises(ValueError, match="Multiple sources for voice 'duc-anh'"):
        _config(tmp_path, "duc-anh")
    with pytest.raises(ValueError, match="duplicate"):
        _config(tmp_path, "Đức_Anh,duc-anh")
    with pytest.raises(ValueError, match="1-64"):
        _config(tmp_path, "---")
    with pytest.raises(ValueError, match="1-64"):
        _config(tmp_path, "a" * 65)


def test_refresh_and_offline_reuse(tmp_path: Path) -> None:
    """Invalidate synthesis cache only for changed embeddings and retain a source-free pack."""
    source = tmp_path / "voices/home.m4a"
    source.parent.mkdir()
    source.write_bytes(b"first")
    config = _config(tmp_path)
    values = iter([1, 2, 2])

    def worker(models: Path, offline: bool, threads: int, jobs: list[tuple[str, str, str]]) -> None:
        assert len(jobs) == 1
        _, pack, key = jobs[0]
        clone_worker._save_pack(Path(pack), _embedding(next(values)), key)

    with patch.object(local_voices, "_run_worker", side_effect=worker) as run:
        first = local_voices.prepare_local_voices(config.tts_voices, tmp_path, False, 2)
        assert isinstance(first[0], LocalZeroTtsVoice)
        assert first[0].embedding == _embedding().tobytes()
        info = get_tts_info(first, engine="zerotts")
        assert [v.name for v in info.tts[0].voices] == ["home", "Mai Chi"]
        assert local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 2) == first
        run.assert_called_once()
        source.write_bytes(b"other")
        changed = local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 2)
        assert _tts_cache_namespace(config, first) != _tts_cache_namespace(config, changed)
        first[0].pack.write_bytes(b"corrupt")
        assert local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 2) == changed
        source.unlink()
        saved = local_voices.prepare_local_voices(
            _config(tmp_path, "home").tts_voices, tmp_path, True, 2
        )
        assert saved[0].artifacts == changed[0].artifacts
        assert run.call_count == 3


def test_imported_pack_and_unsafe_sources(tmp_path: Path) -> None:
    """Import standard NPZ packs without downloads and reject ambiguous or invalid inputs."""
    with pytest.raises(ValueError, match="Unknown TTS_VOICE"):
        _config(tmp_path)
    with pytest.raises(ValueError, match="must be one of"):
        _config(tmp_path, "../home")
    pack = tmp_path / "voices/home/voice.npz"
    pack.parent.mkdir(parents=True)
    np.savez(pack, voice_emb=_embedding(), n_voice_queries=10)
    config = _config(tmp_path)
    with patch.object(local_voices, "_run_worker") as run:
        local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 1)
        run.assert_not_called()
    for invalid in (_embedding(np.nan), _embedding(0), _embedding().reshape(-1), np.ones(10)):
        np.savez(pack, voice_emb=invalid)
        with pytest.raises(ValueError, match="Invalid ZeroTTS pack"):
            local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 1)
    source = tmp_path / "voices/home.wav"
    source.touch()
    with pytest.raises(ValueError, match="Multiple sources"):
        _config(tmp_path)
    source.unlink()
    source.symlink_to(pack)
    with pytest.raises(ValueError, match="Symlinks"):
        _config(tmp_path)


def test_direct_imported_pack_is_case_insensitive_and_atomic(tmp_path: Path) -> None:
    """Import a direct NPZ pack without downloads and reject a conflicting saved pack."""
    folder = tmp_path / "voices"
    folder.mkdir()
    pack = folder / "Ngọc Huyền.NPZ"
    with pack.open("wb") as stream:
        np.savez(stream, voice_emb=_embedding(), n_voice_queries=10)
    config = _config(tmp_path, "ngoc-huyen")
    voice = config.tts_voices[0]
    assert isinstance(voice, LocalZeroTtsVoice)
    assert voice.pack == pack
    assert voice.recording is None
    with patch.object(local_voices, "_run_worker") as run:
        prepared = local_voices.prepare_local_voices(config.tts_voices, tmp_path, True, 1)
        run.assert_not_called()
    assert isinstance(prepared[0], LocalZeroTtsVoice)
    assert prepared[0].embedding == _embedding().tobytes()
    saved = tmp_path / "zerotts-voices/ngoc-huyen.npz"
    saved.parent.mkdir(exist_ok=True)
    np.savez(saved, voice_emb=_embedding(), n_voice_queries=10)
    with pytest.raises(ValueError, match="conflicts with saved pack"):
        _config(tmp_path, "ngoc-huyen")


def test_worker_shares_encoders_and_preserves_previous_pack(tmp_path: Path) -> None:
    """Use one cloner per batch and never overwrite a good pack with bad output."""
    source = tmp_path / "home.wav"
    source.write_bytes(b"sample")
    pack = tmp_path / "home.npz"
    job = [str(source), str(pack), local_voices.recording_key(source)]
    cloner = Mock()
    cloner.encode_wav.side_effect = [(_embedding(), None), (_embedding(np.nan), None)]
    payload = json.dumps([str(tmp_path), True, 2, [job, job]])
    with (
        patch("sys.stdin", io.StringIO(payload)),
        patch.object(clone_worker, "_load_cloner", return_value=cloner) as load,
        patch.object(clone_worker, "_decode"),
        pytest.raises(ValueError, match="finite"),
    ):
        clone_worker.main()
    load.assert_called_once_with(tmp_path, True, 2)
    assert local_voices._read_pack(pack) == (_embedding().tobytes(), job[2])


def test_worker_rejects_recording_changed_during_encoding(tmp_path: Path) -> None:
    """Keep the previous pack if the recording changes while the encoder runs."""
    source = tmp_path / "home.wav"
    source.write_bytes(b"original")
    pack = tmp_path / "home.npz"
    pack.write_bytes(b"previous")
    job = [str(source), str(pack), local_voices.recording_key(source)]

    def encode(_wav: np.ndarray) -> tuple[np.ndarray, None]:
        """Simulate replacing the recording during inference."""
        source.write_bytes(b"modified")
        return _embedding(), None

    payload = json.dumps([str(tmp_path), True, 2, [job]])
    with (
        patch("sys.stdin", io.StringIO(payload)),
        patch.object(clone_worker, "_load_cloner", return_value=Mock(encode_wav=encode)),
        patch.object(clone_worker, "_decode"),
        pytest.raises(ValueError, match="changed during encoding"),
    ):
        clone_worker.main()
    assert pack.read_bytes() == b"previous"


def test_encoder_download_is_pinned_and_lazy(tmp_path: Path) -> None:
    """Use verified local encoders without any Hub checks and reject a bad download."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    asset = snapshot / "model"
    asset.write_bytes(b"weights")
    spec = EncoderSpec("repo", "revision", (ZeroTtsArtifact("model", "model", "invalid"),))
    with patch.object(clone_worker, "_sync_repo", return_value=snapshot) as sync:
        with pytest.raises(RuntimeError, match="invalid cloning asset"):
            clone_worker._ensure_files(tmp_path, spec, True)
        sync.assert_called_once_with("repo", True, revision="revision", allow_patterns=["model"])
        digest = hashlib.sha256(asset.read_bytes()).hexdigest()
        spec = EncoderSpec("repo", "revision", (ZeroTtsArtifact("model", "model", digest),))
        clone_worker._ensure_files(tmp_path, spec, False)
        sync.reset_mock()
        clone_worker._ensure_files(tmp_path, spec, True)
        sync.assert_not_called()


def test_encoder_download_replaces_corrupt_target_with_matching_metadata(
    tmp_path: Path,
) -> None:
    """Replace an invalid target even when its size and mtime match the snapshot."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    source = snapshot / "model"
    source.write_bytes(b"weights")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    spec = EncoderSpec("repo", "revision", (ZeroTtsArtifact("model", "model", digest),))
    target = tmp_path / "model"
    target.write_bytes(b"corrupt")
    source_stat = source.stat()
    os.utime(target, ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns))
    assert target.stat().st_size == source.stat().st_size
    assert target.stat().st_mtime_ns == source.stat().st_mtime_ns

    with patch.object(clone_worker, "_sync_repo", return_value=snapshot) as sync:
        clone_worker._ensure_files(tmp_path, spec, True)
        sync.assert_called_once_with("repo", True, revision="revision", allow_patterns=["model"])

    assert target.read_bytes() == b"weights"


def test_decode_bounds_and_worker_threads(tmp_path: Path) -> None:
    """Limit the worker's CPU budget and reject silent or short input before model loading."""
    with patch.object(subprocess, "run") as run:
        local_voices._run_worker(tmp_path, True, 32, [])
        assert json.loads(run.call_args.kwargs["input"])[2] == 4
        assert run.call_args.kwargs["timeout"] > 0
        for samples in (np.zeros(144000), np.ones(100)):
            run.return_value.stdout = samples.astype(np.float32).tobytes()
            with pytest.raises(ValueError, match="clean speech"):
                clone_worker._decode(tmp_path / "voice.wav")


def test_decode_accepts_codec_padding_and_rejects_overlong_audio(tmp_path: Path) -> None:
    """Trim bounded AAC padding to 30 s while still rejecting longer recordings."""
    with patch.object(subprocess, "run") as run:
        padded = np.ones(30 * 48000 + 768, dtype=np.float32)
        run.return_value.stdout = padded.tobytes()
        decoded = clone_worker._decode(tmp_path / "voice.m4a")
        assert decoded.size == 30 * 48000
        assert run.call_args.args[0][run.call_args.args[0].index("-t") + 1] == "31"
        limit = np.ones(30 * 48000 + 4800, dtype=np.float32)
        run.return_value.stdout = limit.tobytes()
        assert clone_worker._decode(tmp_path / "limit.wav").size == 30 * 48000
        for samples in (30 * 48000 + 4801, 31 * 48000):
            run.return_value.stdout = np.ones(samples, dtype=np.float32).tobytes()
            with pytest.raises(ValueError, match="clean speech"):
                clone_worker._decode(tmp_path / "long.wav")


def test_pack_rejects_oversized_array_header(tmp_path: Path) -> None:
    """Reject a tiny NPY member declaring a huge allocation before NumPy loads it."""
    member = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        member, {"descr": "<f4", "fortran_order": False, "shape": (10**10,)}
    )
    pack = tmp_path / "voice.npz"
    with zipfile.ZipFile(pack, "w") as archive:
        archive.writestr("voice_emb.npy", member.getvalue())
    with pytest.raises(ValueError, match="Unexpected NPY layout"):
        local_voices._read_pack(pack)
