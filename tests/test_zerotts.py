"""Unit and integration tests for ZeroTTS GGML runtime engine."""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np
import pytest

from wyoming_vietnamese.const import (
    ZEROTTS_SOURCE_COMMIT,
    TtsEngine,
    ZeroTtsAudio,
    ZeroTtsCodebook,
    ZeroTtsEnv,
    ZeroTtsFile,
    ZeroTtsVariant,
)
from wyoming_vietnamese.cpu import (
    _AVX2_CPU_FLAGS,
    _AVX512_CPU_FLAGS,
    _AVX_CPU_FLAGS,
    _SSE4_CPU_FLAGS,
    can_host_execute_variant,
    detect_cpu_variant,
    get_host_cpu_flags,
    get_supported_variants_for_host,
)
from wyoming_vietnamese.errors import SynthesisOutputLimitError, SynthesisTextLimitError
from wyoming_vietnamese.tts import warm_up_tts
from wyoming_vietnamese.tts_model import ZEROTTS_VOICES
from wyoming_vietnamese.zerotts_engine import (
    _BUSY_WAIT_SLICE_SECONDS,
    _ZEROTTS_RUNTIME_DEPENDENCIES,
    ZeroTtsGgmlEngine,
    _build_zerotts_ggml_lib,
    _load_zerotts_candidate,
    _PendingContextCleanup,
    _unload_cdll,
    _ZeroTtsHParams,
    get_zerotts_candidate_lib_paths,
    resolve_zerotts_ggml_lib,
    resolve_zerotts_thread_budget,
)


@pytest.fixture(autouse=True)
def _clear_zerotts_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear ambient ZeroTTS environment variables before test execution."""
    monkeypatch.delenv(ZeroTtsEnv.CODEC_THREADS, raising=False)
    monkeypatch.delenv(ZeroTtsEnv.GGML_THREADS, raising=False)
    monkeypatch.delenv(ZeroTtsEnv.MAX_CODEBOOKS, raising=False)
    monkeypatch.delenv(ZeroTtsEnv.QUALITY, raising=False)


@pytest.mark.parametrize("native", [False, True])
def test_build_zerotts_ggml_lib_success(tmp_path: Path, native: bool) -> None:
    """Test _build_zerotts_ggml_lib executes build commands and locates output."""
    target_dir = tmp_path / "lib"
    executed_commands: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        executed_commands.append(cmd)
        if "g++" in cmd[0]:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"ELF_FAKE")
        return Mock(returncode=0)

    mock_cmake_proc = Mock()
    mock_cmake_proc.communicate.return_value = (b"", b"")
    mock_cmake_proc.returncode = 0
    mock_cmake_proc.pid = 12345

    with (
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc) as mock_popen,
        patch("tools.build_zerotts.ctypes.CDLL") as mock_cdll,
    ):
        result = _build_zerotts_ggml_lib(target_dir, native=native)
        mock_popen.assert_called_once()
        popen_args, popen_kwargs = mock_popen.call_args
        assert popen_args[0][:2] == ["cmake", "--build"]
        assert popen_kwargs.get("start_new_session") is True
        assert result.is_file()
        assert result.name == ZeroTtsFile.LIBZEROTTS_SO
        assert result.parent == target_dir
        assert any("checkout" in cmd and ZEROTTS_SOURCE_COMMIT in cmd for cmd in executed_commands)
        cmake_configure_cmd = next(
            cmd for cmd in executed_commands if "cmake" in cmd[0] and "-B" in cmd
        )
        if native:
            assert "-DGGML_NATIVE=ON" in cmake_configure_cmd
            assert "-DGGML_NATIVE=OFF" not in cmake_configure_cmd
        else:
            assert "-DGGML_NATIVE=OFF" in cmake_configure_cmd
            assert "-DGGML_NATIVE_DEFAULT=OFF" in cmake_configure_cmd
            assert "-DGGML_AVX2=OFF" in cmake_configure_cmd
            assert "-DGGML_AVX512=OFF" in cmake_configure_cmd
        assert "-DCMAKE_BUILD_RPATH=$ORIGIN" in cmake_configure_cmd
        assert "-DCMAKE_INSTALL_RPATH=$ORIGIN" in cmake_configure_cmd
        mock_cdll.assert_called_once()
        verified_path = Path(mock_cdll.call_args[0][0])
        assert verified_path.name == ZeroTtsFile.LIBZEROTTS_SO
        assert "stage" in verified_path.parts


def test_build_zerotts_ggml_lib_missing_local_source_raises(tmp_path: Path) -> None:
    """Test build fails when local zerotts.cpp is missing."""
    target_dir = tmp_path / "lib"

    mock_cmake_proc = Mock()
    mock_cmake_proc.communicate.return_value = (b"", b"")
    mock_cmake_proc.returncode = 0
    mock_cmake_proc.pid = 12345

    with (
        patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=0)) as mock_run,
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_SOURCE", tmp_path / "missing_zerotts.cpp"),
        pytest.raises(FileNotFoundError, match=r"Local ZeroTTS C\+\+ source not found at"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    mock_cmake_proc.communicate.assert_not_called()
    assert all("cmake" not in c.args[0] for c in mock_run.call_args_list)
    assert all("-shared" not in c.args[0] for c in mock_run.call_args_list)
    assert not (target_dir / ZeroTtsFile.LIBZEROTTS_SO).exists()


def test_build_zerotts_ggml_lib_missing_base_commit_raises(tmp_path: Path) -> None:
    """Test build fails when local ZEROTTS_BASE_COMMIT is missing."""
    target_dir = tmp_path / "lib"
    fake_cpp = tmp_path / "zerotts.cpp"
    fake_cpp.write_bytes(b"// fake")

    mock_cmake_proc = Mock()
    mock_cmake_proc.communicate.return_value = (b"", b"")
    mock_cmake_proc.returncode = 0
    mock_cmake_proc.pid = 12345

    with (
        patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=0)) as mock_run,
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_SOURCE", fake_cpp),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_BASE_COMMIT", tmp_path / "missing_commit"),
        pytest.raises(FileNotFoundError, match="Missing"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    mock_cmake_proc.communicate.assert_not_called()
    assert all("cmake" not in c.args[0] for c in mock_run.call_args_list)
    assert all("-shared" not in c.args[0] for c in mock_run.call_args_list)
    assert not (target_dir / ZeroTtsFile.LIBZEROTTS_SO).exists()


def test_build_zerotts_ggml_lib_mismatched_base_commit_raises(tmp_path: Path) -> None:
    """Test build fails when local zerotts base commit mismatches requested commit."""
    target_dir = tmp_path / "lib"
    fake_cpp = tmp_path / "zerotts.cpp"
    fake_cpp.write_bytes(b"// fake")
    fake_base = tmp_path / "ZEROTTS_BASE_COMMIT"
    fake_base.write_text("0000000000000000000000000000000000000000\n", encoding="utf-8")

    mock_cmake_proc = Mock()
    mock_cmake_proc.communicate.return_value = (b"", b"")
    mock_cmake_proc.returncode = 0
    mock_cmake_proc.pid = 12345

    with (
        patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=0)) as mock_run,
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_SOURCE", fake_cpp),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_BASE_COMMIT", fake_base),
        pytest.raises(RuntimeError, match="does not match requested commit"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    mock_cmake_proc.communicate.assert_not_called()
    assert all("cmake" not in c.args[0] for c in mock_run.call_args_list)
    assert all("-shared" not in c.args[0] for c in mock_run.call_args_list)
    assert not (target_dir / ZeroTtsFile.LIBZEROTTS_SO).exists()


def test_build_zerotts_ggml_lib_import_error_calls_script(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib falls back to subprocess when module import fails."""
    target_dir = tmp_path / "lib"
    fake_lib = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    with (
        patch.dict("sys.modules", {"tools.build_zerotts": None}),
        patch("wyoming_vietnamese.zerotts_engine.Path.is_file", return_value=True),
        patch(
            "wyoming_vietnamese.zerotts_engine._run_zerotts_build_script",
            return_value=fake_lib,
        ) as mock_run_script,
    ):
        result = _build_zerotts_ggml_lib(target_dir, variant=ZeroTtsVariant.AVX2)
        assert result == fake_lib
        mock_run_script.assert_called_once()


def test_build_zerotts_ggml_lib_publish_subdir(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib forwards publish_subdir to build_zerotts_ggml_lib."""
    target_dir = tmp_path / "lib"
    fake_lib = target_dir / ZeroTtsVariant.AVX2 / ZeroTtsFile.LIBZEROTTS_SO
    with patch(
        "tools.build_zerotts.build_zerotts_ggml_lib",
        return_value=fake_lib,
    ) as mock_build:
        result = _build_zerotts_ggml_lib(
            target_dir, variant=ZeroTtsVariant.AVX2, publish_subdir=True
        )
        assert result == fake_lib
        assert mock_build.call_args[1]["publish_subdir"] is True


def test_build_zerotts_ggml_lib_import_error_missing_script(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib raises RuntimeError if fallback build script is missing."""
    target_dir = tmp_path / "lib"
    with (
        patch.dict("sys.modules", {"tools.build_zerotts": None}),
        patch("wyoming_vietnamese.zerotts_engine.Path.is_file", return_value=False),
        pytest.raises(RuntimeError, match=r"tools/build_zerotts\.py not found"),
    ):
        _build_zerotts_ggml_lib(target_dir)


def test_build_zerotts_ggml_lib_loadability_failure(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib raises RuntimeError when runtime loadability check fails."""
    target_dir = tmp_path / "lib"

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        if "g++" in cmd[0]:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"ELF_FAKE")
        return Mock(returncode=0)

    mock_cmake_proc = Mock(communicate=Mock(return_value=(b"", b"")), returncode=0, pid=12345)
    with (
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch(
            "tools.build_zerotts.ctypes.CDLL",
            side_effect=OSError("libggml-cpu.so.0: cannot open shared object file"),
        ),
        pytest.raises(RuntimeError, match="failed runtime loadability check"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    assert not (target_dir / ZeroTtsFile.LIBZEROTTS_SO).exists()


def test_build_zerotts_ggml_lib_preserves_existing_artifacts_on_loadability_failure(
    tmp_path: Path,
) -> None:
    """Test existing valid target_dir artifacts are preserved when loadability check fails."""
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)
    existing_lib = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    existing_lib.write_bytes(b"OLD_VALID_LIB")
    existing_ggml = target_dir / "libggml-cpu.so.0.1.0"
    existing_ggml.write_bytes(b"OLD_VALID_GGML")

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        if "g++" in cmd[0]:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"NEW_BROKEN_LIB")
        return Mock(returncode=0)

    mock_cmake_proc = Mock(communicate=Mock(return_value=(b"", b"")), returncode=0, pid=12345)
    with (
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch(
            "tools.build_zerotts.ctypes.CDLL",
            side_effect=OSError("symbol not found"),
        ),
        pytest.raises(RuntimeError, match="failed runtime loadability check"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    assert existing_lib.read_bytes() == b"OLD_VALID_LIB"
    assert existing_ggml.read_bytes() == b"OLD_VALID_GGML"


def test_build_zerotts_ggml_lib_preserves_existing_artifacts_on_compile_failure(
    tmp_path: Path,
) -> None:
    """Test existing valid target_dir artifacts are preserved when compilation fails."""
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)
    existing_lib = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    existing_lib.write_bytes(b"OLD_VALID_LIB")

    with (
        patch(
            "tools.build_zerotts.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, ["g++"]),
        ),
        pytest.raises(RuntimeError, match="Failed to build ZeroTTS GGML shared library"),
    ):
        _build_zerotts_ggml_lib(target_dir)

    assert existing_lib.read_bytes() == b"OLD_VALID_LIB"


def test_resolve_zerotts_ggml_lib_cannot_select_failed_build_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib does not find partially built output after build failure."""
    target_dir = tmp_path / "lib"
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        if "g++" in cmd[0]:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"NEW_BROKEN_LIB")
        return Mock(returncode=0)

    mock_cmake_proc = Mock(communicate=Mock(return_value=(b"", b"")), returncode=0, pid=12345)
    with (
        patch(
            "wyoming_vietnamese.zerotts_engine._build_zerotts_ggml_lib",
            side_effect=lambda *_args, **_kwargs: _build_zerotts_ggml_lib(target_dir),
        ),
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch(
            "tools.build_zerotts.ctypes.CDLL",
            side_effect=OSError("symbol lookup error"),
        ),
        pytest.raises(RuntimeError, match="failed runtime loadability check"),
    ):
        resolve_zerotts_ggml_lib()

    assert not (target_dir / ZeroTtsFile.LIBZEROTTS_SO).exists()


def test_publish_libraries_dependency_order(tmp_path: Path) -> None:
    """Test _publish_libraries publishes dependencies and relative symlinks cleanly."""
    from tools.build_zerotts import _publish_libraries

    staging_dir = tmp_path / "stage"
    staging_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "target"

    real_ggml = staging_dir / "libggml-cpu.so.0.1.0"
    real_ggml.write_bytes(b"GGML_BYTES")

    link_ggml = staging_dir / "libggml-cpu.so.0"
    link_ggml.symlink_to("libggml-cpu.so.0.1.0")

    zerotts_lib = staging_dir / ZeroTtsFile.LIBZEROTTS_SO
    zerotts_lib.write_bytes(b"ZEROTTS_BYTES")

    _publish_libraries(staging_dir, target_dir)

    pub_real = target_dir / "libggml-cpu.so.0.1.0"
    pub_link = target_dir / "libggml-cpu.so.0"
    pub_zerotts = target_dir / ZeroTtsFile.LIBZEROTTS_SO

    assert pub_real.is_file()
    assert pub_real.read_bytes() == b"GGML_BYTES"
    assert pub_link.is_symlink()
    assert pub_link.read_bytes() == b"GGML_BYTES"
    assert pub_zerotts.is_file()
    assert pub_zerotts.read_bytes() == b"ZEROTTS_BYTES"


def test_publish_libraries_rollback_on_failure(tmp_path: Path) -> None:
    """Test _publish_libraries restores old files and removes newly published files on failure."""
    from tools.build_zerotts import _publish_libraries

    staging_dir = tmp_path / "stage"
    staging_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Pre-existing file in target_dir that should be restored
    existing_file = target_dir / "libggml-cpu.so.0.1.0"
    existing_file.write_bytes(b"OLD_GGML_BYTES")

    # Staging files
    staged_ggml = staging_dir / "libggml-cpu.so.0.1.0"
    staged_ggml.write_bytes(b"NEW_GGML_BYTES")

    staged_zerotts = staging_dir / ZeroTtsFile.LIBZEROTTS_SO
    staged_zerotts.write_bytes(b"NEW_ZEROTTS_BYTES")

    from tools.build_zerotts import _publish_single_file as real_publish

    def fake_publish_single_file(src: Path, dst_dir: Path) -> None:
        if src.name == ZeroTtsFile.LIBZEROTTS_SO:
            raise OSError("Simulated disk error during libzerotts publication")
        real_publish(src, dst_dir)

    with (
        patch("tools.build_zerotts._publish_single_file", side_effect=fake_publish_single_file),
        pytest.raises(OSError, match="Simulated disk error"),
    ):
        _publish_libraries(staging_dir, target_dir)

    assert existing_file.is_file()
    assert existing_file.read_bytes() == b"OLD_GGML_BYTES"
    published_zerotts = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    assert not published_zerotts.exists()


def test_publish_libraries_rollback_on_system_exit(tmp_path: Path) -> None:
    """Test _publish_libraries restores old files and cleans published files on SystemExit."""
    from tools.build_zerotts import _publish_libraries

    staging_dir = tmp_path / "stage"
    staging_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True, exist_ok=True)

    existing_file = target_dir / "libggml-cpu.so.0.1.0"
    existing_file.write_bytes(b"OLD_GGML_BYTES")

    staged_ggml = staging_dir / "libggml-cpu.so.0.1.0"
    staged_ggml.write_bytes(b"NEW_GGML_BYTES")

    staged_zerotts = staging_dir / ZeroTtsFile.LIBZEROTTS_SO
    staged_zerotts.write_bytes(b"NEW_ZEROTTS_BYTES")

    from tools.build_zerotts import _publish_single_file as real_publish

    def fake_publish_single_file(src: Path, dst_dir: Path) -> None:
        if src.name == ZeroTtsFile.LIBZEROTTS_SO:
            raise SystemExit(143)
        real_publish(src, dst_dir)

    with (
        patch("tools.build_zerotts._publish_single_file", side_effect=fake_publish_single_file),
        pytest.raises(SystemExit) as exc_info,
    ):
        _publish_libraries(staging_dir, target_dir)

    assert exc_info.value.code == 143
    assert existing_file.is_file()
    assert existing_file.read_bytes() == b"OLD_GGML_BYTES"
    published_zerotts = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    assert not published_zerotts.exists()


def test_publish_single_file_handles_exdev_fallback(tmp_path: Path) -> None:
    """Test _publish_single_file falls back to copying when EXDEV error is encountered."""
    from tools.build_zerotts import _publish_single_file

    staged_file = tmp_path / "stage" / "libsample.so"
    staged_file.parent.mkdir(parents=True, exist_ok=True)
    staged_file.write_bytes(b"SAMPLE_BYTES")

    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True, exist_ok=True)

    orig_replace = Path.replace

    def fake_replace(self: Path, target: Path | str) -> Path:
        if self == staged_file:
            err = OSError("Invalid cross-device link")
            err.errno = 18
            raise err
        return orig_replace(self, target)

    with patch.object(Path, "replace", fake_replace):
        _publish_single_file(staged_file, target_dir)

    published = target_dir / "libsample.so"
    assert published.is_file()
    assert published.read_bytes() == b"SAMPLE_BYTES"


def test_build_zerotts_ggml_lib_failure(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib raises RuntimeError when subprocess fails."""
    target_dir = tmp_path / "lib"
    with (
        patch(
            "tools.build_zerotts.subprocess.run",
            side_effect=Exception("compiler not found"),
        ),
        pytest.raises(RuntimeError, match="Failed to build ZeroTTS GGML shared library"),
    ):
        _build_zerotts_ggml_lib(target_dir)


def test_build_zerotts_ggml_lib_called_process_error_includes_output(
    tmp_path: Path,
) -> None:
    """Test _build_zerotts_ggml_lib includes stderr and stdout when CalledProcessError occurs."""
    target_dir = tmp_path / "lib"
    cpe = subprocess.CalledProcessError(
        returncode=2,
        cmd=["g++", "-shared"],
        output=b"compiling zerotts.cpp\n",
        stderr=b"fatal error: ggml.h missing\n",
    )
    with (
        patch("tools.build_zerotts.subprocess.run", side_effect=cpe),
        pytest.raises(RuntimeError) as exc_info,
    ):
        _build_zerotts_ggml_lib(target_dir)

    err_str = str(exc_info.value)
    assert "Failed to build ZeroTTS GGML shared library" in err_str
    assert "compiling zerotts.cpp" in err_str
    assert "fatal error: ggml.h missing" in err_str


def test_format_process_error_variants() -> None:
    """Test _format_process_error formats string and bytes outputs correctly."""
    from tools.build_zerotts import _format_process_error

    err_str = subprocess.CalledProcessError(
        returncode=1,
        cmd="git clone",
        output="cloning output",
        stderr="network timeout",
    )
    formatted = _format_process_error(err_str)
    assert "cloning output" in formatted
    assert "network timeout" in formatted

    err_empty = subprocess.CalledProcessError(
        returncode=1,
        cmd="make",
        output=None,
        stderr=b"",
    )
    formatted_empty = _format_process_error(err_empty)
    assert "Standard output" not in formatted_empty
    assert "Standard error" not in formatted_empty


def test_build_zerotts_ggml_lib_missing_output(tmp_path: Path) -> None:
    """Test _build_zerotts_ggml_lib raises FileNotFoundError when binary is missing."""
    target_dir = tmp_path / "lib"
    mock_cmake_proc = Mock(communicate=Mock(return_value=(b"", b"")), returncode=0, pid=12345)
    with (
        patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=0)),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        pytest.raises(FileNotFoundError, match="not found after build"),
    ):
        _build_zerotts_ggml_lib(target_dir)


@pytest.mark.parametrize(
    ("extra_args", "expected_native"),
    [([], False), (["--native"], True)],
)
def test_build_zerotts_cli_main_success(
    tmp_path: Path,
    extra_args: list[str],
    expected_native: bool,
) -> None:
    """Test tools.build_zerotts.main parses arguments and returns 0 on success."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    fake_lib = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir), *extra_args]),
        patch("tools.build_zerotts.build_zerotts_ggml_lib", return_value=fake_lib) as mock_build,
    ):
        exit_code = build_zerotts_main()
        assert exit_code == 0
        mock_build.assert_called_once()
        _, kwargs = mock_build.call_args
        assert kwargs.get("native") is expected_native


def test_build_zerotts_cli_main_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test tools.build_zerotts.main handles build failure and returns 1."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir)]),
        patch(
            "tools.build_zerotts.build_zerotts_ggml_lib",
            side_effect=RuntimeError("build failed"),
        ),
    ):
        exit_code = build_zerotts_main()
        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Error building ZeroTTS GGML library: build failed" in captured.err


def test_resolve_zerotts_ggml_lib_custom_path(tmp_path: Path) -> None:
    """Test resolve_zerotts_ggml_lib uses custom_lib_path if provided."""
    custom_so = tmp_path / "custom_libzerotts.so"
    custom_so.write_bytes(b"ELF")

    fake_cdll = MagicMock()
    with patch(
        "wyoming_vietnamese.zerotts_engine.ctypes.CDLL", return_value=fake_cdll
    ) as mock_cdll:
        lib = resolve_zerotts_ggml_lib(custom_lib_path=custom_so)
        assert lib is fake_cdll
        mock_cdll.assert_called_once_with(str(custom_so.resolve()))


def test_resolve_zerotts_ggml_lib_env_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test resolve_zerotts_ggml_lib uses ZEROTTS_LIB_PATH environment variable."""
    env_so = tmp_path / "env_libzerotts.so"
    env_so.write_bytes(b"ELF")
    monkeypatch.setenv("ZEROTTS_LIB_PATH", str(env_so))

    fake_cdll = MagicMock()
    with patch("wyoming_vietnamese.zerotts_engine.ctypes.CDLL", return_value=fake_cdll):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_cdll


def test_resolve_zerotts_ggml_lib_load_failure(tmp_path: Path) -> None:
    """Test resolve_zerotts_ggml_lib raises RuntimeError when ctypes.CDLL fails."""
    custom_so = tmp_path / "broken.so"
    custom_so.write_bytes(b"ELF")
    fake_built = tmp_path / ZeroTtsFile.LIBZEROTTS_SO
    fake_built.write_bytes(b"ELF")

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine._build_zerotts_ggml_lib",
            return_value=fake_built,
        ),
        patch("wyoming_vietnamese.zerotts_engine.ctypes.CDLL", side_effect=OSError("invalid ELF")),
        pytest.raises(RuntimeError, match=r"Failed to load libzerotts\.so"),
    ):
        resolve_zerotts_ggml_lib(custom_lib_path=custom_so)


def test_zerotts_engine_validation_errors(tmp_path: Path) -> None:
    """Test ZeroTtsGgmlEngine constructor enforces required inputs."""
    gguf_path = tmp_path / ZeroTtsFile.DEFAULT_GGUF_MODEL
    voice = ZEROTTS_VOICES[0]

    with pytest.raises(ValueError, match="At least one ZeroTTS voice must be configured"):
        ZeroTtsGgmlEngine(
            model_dir=tmp_path,
            gguf_path=gguf_path,
            voices=(),
        )

    with pytest.raises(FileNotFoundError, match="Missing ZeroTTS GGUF model weights"):
        ZeroTtsGgmlEngine(
            model_dir=tmp_path,
            gguf_path=gguf_path,
            voices=(voice,),
        )


def test_zerotts_engine_missing_codec_meta(tmp_path: Path) -> None:
    """Test that MossCodecDecoder raises FileNotFoundError when metadata is missing."""
    from zerotts.codec import MossCodecDecoder

    codec_dir = tmp_path / "onnx" / "codec"
    codec_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(FileNotFoundError, match=r"codec_browser_onnx_meta\.json"):
        MossCodecDecoder(codec_dir)


def _setup_mock_zerotts_assets(model_dir: Path) -> tuple[Path, Path]:
    """Create directory structure and dummy files for ZeroTTS engine testing."""
    model_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = model_dir / ZeroTtsFile.DEFAULT_GGUF_MODEL
    gguf_path.write_bytes(b"GGUF_TEST")

    config_path = model_dir / "config.json"
    config_path.write_text('{"vocab_size": 1000}', encoding="utf-8")

    for voice_id in ("maichi", "baotrang"):
        voice_dir = model_dir / "voices" / voice_id
        voice_dir.mkdir(parents=True, exist_ok=True)
        emb_data = np.ones((1, 32, 64), dtype=np.float32)
        np.savez(voice_dir / "voice.npz", voice_emb=emb_data)

    codec_dir = model_dir / "onnx" / "codec"
    codec_dir.mkdir(parents=True, exist_ok=True)
    (codec_dir / "codec_browser_onnx_meta.json").write_text("{}", encoding="utf-8")

    return model_dir, gguf_path


def test_zerotts_engine_init_context_failure(tmp_path: Path) -> None:
    """Test ZeroTtsGgmlEngine raises RuntimeError when native init returns null."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = None

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        pytest.raises(RuntimeError, match="Failed to initialize ZeroTTS GGML context"),
    ):
        ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=(ZEROTTS_VOICES[0],),
        )


def test_zerotts_engine_init_releases_context_on_config_error(tmp_path: Path) -> None:
    """Test native context is freed when config initialization fails."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    # Remove config.json to trigger post-context failure
    (model_dir / "config.json").unlink()

    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 999999
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        pytest.raises(FileNotFoundError, match=r"Missing ZeroTTS config\.json"),
    ):
        ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=(ZEROTTS_VOICES[0],),
        )

    fake_cdll.zerotts_free.assert_called_once_with(999999)


def test_zerotts_engine_missing_voice_pack_raises_error(tmp_path: Path) -> None:
    """Test missing voice pack raises FileNotFoundError and frees native context."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    # Delete voice pack for baotrang
    baotrang_voice_file = model_dir / "voices" / "baotrang" / "voice.npz"
    baotrang_voice_file.unlink()

    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 888888
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    fake_tokenizer = Mock(return_value=[1, 2])
    fake_codec = MagicMock()

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", return_value=fake_codec),
        pytest.raises(FileNotFoundError, match=r"Voice pack file not found for baotrang"),
    ):
        ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=(ZEROTTS_VOICES[0], ZEROTTS_VOICES[1]),
        )

    fake_cdll.zerotts_free.assert_called_once_with(888888)


def test_zerotts_engine_mismatched_voice_embedding_size_raises(tmp_path: Path) -> None:
    """Test ZeroTtsGgmlEngine rejects voice embeddings with mismatched element count."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    maichi_voice_file = model_dir / "voices" / "maichi" / "voice.npz"
    np.savez(maichi_voice_file, voice_emb=np.ones(10, dtype=np.float32))

    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 888888
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    fake_tokenizer = Mock(return_value=[1, 2])
    fake_codec = MagicMock()

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", return_value=fake_codec),
        pytest.raises(
            ValueError,
            match=r"Invalid voice embedding size for maichi: expected 2048, got 10",
        ),
    ):
        ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=(ZEROTTS_VOICES[0],),
        )

    fake_cdll.zerotts_free.assert_called_once_with(888888)


def _setup_engine_fixture(
    tmp_path: Path,
    num_threads: int = 2,
    *,
    pipelined: bool | None = None,
    codec_int8: bool | None = None,
    opportunistic: bool = True,
    codec_threads: int | None = None,
    max_codebooks: int | None = None,
) -> tuple[ZeroTtsGgmlEngine, MagicMock, MagicMock, Mock]:
    """Helper creating a test ZeroTtsGgmlEngine with mocked dependencies."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    voices = (ZEROTTS_VOICES[0], ZEROTTS_VOICES[1])

    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 123456

    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    step_counter = {"val": 0}

    def fake_zerotts_begin(
        ctx: object, text_ids: object, text_len: object, voice_emb: object
    ) -> int:
        step_counter["val"] = 0
        return 0

    fake_cdll.zerotts_begin.side_effect = fake_zerotts_begin
    fake_cdll.zerotts_frame.return_value = 0
    fake_cdll.zerotts_advance.return_value = 0

    fake_tokenizer = Mock(return_value=[1, 2, 3])
    fake_stream_decoder = MagicMock()
    fake_stream_decoder.decode_chunk.return_value = np.zeros(960, dtype=np.float32)
    fake_codec = MagicMock()
    fake_codec.streaming_decoder.return_value = fake_stream_decoder

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", return_value=fake_codec),
    ):
        engine = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            num_threads=num_threads,
            pipelined=pipelined,
            codec_int8=codec_int8,
            opportunistic=opportunistic,
            codec_threads=codec_threads,
            max_codebooks=max_codebooks,
        )

    return engine, fake_cdll, fake_stream_decoder, fake_tokenizer


def _pin_pipeline_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the resolved CPU budget to two so pipelining stays enabled on any host."""

    def resolve_two_threads(_configured: int, *, only_physical_cores: bool = False) -> int:
        """Return a fixed two-thread budget."""
        del only_physical_cores
        return 2

    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine.resolve_cpu_threads",
        resolve_two_threads,
    )


def _wait_for(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Wait for a background condition without relying on a short fixed window."""
    deadline = time.monotonic() + timeout
    while not predicate() and not time.monotonic() >= deadline:
        time.sleep(0.005)
    assert predicate()


def test_zerotts_engine_lifecycle_and_inference(tmp_path: Path) -> None:
    """Test full ZeroTtsGgmlEngine lifecycle including voice lookup, inference, and close."""
    engine, fake_cdll, fake_stream_decoder, fake_tokenizer = _setup_engine_fixture(tmp_path)
    voices = (ZEROTTS_VOICES[0], ZEROTTS_VOICES[1])

    assert engine.sample_rate == ZeroTtsAudio.SAMPLE_RATE
    assert engine.chunks_are_sentences is False
    assert "Mai Chi" in engine._preset_voices
    assert "Bảo Trang" in engine._preset_voices

    # Voice embedding resolution
    emb_default = engine._resolve_voice_embedding(None)
    assert emb_default is not None
    assert emb_default.ndim == 1
    emb_by_name = engine._resolve_voice_embedding("Mai Chi")
    assert emb_by_name is not None
    emb_by_id = engine._resolve_voice_embedding("baotrang")
    assert emb_by_id is not None

    with pytest.raises(ValueError, match="Unsupported ZeroTTS voice"):
        engine._resolve_voice_embedding("unknown_voice")

    step_counter = {"val": 0}

    def fake_begin(ctx: object, text_ids: object, text_len: object, voice_emb: object) -> int:
        step_counter["val"] = 0
        return 0

    fake_cdll.zerotts_begin.side_effect = fake_begin

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        step_counter["val"] += 1
        if step_counter["val"] >= 3:
            eoa_ptr = ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int))
            eoa_ptr.contents.value = 1
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame

    # Streaming synthesis
    chunks = list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))
    assert chunks
    assert fake_cdll.zerotts_begin.called
    assert fake_stream_decoder.close.called

    # Empty body tokens report an empty segment before ZeroTTS wraps BOS and EOT.
    fake_tokenizer.return_value = []
    empty_iterator = engine.infer_stream("", voice="Mai Chi")
    assert list(empty_iterator) == []
    assert getattr(empty_iterator, "empty_text", False) is True
    fake_tokenizer.return_value = [1, 2, 3]

    # Multi-voice warmup in ZeroTTS engine
    warm_up_tts(engine, voices=voices, engine=TtsEngine.ZEROTTS)

    # Engine close
    engine.close()
    assert fake_cdll.zerotts_free.called
    assert engine._ctx is None

    # Closed context error
    with pytest.raises(RuntimeError, match="ZeroTTS GGML context is closed"):
        list(engine.infer_stream("Alo"))


def test_zerotts_engine_logs_native_timings_per_segment(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test a finished segment logs native stage timings when debug logging is on."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)

    step_counter = {"val": 0}

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        step_counter["val"] += 1
        if step_counter["val"] >= 2:
            eoa_ptr = ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int))
            eoa_ptr.contents.value = 1
        return 0

    def fake_timings(
        ctx: int,
        text_ms: Any,
        frame_ms: Any,
        advance_ms: Any,
        frames: Any,
    ) -> None:
        text_ms._obj.value = 12.5
        frame_ms._obj.value = 80.0
        advance_ms._obj.value = 20.0
        frames._obj.value = 2

    fake_cdll.zerotts_frame.side_effect = fake_frame
    fake_cdll.zerotts_timings.side_effect = fake_timings

    with caplog.at_level(logging.DEBUG, logger="wyoming_vietnamese.zerotts_engine"):
        chunks = list(engine.infer_stream("Xin chào", voice="Mai Chi"))

    assert chunks
    assert fake_cdll.zerotts_reset_timings.called
    assert "ZeroTTS segment timings" in caplog.text
    assert "text_prefix_ms=12.5" in caplog.text
    assert "frame_ms=80.0" in caplog.text
    assert "advance_ms=20.0" in caplog.text
    assert "frame_ms_per_frame=40.00" in caplog.text


def test_zerotts_engine_skips_native_timings_without_debug(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test the timing counters are not read when debug logging is disabled."""

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int)).contents.value = 1
        return 0

    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    fake_cdll.zerotts_frame.side_effect = fake_frame

    with caplog.at_level(logging.WARNING, logger="wyoming_vietnamese.zerotts_engine"):
        chunks = list(engine.infer_stream("Xin chào", voice="Mai Chi"))

    assert chunks
    fake_cdll.zerotts_timings.assert_not_called()
    assert "ZeroTTS segment timings" not in caplog.text


def test_zerotts_engine_logs_native_timing_deltas_without_reset(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test cumulative counters are logged as per-segment deltas when reset is missing."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path, pipelined=False)
    del fake_cdll.zerotts_reset_timings
    assert not hasattr(fake_cdll, "zerotts_reset_timings")

    counters = {"text": 0.0, "frame": 0.0, "advance": 0.0, "frames": 0}
    segment_frames = {"val": 0}

    def fake_begin(ctx: object, text_ids: object, text_len: object, voice_emb: object) -> int:
        counters["text"] += 5.0
        segment_frames["val"] = 0
        return 0

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        counters["frame"] += 10.0
        counters["frames"] += 1
        segment_frames["val"] += 1
        if segment_frames["val"] >= 1:
            ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int)).contents.value = 1
        return 0

    def fake_advance(ctx: object, codes: object, step: int) -> int:
        counters["advance"] += 3.0
        return 0

    def fake_timings(
        ctx: int,
        text_ms: Any,
        frame_ms: Any,
        advance_ms: Any,
        frames: Any,
    ) -> None:
        text_ms._obj.value = counters["text"]
        frame_ms._obj.value = counters["frame"]
        advance_ms._obj.value = counters["advance"]
        frames._obj.value = counters["frames"]

    fake_cdll.zerotts_begin.side_effect = fake_begin
    fake_cdll.zerotts_frame.side_effect = fake_frame
    fake_cdll.zerotts_advance.side_effect = fake_advance
    fake_cdll.zerotts_timings.side_effect = fake_timings

    with caplog.at_level(logging.DEBUG, logger="wyoming_vietnamese.zerotts_engine"):
        assert list(engine.infer_stream("Xin chào", voice="Mai Chi"))
        assert list(engine.infer_stream("Tạm biệt", voice="Mai Chi"))

    timing_lines = [
        record.getMessage()
        for record in caplog.records
        if "ZeroTTS segment timings" in record.getMessage()
    ]
    assert len(timing_lines) == 2
    for line in timing_lines:
        assert "frames=2" in line
        assert "text_prefix_ms=5.0" in line
        assert "frame_ms=20.0" in line
        assert "advance_ms=3.0" in line
        assert "frame_ms_per_frame=10.00" in line


def test_zerotts_engine_skips_native_timings_when_worker_outlives_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Test timings are not read while a timed-out producer may still write them."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    blocked_event = threading.Event()
    unblock_event = threading.Event()
    call_count = 0

    def slow_execute_frame_step(*args: object, **kwargs: object) -> None:
        nonlocal call_count
        call_count += 1
        if call_count >= 3:
            blocked_event.set()
            unblock_event.wait(timeout=2.0)

    monkeypatch.setattr(engine, "_execute_frame_step", slow_execute_frame_step)

    try:
        with caplog.at_level(logging.DEBUG, logger="wyoming_vietnamese.zerotts_engine"):
            stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
            assert next(stream) is not None
            assert blocked_event.wait(timeout=2.0)
            close = getattr(stream, "close", None)
            assert callable(close)
            close()
            assert engine._busy_worker is not None
            assert engine._busy_worker.is_alive()
    finally:
        unblock_event.set()
        if engine._busy_worker is not None:
            engine._busy_worker.join(timeout=2.0)

    fake_cdll.zerotts_timings.assert_not_called()
    assert "ZeroTTS segment timings" not in caplog.text


def test_zerotts_engine_generation_stops_at_maximum_frames(tmp_path: Path) -> None:
    """Test synthesis surfaces truncation when the frame ceiling is reached without EOA."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    with pytest.raises(SynthesisOutputLimitError):
        list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))
    assert fake_cdll.zerotts_frame.call_count == 1500
    assert fake_cdll.zerotts_advance.call_count == 1500
    assert fake_stream_decoder.close.called


def test_zerotts_engine_token_limit_and_segmentation(tmp_path: Path) -> None:
    """Test token-aware text checks and segmentation stay inside native bounds."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: [1] * (len(text.split()) * 2)

    assert engine.text_token_count("một hai") == 4
    assert engine.max_text_tokens == 510
    long_text = " ".join(["từ"] * 300)
    segments = engine.split_text_by_tokens(long_text)
    assert len(segments) > 1
    assert all(engine.text_token_count(segment) <= engine.max_text_tokens for segment in segments)
    assert " ".join(segments) == long_text

    with pytest.raises(SynthesisTextLimitError):
        engine._prepare_synthesis_session(long_text, None, None)


def test_zerotts_engine_reports_empty_body_before_wrapped_ids(tmp_path: Path) -> None:
    """Test wrapped BOS/EOT IDs alone do not start a native session."""
    engine, fake_cdll, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: []
    fake_tokenizer.return_value = np.asarray([1, 2], dtype=np.int32)

    iterator = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    assert list(iterator) == []
    assert getattr(iterator, "empty_text", False) is True
    fake_cdll.zerotts_begin.assert_not_called()


def test_zerotts_engine_treats_punctuation_only_text_as_empty(tmp_path: Path) -> None:
    """Test punctuation encoded to body IDs is still treated as empty text."""
    engine, fake_cdll, fake_stream_decoder, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: [1, 2, 3]

    iterator = engine.infer_stream_normalized("...", voice="Mai Chi")
    assert list(iterator) == []
    assert getattr(iterator, "empty_text", False) is True
    fake_cdll.zerotts_begin.assert_not_called()
    fake_stream_decoder.close.assert_not_called()


def test_zerotts_engine_cancellation_before_begin_releases_reservation(tmp_path: Path) -> None:
    """Test cancellation before native setup exhausts the stream without starting it."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    stream._stop_event.set()

    with pytest.raises(StopIteration):
        next(stream)
    assert getattr(stream, "empty_text", False) is False
    assert engine._busy_owner is None
    fake_cdll.zerotts_begin.assert_not_called()
    fake_stream_decoder.close.assert_not_called()
    with pytest.raises(StopIteration):
        next(stream)


def test_zerotts_engine_cancellation_after_timing_reset_skips_begin(
    tmp_path: Path,
) -> None:
    """Test cancellation during timing reset avoids starting the native session."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    stop_event = threading.Event()

    def reset_and_cancel(_ctx: object) -> None:
        """Signal cancellation while native timings are reset."""
        stop_event.set()

    fake_cdll.zerotts_reset_timings.side_effect = reset_and_cancel

    with pytest.raises(StopIteration):
        engine._prepare_synthesis_session("Xin chào", None, None, stop_event=stop_event)

    fake_cdll.zerotts_begin.assert_not_called()
    assert engine._busy_owner is None


def test_zerotts_engine_validates_voice_before_empty_body(tmp_path: Path) -> None:
    """Test an unsupported voice is rejected even when the body is empty."""
    engine, fake_cdll, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: []

    iterator = engine.infer_stream_normalized("...", voice="unknown")
    with pytest.raises(ValueError, match="Unsupported ZeroTTS voice"):
        list(iterator)
    fake_cdll.zerotts_begin.assert_not_called()


def test_zerotts_engine_deferred_stream_does_not_retry_failed_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a failed preparation exhausts the stream without retrying it."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    calls = 0

    def failing_prepare(
        text: str,
        voice: str | None,
        seed: int | None,
        owner: object | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        nonlocal calls
        calls += 1
        raise RuntimeError("preparation failed")

    monkeypatch.setattr(engine, "_prepare_synthesis_session", failing_prepare)
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    with pytest.raises(RuntimeError, match="preparation failed"):
        next(stream)
    with pytest.raises(StopIteration):
        next(stream)
    assert calls == 1


def test_zerotts_engine_begin_failure_claims_a_detached_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test preparation claims a context that shutdown detached during begin."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    done = threading.Event()
    owner = object()
    engine._set_busy_worker(threading.current_thread(), done, owner=owner)

    def detach_and_fail(*_args: object, **_kwargs: object) -> int:
        """Detach the context as shutdown would while begin runs."""
        with engine._busy_lock:
            ctx = engine._ctx
            assert ctx is not None
            engine._ctx = None
            engine._busy_owner = None
            engine._busy_worker = None
            engine._busy_done = None
            engine._pending_cleanup = _PendingContextCleanup(ctx, threading.current_thread(), done)
        return -1

    fake_cdll.zerotts_begin.side_effect = detach_and_fail
    monkeypatch.setattr(engine, "_defer_context_cleanup", lambda _record: None)

    with pytest.raises(RuntimeError, match="zerotts_begin failed"):
        engine._prepare_synthesis_session("Xin chào", None, None, owner=owner)

    assert done.is_set()
    assert engine._pending_cleanup is None
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_registration_failure_claims_a_detached_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test session registration failure claims a context detached during startup."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)

    def detach_and_reject(_session: object) -> bool:
        """Detach the context as shutdown would and reject registration."""
        with engine._busy_lock:
            ctx = engine._ctx
            done = engine._busy_done
            assert ctx is not None
            assert done is not None
            engine._ctx = None
            engine._busy_owner = None
            engine._busy_worker = None
            engine._busy_done = None
            engine._pending_cleanup = _PendingContextCleanup(ctx, threading.current_thread(), done)
        return False

    monkeypatch.setattr(engine, "_register_busy_session", detach_and_reject)
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    with pytest.raises(StopIteration):
        next(stream)

    assert engine._pending_cleanup is None
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_deferred_stream_does_not_retry_failed_session(
    tmp_path: Path,
) -> None:
    """Test a codec failure partway releases the session for a fresh stream."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    decode_calls = 0

    def failing_decode(codes: np.ndarray) -> np.ndarray:
        nonlocal decode_calls
        decode_calls += 1
        if decode_calls > 1:
            raise RuntimeError("codec failed")
        return np.zeros(960, dtype=np.float32)

    fake_stream_decoder.decode_chunk.side_effect = failing_decode
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    first = next(stream)
    assert first.size == 960
    with pytest.raises(RuntimeError, match="codec failed"):
        next(stream)
    assert fake_stream_decoder.close.called
    assert engine._busy_owner is None
    with pytest.raises(StopIteration):
        next(stream)

    # The failed reservation is gone, so a fresh synthesis stream can start.
    fake_stream_decoder.decode_chunk.side_effect = None
    fake_stream_decoder.decode_chunk.return_value = np.zeros(960, dtype=np.float32)
    fresh = engine.infer_stream_normalized("Tạm biệt", voice="Mai Chi")
    assert next(fresh).size == 960
    fresh.close()


def test_zerotts_engine_decoder_failure_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test decoder creation failure frees the reservation for a fresh stream."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    fail_decoder = True

    def decoder() -> object:
        """Raise once, then return the fake streaming decoder."""
        if fail_decoder:
            raise RuntimeError("decoder failed")
        return fake_stream_decoder

    monkeypatch.setattr(engine._codec, "streaming_decoder", decoder)
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")

    with pytest.raises(RuntimeError, match="decoder failed"):
        next(stream)
    assert engine._busy_owner is None
    with pytest.raises(StopIteration):
        next(stream)

    fail_decoder = False
    fresh = engine.infer_stream_normalized("Tạm biệt", voice="Mai Chi")
    assert next(fresh).size == 960
    fresh.close()


def test_zerotts_engine_deferred_stream_close_during_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test closing while preparation runs prevents the first audio chunk."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    stream = engine.infer_stream_normalized("Xin chào", voice="Mai Chi")
    original_prepare = engine._prepare_synthesis_session

    def prepare_and_close(
        text: str,
        voice: str | None,
        seed: int | None,
        owner: object | None = None,
        stop_event: threading.Event | None = None,
    ) -> threading.Event | None:
        prepared = original_prepare(text, voice, seed, owner=owner, stop_event=stop_event)
        stream.close()
        return prepared

    monkeypatch.setattr(engine, "_prepare_synthesis_session", prepare_and_close)
    with pytest.raises(StopIteration):
        next(stream)


def test_zerotts_engine_deferred_stream_close_prevents_preparation(tmp_path: Path) -> None:
    """Test closing before iteration stops the stream without starting a session."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    stream = engine.infer_stream("Xin chào", voice="Mai Chi")
    close = getattr(stream, "close", None)
    assert callable(close)
    close()

    with pytest.raises(StopIteration):
        next(stream)
    fake_cdll.zerotts_begin.assert_not_called()


def test_zerotts_engine_defers_session_preparation_until_iteration(tmp_path: Path) -> None:
    """Test creating a later iterator does not prepare or replace the first session."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    step_counter = {"val": 0}

    def fake_begin(ctx: object, text_ids: object, text_len: object, voice_emb: object) -> int:
        step_counter["val"] = 0
        return 0

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        step_counter["val"] += 1
        if step_counter["val"] >= 3:
            ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int)).contents.value = 1
        return 0

    fake_cdll.zerotts_begin.side_effect = fake_begin
    fake_cdll.zerotts_frame.side_effect = fake_frame

    first = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    second = engine.infer_stream("Tạm biệt", voice="Mai Chi")
    fake_cdll.zerotts_begin.assert_not_called()

    assert list(first)
    assert fake_cdll.zerotts_begin.call_count == 1
    assert list(second)
    assert fake_cdll.zerotts_begin.call_count == 2


def test_zerotts_engine_splits_overlong_single_word(tmp_path: Path) -> None:
    """Test a single over-budget token span is split at character boundaries."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: [1] * len(text)

    segments = engine.split_text_by_tokens("x" * 250, max_tokens=100)
    assert len(segments) == 3
    assert "".join(segments) == "x" * 250
    assert all(engine.text_token_count(segment) <= 100 for segment in segments)


def test_zerotts_engine_fallback_token_count_does_not_truncate(tmp_path: Path) -> None:
    """Test token counting without encode_body does not silently clamp long text."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body = None
    fake_tokenizer.side_effect = lambda text, max_length=512: np.asarray(
        [1] + [2] * min(len(text), max_length) + [3], dtype=np.int32
    )

    text = "x" * 600
    assert engine.text_token_count(text) > engine.max_text_tokens

    segments = engine.split_text_by_tokens(text)
    assert len(segments) > 1
    assert "".join(segments) == text
    assert all(engine.text_token_count(segment) <= engine.max_text_tokens for segment in segments)


def test_zerotts_engine_token_count_memoizes_repeated_text(tmp_path: Path) -> None:
    """Test repeated token counts reuse one tokenizer pass for the same text."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body.side_effect = lambda text: [1] * len(text)

    assert engine.text_token_count("một hai") == 7
    assert engine.text_token_count("một hai") == 7
    assert fake_tokenizer.encode_body.call_count == 1

    assert engine.text_token_count("ba bốn") == 6
    assert fake_tokenizer.encode_body.call_count == 2

    # The one-entry cache was replaced, so the older text needs a fresh encode.
    assert engine.text_token_count("một hai") == 7
    assert fake_tokenizer.encode_body.call_count == 3


def test_zerotts_engine_token_count_memoizes_fallback_path(tmp_path: Path) -> None:
    """Test token counts without callable encode_body are also memoized."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    fake_tokenizer.encode_body = None
    fake_tokenizer.side_effect = lambda text, max_length=512: np.asarray(
        [1] + [2] * len(text) + [3], dtype=np.int32
    )

    assert engine.text_token_count("một hai") == 7
    assert engine.text_token_count("một hai") == 7
    assert fake_tokenizer.call_count == 1

    assert engine.text_token_count("ba bốn") == 6
    assert fake_tokenizer.call_count == 2

    # The one-entry cache was replaced, so the older text needs a fresh encode.
    assert engine.text_token_count("một hai") == 7
    assert fake_tokenizer.call_count == 3


def test_zerotts_engine_word_split_falls_back_when_word_counts_do_not_compose(
    tmp_path: Path,
) -> None:
    """Test a non-composing tokenizer still produces segments inside the limit."""
    engine, _, _, fake_tokenizer = _setup_engine_fixture(tmp_path)
    # A standalone word fits, but any candidate joining two words is far over.
    fake_tokenizer.encode_body.side_effect = lambda text: (
        [1] * (10_000 if " " in text.strip() else len(text))
    )

    segments = engine.split_text_by_tokens("một hai ba bốn", max_tokens=10)
    assert segments == ("một", "hai", "ba", "bốn")
    assert all(engine.text_token_count(segment) <= 10 for segment in segments)


@pytest.mark.parametrize("num_codebooks", [1, 8])
def test_zerotts_engine_queued_chunks_survive_buffer_reuse(
    tmp_path: Path, num_codebooks: int
) -> None:
    """Test slow decoding preserves full and residual chunks after producer buffer reuse."""
    engine, _, decoder, _ = _setup_engine_fixture(tmp_path)
    engine.num_codebooks = num_codebooks
    producer_finished = threading.Event()

    def generate_frames(*, stop_event: threading.Event) -> Generator[np.ndarray]:
        for frame_index in range(47):
            if stop_event.is_set():
                return
            yield np.full(num_codebooks, frame_index, dtype=np.int32)
        producer_finished.set()

    def decode_chunk(codes: np.ndarray) -> np.ndarray:
        # Hold the consumer until the producer has overwritten both full-size chunks.
        assert producer_finished.wait(timeout=5)
        assert codes.flags.c_contiguous
        assert codes.flags.owndata
        return np.zeros(960, dtype=np.float32)

    decoder.decode_chunk.side_effect = decode_chunk
    with patch.object(engine, "_generate_code_frames", side_effect=generate_frames):
        list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))

    offset = 0
    for decode_call, chunk_size in zip(
        decoder.decode_chunk.call_args_list, (2, 4, 8, 16, 16, 1), strict=True
    ):
        expected = np.broadcast_to(
            np.arange(offset, offset + chunk_size, dtype=np.int32), (1, num_codebooks, chunk_size)
        )
        np.testing.assert_array_equal(decode_call.args[0], expected)
        offset += chunk_size
    assert decoder.close.called


def test_zerotts_engine_generate_code_frames_skips_frame_after_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a frame completed by a cancelled native step is not yielded."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    stop_event = threading.Event()

    def cancel_during_frame(*_args: object, **_kwargs: object) -> None:
        """Cancel while the native frame step is still running."""
        stop_event.set()

    monkeypatch.setattr(engine, "_execute_frame_step", cancel_during_frame)

    assert list(engine._generate_code_frames(stop_event)) == []
    fake_cdll.zerotts_advance.assert_not_called()


def test_zerotts_engine_generate_code_frames_ends_when_shutdown_detaches_context(
    tmp_path: Path,
) -> None:
    """Test cancellation after the initial check ends generation without an error."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    stop_event = _CancelAfterChecksEvent()
    engine._ctx = None

    assert list(engine._generate_code_frames(stop_event)) == []
    assert stop_event.checks == 2


def test_zerotts_engine_begin_failure(tmp_path: Path) -> None:
    """Test zerotts_begin non-zero return raises RuntimeError."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    fake_cdll.zerotts_begin.side_effect = None
    fake_cdll.zerotts_begin.return_value = -1

    with pytest.raises(RuntimeError, match=r"zerotts_begin failed with status code -1"):
        list(engine.infer_stream("Xin chào"))

    assert not fake_stream_decoder.close.called


def test_zerotts_engine_frame_failure_closes_decoder(tmp_path: Path) -> None:
    """Test zerotts_frame non-zero return raises RuntimeError and closes decoder."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    fake_cdll.zerotts_frame.side_effect = None
    fake_cdll.zerotts_frame.return_value = 1

    with pytest.raises(RuntimeError, match=r"zerotts_frame failed at step 0"):
        list(engine.infer_stream("Xin chào"))

    assert fake_stream_decoder.close.called


def test_zerotts_engine_advance_failure_closes_decoder(tmp_path: Path) -> None:
    """Test zerotts_advance non-zero return raises RuntimeError and closes decoder."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    fake_cdll.zerotts_advance.return_value = 2

    with pytest.raises(RuntimeError, match=r"zerotts_advance failed at step 0"):
        list(engine.infer_stream("Xin chào"))

    assert fake_stream_decoder.close.called


def test_zerotts_engine_decoder_exception_closes_decoder(tmp_path: Path) -> None:
    """Test exception in decode_chunk propagates and closes stream decoder."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    fake_stream_decoder.decode_chunk.side_effect = RuntimeError("MOSS codec decode failed")

    with pytest.raises(RuntimeError, match="MOSS codec decode failed"):
        list(engine.infer_stream("Xin chào"))

    assert fake_stream_decoder.close.called


def test_zerotts_engine_non_pipelined_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test synthesis with pipelined=False runs synchronously and closes decoder."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    mock_thread = Mock()
    monkeypatch.setattr(threading, "Thread", mock_thread)

    def fake_frame_eoa(*args: object, **kwargs: object) -> int:
        eoa_arg = args[6] if len(args) > 6 else kwargs.get("is_eoa")
        eoa_target = getattr(eoa_arg, "_obj", eoa_arg)
        if isinstance(eoa_target, ctypes.c_int):
            eoa_target.value = 1
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame_eoa
    chunks = list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))
    assert chunks
    mock_thread.assert_not_called()
    assert fake_cdll.zerotts_begin.called
    assert fake_stream_decoder.decode_chunk.called
    assert fake_stream_decoder.close.called


class _TrackedThread(threading.Thread):
    """Thread subclass that records instantiated threads in an active tracker list."""

    created_threads: ClassVar[list[threading.Thread]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize thread and append to created_threads tracking list."""
        super().__init__(*args, **kwargs)
        self.created_threads.append(self)


class _FailingStartThread(threading.Thread):
    """Thread that fails before its target can run."""

    def start(self) -> None:
        """Fail startup before the producer can execute."""
        raise RuntimeError("start failed")


class _InterruptedAfterStartThread(threading.Thread):
    """Thread that launches successfully and then reports an interrupted start."""

    def start(self) -> None:
        """Launch the target and raise as if startup was interrupted."""
        super().start()
        raise RuntimeError("start interrupted")


class _InterruptAfterPublishEvent(threading.Event):
    """Event that publishes itself and then raises once armed."""

    interrupt_next = False

    def set(self) -> None:
        """Publish the event, then simulate a signal during the launch handoff."""
        super().set()
        if type(self).interrupt_next:
            type(self).interrupt_next = False
            raise KeyboardInterrupt("interrupt after start")


class _CancelAfterChecksEvent(threading.Event):
    """Event that reports cancellation only after the initial check."""

    def __init__(self) -> None:
        """Initialize an uncancelled event with no checks recorded."""
        super().__init__()
        self.checks = 0

    def is_set(self) -> bool:
        """Report cancellation from the second check onward."""
        self.checks += 1
        return self.checks > 1


class _ArmInterruptAfterStartThread(threading.Thread):
    """Thread that arms the next event publication to raise after startup."""

    def start(self) -> None:
        """Launch the target, then arm the next event publication to fail."""
        super().start()
        _InterruptAfterPublishEvent.interrupt_next = True


class _BlockFirstStartThread(threading.Thread):
    """Thread that blocks its first start until the test releases it."""

    entered = threading.Event()
    release = threading.Event()
    blocked_once = False

    def start(self) -> None:
        """Hold the first startup so shutdown can run while start is waiting."""
        cls = type(self)
        if not cls.blocked_once:
            cls.blocked_once = True
            cls.entered.set()
            assert cls.release.wait(timeout=2.0)
        super().start()


def test_zerotts_engine_pipelined_early_consumer_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test pipelined synthesis cleans up worker thread when consumer breaks early."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    _TrackedThread.created_threads = []
    monkeypatch.setattr(threading, "Thread", _TrackedThread)
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    for _chunk in stream:
        break
    close = getattr(stream, "close", None)
    if callable(close):
        close()
    assert fake_stream_decoder.close.called
    assert len(_TrackedThread.created_threads) == 1
    worker_thread = _TrackedThread.created_threads[0]
    worker_thread.join(timeout=2.0)
    assert not worker_thread.is_alive(), "Worker thread did not terminate within 2.0s"


def test_zerotts_engine_pipelined_cancellation_bounded_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Test pipelined cancellation does not block indefinitely when producer is slow to exit."""
    _pin_pipeline_threads(monkeypatch)
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    unblock_event = threading.Event()
    started = threading.Event()
    call_count = 0

    def slow_execute_frame_step(*args: object, **kwargs: object) -> None:
        nonlocal call_count
        call_count += 1
        if call_count >= 3:
            started.set()
            unblock_event.wait()

    monkeypatch.setattr(engine, "_execute_frame_step", slow_execute_frame_step)

    first_chunk: list[object] = []
    first_error: list[BaseException] = []

    def consume_first_chunk(stream: Iterator[np.ndarray]) -> None:
        """Read the first chunk without blocking the test thread forever."""
        try:
            first_chunk.append(next(stream))
        except BaseException as exc:
            first_error.append(exc)

    try:
        with caplog.at_level("WARNING"):
            stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
            consumer = threading.Thread(
                target=consume_first_chunk,
                args=(stream,),
                name="ZeroTtsFirstChunk",
                daemon=True,
            )
            consumer.start()
            consumer.join(timeout=2.0)
            assert not consumer.is_alive(), "first chunk did not arrive within 2.0s"
            assert not first_error
            assert first_chunk
            assert first_chunk[0] is not None
            assert started.wait(timeout=2.0)
            close = getattr(stream, "close", None)
            assert callable(close)
            close_thread = threading.Thread(
                target=close,
                name="ZeroTtsClose",
                daemon=True,
            )
            close_thread.start()
            close_thread.join(timeout=2.0)
            assert not close_thread.is_alive(), "close() did not return within 2.0s"

        assert fake_stream_decoder.close.called
        assert "did not terminate within" in caplog.text
    finally:
        unblock_event.set()
        busy_worker = engine._busy_worker
        if busy_worker is not None:
            busy_worker.join(timeout=2.0)


def test_zerotts_engine_deferred_stream_close_during_blocked_begin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test close is bounded while next() is blocked starting the native session."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    started = threading.Event()
    unblock = threading.Event()

    def blocking_begin(*args: object, **kwargs: object) -> int:
        """Block native session startup until the test releases it."""
        started.set()
        unblock.wait(timeout=2.0)
        return 0

    fake_cdll.zerotts_begin.side_effect = blocking_begin
    stream = engine.infer_stream("Xin chào", voice="Mai Chi")

    outcome: list[object] = []

    def consume() -> None:
        """Drive the blocked stream from a separate thread."""
        try:
            outcome.append(next(stream))
        except BaseException as exc:
            outcome.append(exc)

    next_thread = threading.Thread(target=consume, daemon=True)
    next_thread.start()
    assert started.wait(timeout=1.0)

    other = engine.infer_stream("Câu khác", voice="Mai Chi")
    with pytest.raises(RuntimeError, match="still executing"):
        next(other)

    close_thread = threading.Thread(target=stream.close)
    close_thread.start()
    close_thread.join(timeout=1.0)
    assert not close_thread.is_alive()

    unblock.set()
    next_thread.join(timeout=2.0)
    assert not next_thread.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], StopIteration)


def test_zerotts_engine_waiting_reservation_observes_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a stream waiting for the context stops when its cancellation event is set."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        1.0,
    )

    release = threading.Event()
    worker = threading.Thread(target=release.wait, daemon=True)
    worker.start()
    entered_wait = threading.Event()
    wait_timeouts: list[float | None] = []

    class _SignalingEvent(threading.Event):
        """Event that records each timeout the reservation waiter blocks for."""

        def wait(self, timeout: float | None = None) -> bool:
            """Record the slice before blocking the waiter."""
            wait_timeouts.append(timeout)
            entered_wait.set()
            return super().wait(timeout)

    engine._set_busy_worker(worker, _SignalingEvent())
    stop_event = threading.Event()
    outcome: list[BaseException] = []

    def reserve() -> None:
        """Attempt a reservation that must observe cancellation."""
        try:
            engine._acquire_context(object(), stop_event)
        except BaseException as exc:
            outcome.append(exc)

    try:
        waiter = threading.Thread(target=reserve, daemon=True)
        waiter.start()
        assert entered_wait.wait(timeout=1.0), "waiter did not enter the busy wait"
        stop_event.set()
        waiter.join(timeout=2.0)
        assert not waiter.is_alive()
        assert len(outcome) == 1
        assert isinstance(outcome[0], StopIteration)
        assert wait_timeouts
        assert all(
            timeout is not None and timeout <= _BUSY_WAIT_SLICE_SECONDS for timeout in wait_timeouts
        )
    finally:
        release.set()
        worker.join(timeout=1.0)
        with engine._busy_lock:
            engine._busy_owner = None
            engine._busy_worker = None
            engine._busy_done = None


def test_zerotts_engine_deferred_stream_close_during_sequential_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test close is bounded while sequential decoding uses the native context."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    started = threading.Event()
    unblock = threading.Event()
    original_decode = engine._decode_audio_chunk

    def blocking_decode(*args: Any, **kwargs: Any) -> Any:
        """Block one sequential codec decode until the test releases it."""
        started.set()
        unblock.wait(timeout=2.0)
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(engine, "_decode_audio_chunk", blocking_decode)
    stream = engine.infer_stream("Xin chào", voice="Mai Chi")
    chunks: list[np.ndarray] = []
    outcome: list[BaseException] = []

    def consume() -> None:
        """Drive the blocked stream from a separate thread."""
        try:
            chunks.extend(stream)
        except BaseException as exc:
            outcome.append(exc)

    next_thread = threading.Thread(target=consume, daemon=True)
    next_thread.start()
    assert started.wait(timeout=1.0)

    other = engine.infer_stream("Câu khác", voice="Mai Chi")
    with pytest.raises(RuntimeError, match="still executing"):
        next(other)

    close_thread = threading.Thread(target=stream.close)
    close_thread.start()
    close_thread.join(timeout=1.0)
    assert not close_thread.is_alive()

    unblock.set()
    next_thread.join(timeout=2.0)
    assert not next_thread.is_alive()
    assert fake_stream_decoder.close.called
    assert chunks == []
    assert outcome == []


def test_zerotts_engine_deferred_stream_close_during_active_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Test close during an active next() signals stop and returns within the bound."""
    _pin_pipeline_threads(monkeypatch)
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    started = threading.Event()
    unblock = threading.Event()

    def blocking_execute_frame_step(*args: object, **kwargs: object) -> None:
        """Block the producer until the test releases it."""
        started.set()
        unblock.wait()

    monkeypatch.setattr(engine, "_execute_frame_step", blocking_execute_frame_step)

    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    chunks: list[np.ndarray] = []
    outcome: list[BaseException] = []

    def consume() -> None:
        """Drive the stream from a separate thread."""
        try:
            chunks.extend(stream)
        except BaseException as exc:
            outcome.append(exc)

    next_thread = threading.Thread(target=consume, daemon=True)
    next_thread.start()

    try:
        assert started.wait(timeout=1.0)
        with caplog.at_level("WARNING"):
            close_thread = threading.Thread(target=stream.close)
            close_thread.start()
            close_thread.join(timeout=1.0)
            assert not close_thread.is_alive()

            next_thread.join(timeout=2.0)
            assert not next_thread.is_alive()
            assert "did not terminate within" in caplog.text

        assert engine._busy_worker is not None
        assert engine._busy_worker.is_alive()
    finally:
        unblock.set()
        next_thread.join(timeout=2.0)
        busy_worker = engine._busy_worker
        if busy_worker is not None:
            busy_worker.join(timeout=2.0)

    assert not next_thread.is_alive()
    assert fake_stream_decoder.close.called
    assert chunks == []
    assert outcome == []


def test_zerotts_engine_close_during_decoder_creation_skips_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test cancellation while the decoder starts ends iteration without a producer."""
    _pin_pipeline_threads(monkeypatch)
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    started = threading.Event()
    unblock = threading.Event()
    real_thread = threading.Thread

    def blocking_decoder() -> object:
        """Block decoder creation until the test releases it."""
        started.set()
        assert unblock.wait(timeout=2.0)
        return fake_stream_decoder

    monkeypatch.setattr(engine._codec, "streaming_decoder", blocking_decoder)
    _TrackedThread.created_threads = []
    monkeypatch.setattr(threading, "Thread", _TrackedThread)
    stream = engine.infer_stream("Xin chào", voice="Mai Chi")
    outcome: list[BaseException] = []

    def consume() -> None:
        """Drive the blocked first step from a separate thread."""
        try:
            next(stream)
        except BaseException as exc:
            outcome.append(exc)

    consumer = real_thread(target=consume, daemon=True)
    consumer.start()
    try:
        assert started.wait(timeout=1.0)
        stream.close()
    finally:
        unblock.set()
        consumer.join(timeout=2.0)

    assert not consumer.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], StopIteration)
    assert fake_stream_decoder.close.called
    assert not _TrackedThread.created_threads
    fake_cdll.zerotts_frame.assert_not_called()
    assert engine._busy_owner is None


def test_zerotts_engine_blocked_pipeline_keeps_context_until_decoder_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test blocked pipeline startup holds the reservation until decoder cleanup ends."""
    _pin_pipeline_threads(monkeypatch)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True
    done = threading.Event()
    owner = object()
    engine._set_busy_worker(threading.current_thread(), done, owner=owner)
    with engine._busy_lock:
        engine._shutting_down = True
    close_started = threading.Event()
    release_close = threading.Event()
    close_states: list[bool] = []

    def close_decoder() -> None:
        """Hold decoder cleanup open while shutdown runs."""
        close_states.append(done.is_set())
        close_started.set()
        assert release_close.wait(timeout=2.0)

    fake_stream_decoder.close.side_effect = close_decoder
    outcome: list[BaseException] = []

    def run_session() -> None:
        """Drive the blocked pipeline start from a separate thread."""
        try:
            list(engine._infer_stream_session("Xin chào", owner=owner, done=done))
        except BaseException as exc:
            outcome.append(exc)

    session = threading.Thread(target=run_session, daemon=True)
    session.start()
    assert close_started.wait(timeout=1.0)
    close = threading.Thread(target=engine.close, daemon=True)
    close.start()
    try:
        close.join(timeout=2.0)
        # The decoder cleanup is blocked past the engine timeout, so close()
        # must return without freeing the context the session still uses.
        assert not close.is_alive(), "close() waited for blocked decoder cleanup"
        fake_cdll.zerotts_free.assert_not_called()
    finally:
        release_close.set()
        session.join(timeout=2.0)
        close.join(timeout=2.0)

    assert not session.is_alive()
    assert not close.is_alive()
    _wait_for(lambda: fake_cdll.zerotts_free.call_count == 1)
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    assert close_states == [False]
    assert done.is_set()
    assert engine._busy_owner is None
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_start_failure_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a producer that cannot start surfaces the error and frees the reservation."""
    _pin_pipeline_threads(monkeypatch)
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)

    with monkeypatch.context() as patched:
        patched.setattr(threading, "Thread", _FailingStartThread)
        stream = engine.infer_stream("Xin chào", voice="Mai Chi")
        with pytest.raises(RuntimeError, match="start failed"):
            next(stream)

        assert fake_stream_decoder.close.called
        assert engine._busy_owner is None
        with pytest.raises(StopIteration):
            next(stream)

    fresh = engine.infer_stream("Tạm biệt", voice="Mai Chi")
    try:
        assert next(fresh) is not None
    finally:
        fresh.close()


def test_zerotts_engine_interrupt_before_session_registration_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test an interrupt after preparation but before registration releases the context."""
    _pin_pipeline_threads(monkeypatch)
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)

    def interrupt_registration(_session: object) -> bool:
        """Interrupt the handoff before the stream registers with the engine."""
        raise KeyboardInterrupt("interrupt before registration")

    with monkeypatch.context() as patched:
        patched.setattr(engine, "_register_busy_session", interrupt_registration)
        stream = engine.infer_stream("Xin chào", voice="Mai Chi")
        with pytest.raises(KeyboardInterrupt, match="interrupt before registration"):
            next(stream)

        assert engine._busy_owner is None
        with pytest.raises(StopIteration):
            next(stream)

    # The generator never started, so no decoder work was performed.
    assert not fake_stream_decoder.close.called
    assert fake_cdll.zerotts_frame.call_count == 0

    fresh = engine.infer_stream("Tạm biệt", voice="Mai Chi")
    try:
        assert next(fresh) is not None
    finally:
        fresh.close()


def test_zerotts_engine_interrupted_start_after_launch_skips_native_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test an interrupted post-launch start cancels before the first native call."""
    _pin_pipeline_threads(monkeypatch)
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)

    with monkeypatch.context() as patched:
        patched.setattr(threading, "Thread", _InterruptedAfterStartThread)
        stream = engine.infer_stream("Xin chào", voice="Mai Chi")
        with pytest.raises(RuntimeError, match="start interrupted"):
            next(stream)

        _wait_for(lambda: engine._busy_owner is None)
        assert fake_cdll.zerotts_frame.call_count == 0
        assert fake_stream_decoder.close.called
        assert engine._busy_owner is None
        with pytest.raises(StopIteration):
            next(stream)

    fresh = engine.infer_stream("Tạm biệt", voice="Mai Chi")
    try:
        assert next(fresh) is not None
    finally:
        fresh.close()


def test_zerotts_engine_interrupt_after_start_returns_releases_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test an interrupt after start() returns cancels before the first native call."""
    _pin_pipeline_threads(monkeypatch)
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)

    with monkeypatch.context() as patched:
        patched.setattr(threading, "Event", _InterruptAfterPublishEvent)
        patched.setattr(threading, "Thread", _ArmInterruptAfterStartThread)
        stream = engine.infer_stream("Xin chào", voice="Mai Chi")
        with pytest.raises(KeyboardInterrupt, match="interrupt after start"):
            next(stream)

        _wait_for(lambda: engine._busy_owner is None)
        assert fake_cdll.zerotts_frame.call_count == 0
        assert fake_stream_decoder.close.called
        assert engine._busy_owner is None
        with pytest.raises(StopIteration):
            next(stream)

    fresh = engine.infer_stream("Tạm biệt", voice="Mai Chi")
    try:
        assert next(fresh) is not None
    finally:
        fresh.close()


def test_zerotts_engine_close_during_blocked_start_does_not_wait_for_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test shutdown can proceed while Thread.start() is still waiting."""
    _pin_pipeline_threads(monkeypatch)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    real_thread = threading.Thread
    _BlockFirstStartThread.blocked_once = False
    _BlockFirstStartThread.entered.clear()
    _BlockFirstStartThread.release.clear()
    monkeypatch.setattr(threading, "Thread", _BlockFirstStartThread)

    stream = engine.infer_stream("Xin chào", voice="Mai Chi")
    outcome: list[BaseException] = []

    def consume() -> None:
        """Drive the blocked startup from a separate thread."""
        try:
            next(stream)
        except BaseException as exc:
            outcome.append(exc)

    consumer = real_thread(target=consume, daemon=True)
    consumer.start()
    try:
        assert _BlockFirstStartThread.entered.wait(timeout=1.0)
        close = real_thread(target=engine.close, daemon=True)
        close.start()
        close.join(timeout=1.0)
        assert not close.is_alive(), "close() blocked on Thread.start()"
    finally:
        _BlockFirstStartThread.release.set()
        consumer.join(timeout=2.0)

    assert not consumer.is_alive()
    assert len(outcome) == 1
    assert isinstance(outcome[0], RuntimeError)
    _wait_for(lambda: fake_cdll.zerotts_free.call_count == 1)
    assert engine._busy_owner is None


def test_zerotts_engine_pipelined_cancellation_blocks_subsequent_concurrent_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test synthesis rejects unjoined busy worker before using native context."""
    _pin_pipeline_threads(monkeypatch)
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.02,
    )

    unblock_event = threading.Event()
    call_count = 0

    def slow_execute_frame_step(*args: object, **kwargs: object) -> None:
        nonlocal call_count
        call_count += 1
        if call_count >= 3:
            unblock_event.wait(timeout=2.0)

    monkeypatch.setattr(engine, "_execute_frame_step", slow_execute_frame_step)

    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    chunk = next(stream)
    assert chunk is not None
    assert engine._busy_worker is not None
    assert engine._busy_worker.is_alive()
    close = getattr(stream, "close", None)
    if callable(close):
        close()

    assert engine._busy_worker is not None
    assert engine._busy_worker.is_alive()

    with pytest.raises(RuntimeError, match="Previous ZeroTTS synthesis worker is still executing"):
        list(engine.infer_stream("Câu tiếp theo", voice="Mai Chi"))

    unblock_event.set()
    engine._busy_worker.join(timeout=1.0)
    assert not engine._busy_worker.is_alive()

    # The producer's exit must release the stale reservation after decoder cleanup.
    fresh = engine.infer_stream("Câu tiếp theo", voice="Mai Chi")
    try:
        assert next(fresh) is not None
    finally:
        fresh.close()


def test_zerotts_engine_pipelined_producer_exception_partway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test producer exception partway through synthesis propagates and cleans up worker/decoder."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True

    _TrackedThread.created_threads = []
    monkeypatch.setattr(threading, "Thread", _TrackedThread)

    def fake_advance(ctx: object, codes: object, step: int) -> int:
        return 1 if step >= 2 else 0

    fake_cdll.zerotts_advance.side_effect = fake_advance

    with pytest.raises(RuntimeError, match=r"zerotts_advance failed at step 2"):
        list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))

    assert fake_stream_decoder.close.called
    assert len(_TrackedThread.created_threads) == 1
    assert not _TrackedThread.created_threads[0].is_alive()


def test_zerotts_engine_pipelined_producer_failure_without_queue_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test producer failure is propagated even if queue delivery was interrupted or dropped."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True

    _TrackedThread.created_threads = []
    monkeypatch.setattr(threading, "Thread", _TrackedThread)

    fake_cdll.zerotts_advance.return_value = 1

    original_put = queue.Queue.put

    def mock_put(
        self: queue.Queue[object],
        item: object,
        block: bool = True,
        timeout: float | None = None,
    ) -> None:
        if isinstance(item, BaseException):
            return
        original_put(self, item, block=block, timeout=timeout)

    monkeypatch.setattr(queue.Queue, "put", mock_put)

    with pytest.raises(RuntimeError, match=r"zerotts_advance failed at step 0"):
        list(engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))

    assert fake_stream_decoder.close.called
    assert len(_TrackedThread.created_threads) == 1
    assert not _TrackedThread.created_threads[0].is_alive()
    assert fake_cdll.zerotts_advance.call_count == 1


def test_zerotts_engine_close_is_idempotent(tmp_path: Path) -> None:
    """Test calling close multiple times only frees the native context once."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)

    engine.close()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._ctx is None

    # Second call should be a no-op
    engine.close()
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_close_waits_for_busy_worker(tmp_path: Path) -> None:
    """Test close waits for an active synthesis worker before freeing context."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    started = threading.Event()
    stopped = threading.Event()

    def busy_work() -> None:
        started.set()
        stopped.wait(timeout=2.0)

    worker = threading.Thread(target=busy_work)
    worker.start()
    assert started.wait(timeout=1.0)
    engine._busy_worker = worker

    close_thread = threading.Thread(target=engine.close)
    close_thread.start()

    close_thread.join(timeout=0.05)
    assert close_thread.is_alive()
    assert fake_cdll.zerotts_free.call_count == 0

    stopped.set()
    close_thread.join(timeout=2.0)
    assert not close_thread.is_alive()
    assert not worker.is_alive()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._ctx is None
    assert engine._busy_worker is None


def test_zerotts_engine_close_unresponsive_worker_does_not_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Test close does not hang when worker is unresponsive and defers context cleanup."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    started = threading.Event()
    unblock = threading.Event()

    def unresponsive_work() -> None:
        started.set()
        unblock.wait(timeout=2.0)

    worker = threading.Thread(target=unresponsive_work)
    worker.start()
    assert started.wait(timeout=1.0)
    engine._busy_worker = worker

    engine.close()

    assert fake_cdll.zerotts_free.call_count == 0
    assert engine._ctx is None
    assert engine._busy_worker is None
    assert engine._cleanup_thread is not None
    assert engine._cleanup_thread.is_alive()
    assert "scheduling deferred native context deallocation" in caplog.text

    # Second close() while deferred cleanup is pending should be a no-op
    engine.close()
    assert fake_cdll.zerotts_free.call_count == 0

    unblock.set()
    worker.join(timeout=2.0)
    engine._cleanup_thread.join(timeout=2.0)
    assert not engine._cleanup_thread.is_alive()
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_unresponsive_worker_claims_completed_context(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Test a completion racing with shutdown frees the detached context directly."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    done = threading.Event()
    done.set()
    worker = threading.Thread(target=done.wait)
    worker.start()
    worker.join(timeout=1.0)
    assert not worker.is_alive()
    engine._set_busy_worker(worker, done)

    with caplog.at_level("WARNING"):
        engine._handle_unresponsive_worker(worker, done)

    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._pending_cleanup is None
    assert engine._cleanup_thread is None


def test_zerotts_engine_close_recovers_context_when_cleanup_thread_start_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Test a failed cleanup-thread start keeps the context for a later close."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    started = threading.Event()
    unblock = threading.Event()

    def unresponsive_work() -> None:
        started.set()
        unblock.wait(timeout=2.0)

    worker = threading.Thread(target=unresponsive_work)
    worker.start()
    assert started.wait(timeout=1.0)
    engine._set_busy_worker(worker)

    real_thread = threading.Thread

    class _FailingCleanupThread(real_thread):
        """Fail only when the deferred context cleanup thread is started."""

        def start(self) -> None:
            """Reject startup for the deferred cleanup thread."""
            if self.name == "ZeroTtsDeferredContextFree":
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(threading, "Thread", _FailingCleanupThread)
    try:
        with caplog.at_level("ERROR"):
            engine.close()
    finally:
        monkeypatch.setattr(threading, "Thread", real_thread)

    assert fake_cdll.zerotts_free.call_count == 0
    assert engine._pending_cleanup is not None
    assert "keeping the native context for a later close()" in caplog.text

    unblock.set()
    worker.join(timeout=2.0)
    engine.close()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._pending_cleanup is None

    engine.close()
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_pending_cleanup_waits_for_completion_event(tmp_path: Path) -> None:
    """Test a detached context with an event is freed only after the event is set."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    ctx = engine._ctx
    assert ctx is not None
    done = threading.Event()

    def hold_until_done() -> None:
        """Keep the worker incomplete until the operation event is set."""
        done.wait()

    worker = threading.Thread(target=hold_until_done, daemon=True)
    worker.start()
    engine._ctx = None
    engine._pending_cleanup = _PendingContextCleanup(ctx, worker, done)

    engine._claim_pending_context(worker)
    assert fake_cdll.zerotts_free.call_count == 0
    assert engine._pending_cleanup is not None

    done.set()
    worker.join(timeout=1.0)
    engine._claim_pending_context()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._pending_cleanup is None


def test_zerotts_engine_sequential_completion_claims_pending_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test the sequential completion branch frees a detached context after done."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path, pipelined=False)
    done = threading.Event()
    ctx = engine._ctx
    assert ctx is not None
    engine._ctx = None
    engine._pending_cleanup = _PendingContextCleanup(ctx, threading.current_thread(), done)
    monkeypatch.setattr(
        engine,
        "_infer_stream_sequential",
        lambda _stream, _stop_event: iter(()),
    )

    list(engine._infer_stream_session("Xin chào", owner=object(), done=done))

    assert done.is_set()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._pending_cleanup is None


def test_zerotts_engine_pipelined_completion_without_producer_claims_pending_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a cancelled pre-producer pipeline session frees a detached context."""
    _pin_pipeline_threads(monkeypatch)
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    assert engine.pipelined is True
    done = threading.Event()
    stop_event = threading.Event()
    stop_event.set()
    ctx = engine._ctx
    assert ctx is not None
    engine._ctx = None
    engine._pending_cleanup = _PendingContextCleanup(ctx, threading.current_thread(), done)

    list(engine._infer_stream_session("Xin chào", stop_event, owner=object(), done=done))

    assert done.is_set()
    assert fake_cdll.zerotts_free.call_count == 1
    assert engine._pending_cleanup is None


def test_zerotts_engine_waits_for_operation_not_idle_executor_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a finished operation frees the context even when its thread stays alive."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )

    def fake_frame(*args: Any, **kwargs: Any) -> int:
        """End the session on the first synthesized frame."""
        is_eoa = args[6] if len(args) > 6 else kwargs.get("is_eoa")
        eoa_target = getattr(is_eoa, "_obj", is_eoa)
        if isinstance(eoa_target, ctypes.c_int):
            eoa_target.value = 1
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame

    started = threading.Event()
    release = threading.Event()

    def persistent_worker() -> None:
        """Stay alive beyond the operation that used the context."""
        started.set()
        release.wait()

    worker = threading.Thread(target=persistent_worker, daemon=True)
    worker.start()
    assert started.wait(timeout=1.0)
    done = threading.Event()
    done.set()
    engine._set_busy_worker(worker, done)
    try:
        chunks = list(engine.infer_stream("Xin chào", voice="Mai Chi"))
    finally:
        release.set()
        worker.join(timeout=2.0)

    assert chunks
    assert fake_cdll.zerotts_begin.called
    assert engine._busy_worker is None


def test_zerotts_engine_close_defers_free_until_pending_operation_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test close frees the context once a timed-out operation signals completion."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path)
    monkeypatch.setattr(
        "wyoming_vietnamese.zerotts_engine._WORKER_SHUTDOWN_TIMEOUT_SECONDS",
        0.05,
    )
    started = threading.Event()
    release = threading.Event()

    def pending_work() -> None:
        """Stay alive until the test releases the executor thread."""
        started.set()
        release.wait(timeout=2.0)

    worker = threading.Thread(target=pending_work, daemon=True)
    worker.start()
    assert started.wait(timeout=1.0)
    done = threading.Event()
    engine._set_busy_worker(worker, done)
    try:
        close_thread = threading.Thread(target=engine.close)
        close_thread.start()
        close_thread.join(timeout=1.0)
        assert not close_thread.is_alive()
        assert fake_cdll.zerotts_free.call_count == 0
        assert engine._ctx is None
        assert engine._cleanup_thread is not None

        done.set()
        engine._cleanup_thread.join(timeout=2.0)
        assert not engine._cleanup_thread.is_alive()
        assert fake_cdll.zerotts_free.call_count == 1
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(timeout=2.0)


def test_zerotts_engine_close_closes_a_suspended_sequential_session(tmp_path: Path) -> None:
    """Test close on the owning thread closes a paused session instead of joining itself."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None
    assert engine._busy_worker is threading.current_thread()

    engine.close()

    assert engine._ctx is None
    assert engine._busy_worker is None
    assert fake_stream_decoder.close.called
    assert fake_cdll.zerotts_free.call_count == 1
    with pytest.raises(StopIteration):
        next(stream)


def test_zerotts_engine_close_frees_context_when_decoder_close_fails(tmp_path: Path) -> None:
    """Test a decoder close error does not skip native context cleanup."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None
    fake_stream_decoder.close.side_effect = RuntimeError("decoder close failed")

    with pytest.raises(RuntimeError, match="decoder close failed"):
        engine.close()

    assert engine._ctx is None
    assert engine._busy_worker is None
    assert engine._busy_session is None
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_rejects_a_second_stream_on_the_same_thread(tmp_path: Path) -> None:
    """Test a stream cannot reuse a context reserved by another stream on its thread."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    first = engine.infer_stream("Xin chào", voice="Mai Chi")
    assert next(first) is not None

    second = engine.infer_stream("Câu khác", voice="Mai Chi")
    with pytest.raises(RuntimeError, match="still executing"):
        next(second)

    first.close()
    third = engine.infer_stream("Câu khác", voice="Mai Chi")
    assert next(third) is not None
    third.close()


def test_zerotts_engine_close_from_another_thread_closes_a_suspended_session(
    tmp_path: Path,
) -> None:
    """Test shutdown on another thread cancels and closes a suspended session."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None

    close_thread = threading.Thread(target=engine.close)
    close_thread.start()
    close_thread.join(timeout=2.0)

    assert not close_thread.is_alive()
    assert engine._ctx is None
    assert engine._busy_worker is None
    assert fake_stream_decoder.close.called
    assert fake_cdll.zerotts_free.call_count == 1
    with pytest.raises(StopIteration):
        next(stream)


def test_zerotts_engine_abandoned_stream_closes_on_finalize(tmp_path: Path) -> None:
    """Test dropping a suspended stream closes its session and reservation."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None

    del stream
    gc.collect()

    _wait_for(lambda: fake_stream_decoder.close.called and engine._busy_worker is None)
    assert fake_stream_decoder.close.called
    assert engine._busy_worker is None
    assert engine._ctx is not None


def test_zerotts_engine_abandoned_stream_finalizer_hands_off_cleanup(
    tmp_path: Path,
) -> None:
    """Test finalization hands off cleanup instead of taking the busy lock inline."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None

    locked = threading.Event()
    release = threading.Event()

    def hold_busy_lock() -> None:
        """Hold the engine lock to simulate an in-progress operation."""
        with engine._busy_lock:
            locked.set()
            release.wait(timeout=2.0)

    holder = threading.Thread(target=hold_busy_lock, daemon=True)
    holder.start()
    assert locked.wait(timeout=1.0)
    try:
        del stream
        gc.collect()
        # Cleanup is waiting on the engine lock in a helper thread, so the
        # reservation is still owned by the abandoned session.
        assert engine._busy_worker is not None
    finally:
        release.set()
        holder.join(timeout=2.0)

    _wait_for(lambda: fake_stream_decoder.close.called and engine._busy_worker is None)
    assert fake_stream_decoder.close.called
    assert engine._busy_worker is None
    assert engine._ctx is not None


def test_zerotts_engine_abandoned_stream_retains_cleanup_when_thread_start_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a failed finalizer thread keeps the session for a later drain."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None

    with monkeypatch.context() as patched:
        patched.setattr(threading, "Thread", _FailingStartThread)
        del stream
        gc.collect()

    assert len(engine._abandoned_streams) == 1
    fake_stream_decoder.close.assert_not_called()

    engine.close()

    assert engine._abandoned_streams == []
    assert fake_stream_decoder.close.called
    assert engine._busy_owner is None
    assert fake_cdll.zerotts_free.call_count == 1


def test_zerotts_engine_drain_retains_a_busy_abandoned_stream(tmp_path: Path) -> None:
    """Test draining keeps a session whose active next() still owns its lock."""
    engine, _, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    engine.pipelined = False
    stream = engine.infer_stream("Xin chào Việt Nam", voice="Mai Chi")
    assert next(stream) is not None

    locked = threading.Event()
    release = threading.Event()

    def hold_session_lock() -> None:
        """Hold the session lock to simulate an in-progress next() call."""
        with stream._lock:
            locked.set()
            release.wait(timeout=2.0)

    holder = threading.Thread(target=hold_session_lock, daemon=True)
    holder.start()
    assert locked.wait(timeout=1.0)
    engine._abandoned_streams.append(stream)
    try:
        engine._drain_abandoned_streams()
        assert engine._abandoned_streams == [stream]
        assert stream._session_active is True
    finally:
        release.set()
        holder.join(timeout=2.0)

    engine._drain_abandoned_streams()
    assert engine._abandoned_streams == []
    assert stream._session_active is False
    assert fake_stream_decoder.close.called
    engine.close()


def test_zerotts_engine_abandoned_unstarted_stream_skips_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test an unstarted stream performs no reservation cleanup when finalized."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    scheduled: list[object] = []
    monkeypatch.setattr(engine, "_schedule_stream_finalize", scheduled.append)
    stream = engine.infer_stream("Xin chào", voice="Mai Chi")

    del stream
    gc.collect()

    assert scheduled == []
    fake_stream_decoder.close.assert_not_called()
    fake_cdll.zerotts_free.assert_not_called()


def test_zerotts_engine_null_voice_embedding_is_flat(tmp_path: Path) -> None:
    """Test fallback null voice embedding is 1D contiguous float32."""
    engine, _, _, _ = _setup_engine_fixture(tmp_path)
    assert engine._null_voice_emb.ndim == 1
    assert engine._null_voice_emb.dtype == np.float32
    assert engine._null_voice_emb.flags.c_contiguous


def test_resolve_zerotts_ggml_lib_excludes_scratch_paths(tmp_path: Path) -> None:
    """Test candidate paths for libzerotts.so do not reference scratch directories."""
    searched_paths: list[str] = []

    def fake_is_file(path_obj: Path) -> bool:
        searched_paths.append(str(path_obj))
        return False

    with (
        patch.object(Path, "is_file", fake_is_file),
        patch("wyoming_vietnamese.zerotts_engine._build_zerotts_ggml_lib") as mock_build,
        patch("wyoming_vietnamese.zerotts_engine.ctypes.CDLL"),
    ):
        mock_build.return_value = tmp_path / ZeroTtsFile.LIBZEROTTS_SO
        resolve_zerotts_ggml_lib()

    assert all("scratch" not in p for p in searched_paths)


def test_zerotts_engine_yields_eoa_frame(tmp_path: Path) -> None:
    """Test that the frame where EOA is signaled is buffered and decoded."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)
    step_counter = {"val": 0}

    def fake_begin(ctx: object, text_ids: object, text_len: object, voice_emb: object) -> int:
        step_counter["val"] = 0
        return 0

    fake_cdll.zerotts_begin.side_effect = fake_begin

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        step_counter["val"] += 1
        eoa_ptr = ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int))
        eoa_ptr.contents.value = 1
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame

    chunks = list(engine.infer_stream("Test", voice="Mai Chi"))
    assert len(chunks) == 1
    assert fake_stream_decoder.decode_chunk.call_count == 1
    assert step_counter["val"] == 2


def test_build_zerotts_rejects_command_injection_arguments(tmp_path: Path) -> None:
    """Test build_zerotts rejects arguments that start with a dash or contain unsafe characters."""
    from tools.build_zerotts import build_zerotts_ggml_lib

    target_dir = tmp_path / "lib"
    with pytest.raises(RuntimeError, match="Invalid or unsafe repo_url"):
        build_zerotts_ggml_lib(target_dir, repo_url="--upload-pack=evil")

    with pytest.raises(RuntimeError, match="Invalid or unsafe repo_url"):
        build_zerotts_ggml_lib(target_dir, repo_url="https://evil.com/owner/repo")

    with pytest.raises(RuntimeError, match="Invalid or unsafe commit"):
        build_zerotts_ggml_lib(target_dir, commit="-b evil")

    with pytest.raises(RuntimeError, match="Invalid or unsafe commit"):
        build_zerotts_ggml_lib(target_dir, commit="not-hex-commit")


def test_build_zerotts_unique_temp_build_dir(tmp_path: Path) -> None:
    """Test build_zerotts_ggml_lib uses unique temp dir and preserves sibling dirs."""
    from tools.build_zerotts import build_zerotts_ggml_lib

    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)
    sibling_dir = target_dir / "sibling_build"
    sibling_dir.mkdir(parents=True, exist_ok=True)
    sibling_file = sibling_dir / "keep.txt"
    sibling_file.write_text("important")

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        if "g++" in cmd[0]:
            out_file = Path(cmd[cmd.index("-o") + 1])
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(b"ELF_FAKE")
        return Mock(returncode=0)

    mock_cmake_proc = Mock(communicate=Mock(return_value=(b"", b"")), returncode=0, pid=12345)
    with (
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_cmake_proc),
        patch("tools.build_zerotts.ctypes.CDLL"),
    ):
        result = build_zerotts_ggml_lib(target_dir)
        assert result.is_file()

    # Sibling directory should still exist untouched
    assert sibling_file.is_file()
    assert sibling_file.read_text() == "important"

    # No leftover temporary build directories
    build_dirs = [p for p in target_dir.iterdir() if p.is_dir() and p.name.startswith("_build_")]
    assert not build_dirs


def test_zerotts_engine_infer_stream_resets_rng_per_request(tmp_path: Path) -> None:
    """Test that infer_stream reseeds the RNG so each request is independent of prior runs."""
    engine, fake_cdll, _fake_stream_decoder, _ = _setup_engine_fixture(tmp_path)

    recorded_cu: list[float] = []

    def fake_frame(
        ctx: int,
        forbid_eoa: bool,
        sp: object,
        cu: float,
        au: object,
        codes: object,
        is_eoa: ctypes.c_void_p,
    ) -> int:
        recorded_cu.append(cu)
        eoa_ptr = ctypes.cast(is_eoa, ctypes.POINTER(ctypes.c_int))
        eoa_ptr.contents.value = 1
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame

    # First call
    list(engine.infer_stream("First request", voice="Mai Chi"))
    first_cu = list(recorded_cu)
    recorded_cu.clear()

    # Second call
    list(engine.infer_stream("Second request", voice="Mai Chi"))
    second_cu = list(recorded_cu)

    assert len(first_cu) == 2
    assert first_cu == second_cu


def test_copy_ggml_libraries_preserves_valid_relative_links(tmp_path: Path) -> None:
    """Test _copy_ggml_libraries preserves relative symlinks in target_dir after cleanup."""
    from tools.build_zerotts import _copy_ggml_libraries

    vendor_src_dir = tmp_path / "build" / "vendor-ggml" / "src"
    vendor_src_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "app" / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    real_file = vendor_src_dir / "libggml-cpu.so.0.1.0"
    real_file.write_bytes(b"GGML_CPU_BYTES")

    rel_symlink = vendor_src_dir / "libggml-cpu.so.0"
    rel_symlink.symlink_to("libggml-cpu.so.0.1.0")

    abs_symlink = vendor_src_dir / "libggml-cpu.so"
    abs_symlink.symlink_to(rel_symlink.resolve())

    _copy_ggml_libraries(vendor_src_dir, target_dir)

    # Simulate deleting the build tree
    shutil.rmtree(tmp_path / "build")

    copied_real = target_dir / "libggml-cpu.so.0.1.0"
    copied_rel = target_dir / "libggml-cpu.so.0"
    copied_abs = target_dir / "libggml-cpu.so"

    assert copied_real.is_file()
    assert copied_real.read_bytes() == b"GGML_CPU_BYTES"

    for link in (copied_rel, copied_abs):
        assert link.is_file()
        assert link.read_bytes() == b"GGML_CPU_BYTES"
        assert link.resolve().parent == target_dir.resolve()


def test_copy_ggml_libraries_copies_resolved_target_when_symlink_points_outside(
    tmp_path: Path,
) -> None:
    """Test _copy_ggml_libraries converts external symlinks into standalone resolved files."""
    from tools.build_zerotts import _copy_ggml_libraries

    external_dir = tmp_path / "external"
    external_dir.mkdir(parents=True, exist_ok=True)
    external_file = external_dir / "libggml-external.so"
    external_file.write_bytes(b"EXTERNAL_BYTES")

    vendor_src_dir = tmp_path / "build" / "vendor-ggml" / "src"
    vendor_src_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "app" / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    vendor_symlink = vendor_src_dir / "libggml-other.so"
    vendor_symlink.symlink_to(external_file)

    _copy_ggml_libraries(vendor_src_dir, target_dir)

    # Delete external and build directories
    shutil.rmtree(tmp_path / "external")
    shutil.rmtree(tmp_path / "build")

    copied_file = target_dir / "libggml-other.so"
    assert copied_file.is_file()
    assert copied_file.read_bytes() == b"EXTERNAL_BYTES"
    assert not copied_file.is_symlink() or copied_file.resolve().parent == target_dir.resolve()


def test_copy_single_library_skips_invalid_candidates(tmp_path: Path) -> None:
    """Test _copy_single_library skips unresolvable symlinks and non-files."""
    from tools.build_zerotts import _copy_single_library

    vendor_dir = tmp_path / "vendor"
    vendor_dir.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "target"
    target_dir.mkdir(parents=True, exist_ok=True)

    # Broken symlink
    broken_symlink = vendor_dir / "libggml-broken.so"
    broken_symlink.symlink_to(vendor_dir / "nonexistent.so")
    assert _copy_single_library(broken_symlink, vendor_dir, target_dir) is None

    # Directory instead of file
    sub_dir = vendor_dir / "libggml-dir.so"
    sub_dir.mkdir(parents=True, exist_ok=True)
    assert _copy_single_library(sub_dir, vendor_dir, target_dir) is None


@pytest.mark.parametrize(
    ("machine", "cpu_flags", "expected_variant"),
    [
        ("x86_64", _AVX512_CPU_FLAGS | {"sse4_2"}, ZeroTtsVariant.AVX512),
        ("x86_64", _AVX2_CPU_FLAGS | {"avx512f", "sse4_2"}, ZeroTtsVariant.AVX2),
        ("x86_64", _AVX2_CPU_FLAGS | {"sse4_2"}, ZeroTtsVariant.AVX2),
        ("x86_64", _AVX_CPU_FLAGS | {"sse4_2"}, ZeroTtsVariant.AVX),
        ("x86_64", _SSE4_CPU_FLAGS, ZeroTtsVariant.SSE4),
        ("x86_64", {"sse4_1", "sse4_2", "popcnt", "ssse3"}, ZeroTtsVariant.SSE4),
        ("x86_64", {"sse4_2", "ssse3"}, ZeroTtsVariant.COMPAT),
        ("aarch64", {"asimd", "asimddp"}, ZeroTtsVariant.ARM_DOTPROD),
        ("aarch64", {"asimd", "dotprod"}, ZeroTtsVariant.ARM_DOTPROD),
        ("aarch64", {"asimd"}, ZeroTtsVariant.COMPAT),
        ("aarch64", set(), ZeroTtsVariant.COMPAT),
    ],
)
def test_detect_cpu_variant_host_architecture(
    machine: str,
    cpu_flags: set[str],
    expected_variant: str,
) -> None:
    """Test detect_cpu_variant evaluates machine architecture and host CPU flags."""
    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value=machine),
        patch("wyoming_vietnamese.cpu.get_host_cpu_flags", return_value=cpu_flags),
    ):
        assert detect_cpu_variant() == expected_variant


def test_get_proc_cpu_flags_reads_proc(tmp_path: Path) -> None:
    """Test get_host_cpu_flags parses flags and Features lines from /proc/cpuinfo."""
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor : 0\nflags : fpu vme avx2 fma\nFeatures : fp asimd\n")
    with patch("wyoming_vietnamese.cpu.Path") as mock_path:
        mock_path.return_value = cpuinfo
        flags = get_host_cpu_flags()
        assert "avx2" in flags
        assert "fma" in flags
        assert "asimd" in flags


def test_get_proc_cpu_flags_heterogeneous_cores(tmp_path: Path) -> None:
    """Test get_host_cpu_flags takes the intersection of flags across all cores."""
    cpuinfo = tmp_path / "cpuinfo"
    # Core 0 has avx512f, but Core 1 only has avx2
    cpuinfo.write_text(
        "processor : 0\nflags : fpu vme avx2 avx512f fma\n\n"
        "processor : 1\nflags : fpu vme avx2 fma\n"
    )
    with patch("wyoming_vietnamese.cpu.Path") as mock_path:
        mock_path.return_value = cpuinfo
        flags = get_host_cpu_flags()
        assert "avx2" in flags
        assert "fma" in flags
        assert "avx512f" not in flags


def test_get_proc_cpu_flags_darwin_sysctl() -> None:
    """Test get_host_cpu_flags queries sysctl on macOS when /proc/cpuinfo is missing."""
    with (
        patch("wyoming_vietnamese.cpu.Path.is_file", return_value=False),
        patch("wyoming_vietnamese.cpu.platform.system", return_value="Darwin"),
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.subprocess.run",
            return_value=Mock(
                returncode=0,
                stdout="AVX1.0 AVX2 FMA F16C BMI2 SSE4.1 SSE4.2\n",
            ),
        ),
    ):
        flags = get_host_cpu_flags()
        assert "avx" in flags
        assert "avx2" in flags
        assert "fma" in flags
        assert "sse4_1" in flags
        assert "sse4_2" in flags


def test_get_proc_cpu_flags_darwin_arm64_sysctl() -> None:
    """Test get_host_cpu_flags queries ARM sysctl on macOS Apple Silicon."""
    with (
        patch("wyoming_vietnamese.cpu.Path.is_file", return_value=False),
        patch("wyoming_vietnamese.cpu.platform.system", return_value="Darwin"),
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="arm64"),
        patch(
            "wyoming_vietnamese.cpu.subprocess.run",
            return_value=Mock(
                returncode=0,
                stdout="1\n",
            ),
        ),
    ):
        flags = get_host_cpu_flags()
        assert "asimd" in flags
        assert "asimddp" in flags
        assert "dotprod" in flags
        assert can_host_execute_variant(ZeroTtsVariant.ARM_DOTPROD, flags=flags)
        assert detect_cpu_variant() == ZeroTtsVariant.ARM_DOTPROD


def test_get_proc_cpu_flags_darwin_arm64_sysctl_no_dotprod() -> None:
    """Test get_host_cpu_flags on macOS ARM when FEAT_DotProd is not supported."""
    with (
        patch("wyoming_vietnamese.cpu.Path.is_file", return_value=False),
        patch("wyoming_vietnamese.cpu.platform.system", return_value="Darwin"),
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="arm64"),
        patch(
            "wyoming_vietnamese.cpu.subprocess.run",
            return_value=Mock(
                returncode=0,
                stdout="0\n",
            ),
        ),
    ):
        flags = get_host_cpu_flags()
        assert "asimd" in flags
        assert "asimddp" not in flags
        assert not can_host_execute_variant(ZeroTtsVariant.ARM_DOTPROD, flags=flags)
        assert detect_cpu_variant() == ZeroTtsVariant.COMPAT


@pytest.mark.parametrize("with_env", [False, True])
def test_get_zerotts_candidate_lib_paths_priority_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_env: bool
) -> None:
    """Test candidate library path ordering for custom, env, and variants."""
    custom_lib = tmp_path / "custom.so"
    expected_prefix: list[tuple[str, Path]] = [("custom", custom_lib)]
    if with_env:
        env_lib = tmp_path / "env.so"
        monkeypatch.setenv("ZEROTTS_LIB_PATH", str(env_lib))
        expected_prefix.append(("env", env_lib))
    else:
        monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)

    with patch(
        "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
        return_value=ZeroTtsVariant.AVX2,
    ):
        candidates = get_zerotts_candidate_lib_paths(custom_lib)
        assert candidates[: len(expected_prefix)] == expected_prefix
        labels = [var for var, _ in candidates]
        assert "default" not in labels
        assert "avx2" in labels
        assert "avx" in labels
        assert "sse4" in labels
        assert "compat" in labels
        assert (
            labels.index("avx2")
            < labels.index("avx")
            < labels.index("sse4")
            < labels.index("compat")
        )


def test_get_zerotts_candidate_lib_paths_avx512() -> None:
    """Test get_zerotts_candidate_lib_paths includes lower variants when avx512 is optimal."""
    with patch(
        "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
        return_value=ZeroTtsVariant.AVX512,
    ):
        candidates = get_zerotts_candidate_lib_paths()
        var_labels = [var for var, _ in candidates]
        assert "avx512" in var_labels
        assert "avx2" in var_labels
        assert "avx" in var_labels
        assert "sse4" in var_labels
        assert "compat" in var_labels
        assert (
            var_labels.index("avx512")
            < var_labels.index("avx2")
            < var_labels.index("avx")
            < var_labels.index("sse4")
            < var_labels.index("compat")
        )


def test_get_zerotts_candidate_lib_paths_sse4() -> None:
    """Test get_zerotts_candidate_lib_paths includes sse4 and compat when sse4 is optimal."""
    with patch(
        "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
        return_value=ZeroTtsVariant.SSE4,
    ):
        candidates = get_zerotts_candidate_lib_paths()
        var_labels = [var for var, _ in candidates]
        assert "sse4" in var_labels
        assert "compat" in var_labels
        assert var_labels.index("sse4") < var_labels.index("compat")
        assert "avx" not in var_labels
        assert "avx2" not in var_labels
        assert "avx512" not in var_labels


def test_get_zerotts_candidate_lib_paths_arm_dotprod() -> None:
    """Test get_zerotts_candidate_lib_paths includes arm_dotprod and compat on ARM."""
    with patch(
        "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
        return_value=ZeroTtsVariant.ARM_DOTPROD,
    ):
        candidates = get_zerotts_candidate_lib_paths()
        var_labels = [var for var, _ in candidates]
        assert "arm_dotprod" in var_labels
        assert "compat" in var_labels
        assert var_labels.index("arm_dotprod") < var_labels.index("compat")
        assert "avx" not in var_labels
        assert "sse4" not in var_labels


@pytest.mark.parametrize("is_symlink", [True, False])
def test_get_zerotts_candidate_lib_paths_symlink_and_unversioned(is_symlink: bool) -> None:
    """Test candidate paths admits compatible symlinks and rejects unversioned binaries."""
    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.COMPAT,
        ),
        patch.object(Path, "is_symlink", return_value=is_symlink),
        patch("os.readlink", return_value="compat/libzerotts.so"),
    ):
        candidates = get_zerotts_candidate_lib_paths()
        labels = [var for var, _ in candidates]
        assert ("symlink-compat" in labels) is is_symlink
        assert "default" not in labels


def test_get_zerotts_candidate_lib_paths_incompatible_symlink_rejected() -> None:
    """Test get_zerotts_candidate_lib_paths rejects symlinks pointing to unsupported variants."""
    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.COMPAT,
        ),
        patch.object(Path, "is_symlink", return_value=True),
        patch("os.readlink", return_value="avx512/libzerotts.so"),
    ):
        candidates = get_zerotts_candidate_lib_paths()
        labels = [var for var, _ in candidates]
        assert "symlink-avx512" not in labels
        assert "default" not in labels


def test_get_zerotts_candidate_lib_paths_native() -> None:
    """Test get_zerotts_candidate_lib_paths includes native and compat when native is optimal."""
    with patch(
        "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
        return_value=ZeroTtsVariant.NATIVE,
    ):
        candidates = get_zerotts_candidate_lib_paths()
        labels = [var for var, _ in candidates]
        assert "native" in labels
        assert "compat" in labels
        assert labels.index("native") < labels.index("compat")
        assert "avx512" not in labels
        assert "avx2" not in labels
        assert "avx" not in labels
        assert "sse4" not in labels


def test_resolve_zerotts_ggml_lib_selects_optimal_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib selects the detected optimal variant when present."""
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)
    avx2_dir = tmp_path / "lib" / "avx2"
    avx2_dir.mkdir(parents=True, exist_ok=True)
    avx2_so = avx2_dir / ZeroTtsFile.LIBZEROTTS_SO
    avx2_so.write_bytes(b"ELF_AVX2")

    fake_cdll = MagicMock()
    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.AVX2,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.get_zerotts_candidate_lib_paths",
            return_value=[("avx2", avx2_so)],
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            return_value=fake_cdll,
        ) as mock_cdll,
    ):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_cdll
        mock_cdll.assert_called_once_with(str(avx2_so.resolve()))


def test_load_zerotts_candidate_binds_variant_ggml_dependencies(tmp_path: Path) -> None:
    """Test a variant loads its GGML dependencies from the same directory."""
    variant_dir = tmp_path / "avx2"
    variant_dir.mkdir()
    candidate = variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    candidate.write_bytes(b"ELF_AVX2")
    for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (variant_dir / dependency).write_bytes(b"ELF_GGML")

    fake_cdll = MagicMock()
    with patch(
        "wyoming_vietnamese.zerotts_engine.ctypes.CDLL", return_value=fake_cdll
    ) as mock_cdll:
        assert _load_zerotts_candidate(candidate) is fake_cdll

    assert [c.args[0] for c in mock_cdll.call_args_list] == [
        str((variant_dir / dependency).resolve()) for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES
    ] + [str(candidate.resolve())]
    assert not any(
        "mode" in c.kwargs and c.kwargs["mode"] == getattr(ctypes, "RTLD_GLOBAL", -1)
        for c in mock_cdll.call_args_list
    )


def test_load_zerotts_candidate_unloads_dependencies_on_failure(tmp_path: Path) -> None:
    """Test preloaded dependencies are unloaded if candidate library loading fails."""
    variant_dir = tmp_path / "avx2"
    variant_dir.mkdir()
    candidate = variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    candidate.write_bytes(b"ELF_AVX2")
    for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (variant_dir / dependency).write_bytes(b"ELF_GGML")

    fake_deps = [MagicMock() for _ in _ZEROTTS_RUNTIME_DEPENDENCIES]
    dep_map = {
        str((variant_dir / dep).resolve()): fake_dep
        for dep, fake_dep in zip(_ZEROTTS_RUNTIME_DEPENDENCIES, fake_deps, strict=True)
    }

    def fake_loader(path_str: str, **kwargs: object) -> MagicMock:
        if path_str in dep_map:
            return dep_map[path_str]
        raise OSError("Failed to load candidate binary")

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            side_effect=fake_loader,
        ),
        patch("wyoming_vietnamese.zerotts_engine._unload_cdll") as mock_unload,
        pytest.raises(OSError, match="Failed to load candidate binary"),
    ):
        _load_zerotts_candidate(candidate)

    assert mock_unload.call_count == len(_ZEROTTS_RUNTIME_DEPENDENCIES)
    assert mock_unload.call_args_list == [call(dep) for dep in reversed(fake_deps)]


def test_unload_cdll_invokes_dlclose() -> None:
    """Test _unload_cdll closes the underlying handle when handle is an integer."""
    fake_lib = MagicMock()
    fake_lib._handle = 123456
    with patch("_ctypes.dlclose") as mock_dlclose:
        _unload_cdll(fake_lib)
        mock_dlclose.assert_called_once_with(123456)
        assert fake_lib._handle is None


def test_unload_cdll_safely_ignores_invalid_handle() -> None:
    """Test _unload_cdll handles non-integer or missing handles without error."""
    fake_lib = MagicMock()
    fake_lib._handle = "not_an_int"
    with patch("_ctypes.dlclose") as mock_dlclose:
        _unload_cdll(fake_lib)
        mock_dlclose.assert_not_called()

    empty_lib = MagicMock(spec=[])
    _unload_cdll(empty_lib)


def test_load_zerotts_candidate_rejects_incomplete_dependencies(tmp_path: Path) -> None:
    """Test _load_zerotts_candidate raises OSError on partial dependency sets."""
    variant_dir = tmp_path / "avx2"
    variant_dir.mkdir()
    candidate = variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    candidate.write_bytes(b"ELF_AVX2")
    (variant_dir / _ZEROTTS_RUNTIME_DEPENDENCIES[0]).write_bytes(b"ELF_GGML")
    expected_missing = re.escape(", ".join(_ZEROTTS_RUNTIME_DEPENDENCIES[1:]))

    with pytest.raises(
        OSError,
        match=rf"Incomplete ZeroTTS runtime dependencies for .*: missing {expected_missing}",
    ):
        _load_zerotts_candidate(candidate)


def test_resolve_zerotts_ggml_lib_fallback_on_incomplete_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib falls back when candidate has incomplete dependencies."""
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)
    base_dir = tmp_path / "lib"
    avx2_dir = base_dir / "avx2"
    compat_dir = base_dir / "compat"
    avx2_dir.mkdir(parents=True)
    compat_dir.mkdir(parents=True)

    avx2_so = avx2_dir / ZeroTtsFile.LIBZEROTTS_SO
    compat_so = compat_dir / ZeroTtsFile.LIBZEROTTS_SO
    avx2_so.write_bytes(b"ELF_AVX2")
    compat_so.write_bytes(b"ELF_COMPAT")

    (avx2_dir / _ZEROTTS_RUNTIME_DEPENDENCIES[0]).write_bytes(b"ELF_AVX2_DEP")
    for dep in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (compat_dir / dep).write_bytes(b"ELF_COMPAT_DEP")

    fake_compat_cdll = MagicMock()

    def fake_loader(path_str: str, **kwargs: object) -> MagicMock:
        if "compat" in path_str and path_str.endswith(ZeroTtsFile.LIBZEROTTS_SO):
            return fake_compat_cdll
        mock = MagicMock()
        mock._path = path_str
        return mock

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.AVX2,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.get_zerotts_candidate_lib_paths",
            return_value=[("avx2", avx2_so), ("compat", compat_so)],
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            side_effect=fake_loader,
        ),
    ):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_compat_cdll


def test_load_zerotts_candidate_resolves_symlink_for_dependencies(tmp_path: Path) -> None:
    """Test _load_zerotts_candidate resolves symlinks to preload target dependencies."""
    target_dir = tmp_path / "actual" / "avx2"
    target_dir.mkdir(parents=True)
    real_candidate = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    real_candidate.write_bytes(b"ELF_AVX2")

    for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (target_dir / dependency).write_bytes(b"ELF_GGML")

    symlink_dir = tmp_path / "symlinks"
    symlink_dir.mkdir(parents=True)
    symlink_candidate = symlink_dir / "custom_zerotts.so"
    symlink_candidate.symlink_to(real_candidate)

    fake_cdll = MagicMock()
    with patch(
        "wyoming_vietnamese.zerotts_engine.ctypes.CDLL", return_value=fake_cdll
    ) as mock_cdll:
        assert _load_zerotts_candidate(symlink_candidate) is fake_cdll

    assert [c.args[0] for c in mock_cdll.call_args_list] == [
        str((target_dir / dependency).resolve()) for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES
    ] + [str(real_candidate.resolve())]


def test_resolve_zerotts_ggml_lib_symlink_candidate_preloads_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib with symlinked custom/env candidate preloads dependencies."""
    target_dir = tmp_path / "installed" / "avx2"
    target_dir.mkdir(parents=True)
    real_candidate = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    real_candidate.write_bytes(b"ELF_AVX2")

    for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (target_dir / dependency).write_bytes(b"ELF_GGML")

    symlink_path = tmp_path / "env_symlink.so"
    symlink_path.symlink_to(real_candidate)
    monkeypatch.setenv("ZEROTTS_LIB_PATH", str(symlink_path))

    fake_cdll = MagicMock()
    with patch(
        "wyoming_vietnamese.zerotts_engine.ctypes.CDLL", return_value=fake_cdll
    ) as mock_cdll:
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_cdll

    assert [c.args[0] for c in mock_cdll.call_args_list] == [
        str((target_dir / dependency).resolve()) for dependency in _ZEROTTS_RUNTIME_DEPENDENCIES
    ] + [str(real_candidate.resolve())]


def test_resolve_zerotts_ggml_lib_fallback_unloads_failed_variant_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test candidate dependencies are cleaned up before fallback candidate is loaded."""
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)
    base_dir = tmp_path / "lib"
    avx2_dir = base_dir / "avx2"
    compat_dir = base_dir / "compat"
    avx2_dir.mkdir(parents=True)
    compat_dir.mkdir(parents=True)

    avx2_so = avx2_dir / ZeroTtsFile.LIBZEROTTS_SO
    compat_so = compat_dir / ZeroTtsFile.LIBZEROTTS_SO
    avx2_so.write_bytes(b"ELF_AVX2")
    compat_so.write_bytes(b"ELF_COMPAT")

    for dep in _ZEROTTS_RUNTIME_DEPENDENCIES:
        (avx2_dir / dep).write_bytes(b"ELF_AVX2_DEP")
        (compat_dir / dep).write_bytes(b"ELF_COMPAT_DEP")

    fake_compat_cdll = MagicMock()
    unloaded: list[str] = []

    def fake_loader(path_str: str, **kwargs: object) -> MagicMock:
        if "avx2" in path_str and path_str.endswith(ZeroTtsFile.LIBZEROTTS_SO):
            raise OSError("AVX2 candidate invalid")
        mock = MagicMock()
        mock._path = path_str
        if "compat" in path_str and path_str.endswith(ZeroTtsFile.LIBZEROTTS_SO):
            return fake_compat_cdll
        return mock

    def fake_unload(lib: ctypes.CDLL) -> None:
        unloaded.append(getattr(lib, "_path", str(lib)))

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.AVX2,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.get_zerotts_candidate_lib_paths",
            return_value=[("avx2", avx2_so), ("compat", compat_so)],
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            side_effect=fake_loader,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine._unload_cdll",
            side_effect=fake_unload,
        ),
    ):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_compat_cdll
        assert any("avx2" in path for path in unloaded)


def test_resolve_zerotts_ggml_lib_fallback_to_compat_on_load_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib falls back to compat variant on failure."""
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)
    base_dir = tmp_path / "lib"
    avx2_so = base_dir / "avx2" / ZeroTtsFile.LIBZEROTTS_SO
    compat_so = base_dir / "compat" / ZeroTtsFile.LIBZEROTTS_SO
    avx2_so.parent.mkdir(parents=True, exist_ok=True)
    compat_so.parent.mkdir(parents=True, exist_ok=True)
    avx2_so.write_bytes(b"ELF_AVX2")
    compat_so.write_bytes(b"ELF_COMPAT")

    fake_cdll = MagicMock()

    def fake_cdll_loader(path_str: str) -> MagicMock:
        if "avx2" in path_str:
            raise OSError("Illegal instruction")
        return fake_cdll

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.AVX2,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.get_zerotts_candidate_lib_paths",
            return_value=[("avx2", avx2_so), ("compat", compat_so)],
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            side_effect=fake_cdll_loader,
        ) as mock_cdll,
    ):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_cdll
        assert mock_cdll.call_count == 2
        assert mock_cdll.call_args_list[0][0][0] == str(avx2_so.resolve())
        assert mock_cdll.call_args_list[1][0][0] == str(compat_so.resolve())


def test_resolve_zerotts_ggml_lib_falls_back_to_build_on_load_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test resolve_zerotts_ggml_lib warns and builds when all candidates fail to load."""
    monkeypatch.delenv("ZEROTTS_LIB_PATH", raising=False)
    base_dir = tmp_path / "lib"
    avx2_so = base_dir / "avx2" / ZeroTtsFile.LIBZEROTTS_SO
    avx2_so.parent.mkdir(parents=True, exist_ok=True)
    avx2_so.write_bytes(b"BROKEN_AVX2")

    fake_built = base_dir / "avx2" / "libzerotts_built.so"
    fake_cdll = MagicMock()

    def fake_cdll_loader(path_str: str) -> MagicMock:
        if path_str == str(avx2_so.resolve()):
            raise OSError("Illegal instruction in candidate")
        return fake_cdll

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine.detect_cpu_variant",
            return_value=ZeroTtsVariant.AVX2,
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine.get_zerotts_candidate_lib_paths",
            return_value=[("avx2", avx2_so)],
        ),
        patch(
            "wyoming_vietnamese.zerotts_engine._build_zerotts_ggml_lib",
            return_value=fake_built,
        ) as mock_build,
        patch(
            "wyoming_vietnamese.zerotts_engine.ctypes.CDLL",
            side_effect=fake_cdll_loader,
        ),
    ):
        lib = resolve_zerotts_ggml_lib()
        assert lib is fake_cdll
        mock_build.assert_called_once()
        assert mock_build.call_args[1]["variant"] == ZeroTtsVariant.AVX2
        assert mock_build.call_args[1]["publish_subdir"] is True


def test_can_host_execute_variant() -> None:
    """Test can_host_execute_variant checks host CPU capabilities."""
    from tools.build_zerotts import _can_host_execute_variant

    assert can_host_execute_variant(ZeroTtsVariant.COMPAT) is True
    assert can_host_execute_variant(ZeroTtsVariant.NATIVE) is True
    assert _can_host_execute_variant(ZeroTtsVariant.COMPAT) is True

    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value=set(_AVX2_CPU_FLAGS),
        ),
    ):
        assert can_host_execute_variant(ZeroTtsVariant.SSE4) is True
        assert can_host_execute_variant(ZeroTtsVariant.AVX) is True
        assert can_host_execute_variant(ZeroTtsVariant.AVX2) is True
        assert can_host_execute_variant(ZeroTtsVariant.AVX512) is False

    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value=set(_SSE4_CPU_FLAGS),
        ),
    ):
        assert can_host_execute_variant(ZeroTtsVariant.SSE4) is True
        assert can_host_execute_variant(ZeroTtsVariant.AVX) is False
        assert can_host_execute_variant(ZeroTtsVariant.AVX2) is False

    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="aarch64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value={"asimd", "asimddp"},
        ),
    ):
        assert can_host_execute_variant(ZeroTtsVariant.ARM_DOTPROD) is True
        assert can_host_execute_variant(ZeroTtsVariant.SSE4) is False
        assert can_host_execute_variant(ZeroTtsVariant.AVX) is False
        assert can_host_execute_variant(ZeroTtsVariant.AVX2) is False

    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="aarch64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value={"asimd"},
        ),
    ):
        assert can_host_execute_variant(ZeroTtsVariant.ARM_DOTPROD) is False

    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value={"asimddp"},
        ),
    ):
        assert can_host_execute_variant(ZeroTtsVariant.ARM_DOTPROD) is False


def test_can_host_execute_variant_avx512_positive_and_flags_cache() -> None:
    """Test can_host_execute_variant accepts AVX512 and honors flags param without re-reading."""
    avx512_flags = set(_AVX512_CPU_FLAGS)
    with (
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.get_host_cpu_flags",
            return_value=avx512_flags,
        ) as mock_get_flags,
    ):
        assert can_host_execute_variant(ZeroTtsVariant.AVX512) is True
        mock_get_flags.assert_called_once()

        mock_get_flags.reset_mock()
        assert can_host_execute_variant(ZeroTtsVariant.AVX512, flags=avx512_flags) is True
        mock_get_flags.assert_not_called()


@pytest.mark.parametrize(
    ("variant", "flag_set"),
    [
        (ZeroTtsVariant.SSE4, _SSE4_CPU_FLAGS),
        (ZeroTtsVariant.AVX, _AVX_CPU_FLAGS),
        (ZeroTtsVariant.AVX2, _AVX2_CPU_FLAGS),
        (ZeroTtsVariant.AVX512, _AVX512_CPU_FLAGS),
    ],
)
def test_can_host_execute_variant_missing_flag(variant: str, flag_set: frozenset[str]) -> None:
    """Test can_host_execute_variant rejects variants when any required flag is missing."""
    for missing_flag in sorted(flag_set):
        flags = flag_set - {missing_flag}
        with (
            patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
            patch("wyoming_vietnamese.cpu.get_host_cpu_flags", return_value=flags),
        ):
            assert can_host_execute_variant(variant) is False


@pytest.mark.parametrize(
    ("machine", "expected_variants"),
    [
        (
            "x86_64",
            [
                ZeroTtsVariant.COMPAT,
                ZeroTtsVariant.SSE4,
                ZeroTtsVariant.AVX,
                ZeroTtsVariant.AVX2,
                ZeroTtsVariant.AVX512,
            ],
        ),
        ("aarch64", [ZeroTtsVariant.COMPAT, ZeroTtsVariant.ARM_DOTPROD]),
        ("arm64", [ZeroTtsVariant.COMPAT, ZeroTtsVariant.ARM_DOTPROD]),
        ("riscv64", [ZeroTtsVariant.COMPAT]),
    ],
)
def test_get_supported_variants_for_host(machine: str, expected_variants: list[str]) -> None:
    """Test get_supported_variants_for_host returns appropriate variants per arch."""
    with patch("wyoming_vietnamese.cpu.platform.machine", return_value=machine):
        assert get_supported_variants_for_host() == expected_variants


@pytest.mark.parametrize(
    ("machine", "expected_variants"),
    [
        ("x86_64", ["compat", "sse4", "avx", "avx2", "avx512"]),
        ("aarch64", ["compat", "arm_dotprod"]),
    ],
)
def test_build_all_zerotts_variants_success(
    tmp_path: Path, machine: str, expected_variants: list[str]
) -> None:
    """Test build_all_zerotts_variants compiles each supported variant cleanly."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    compiled_variants: list[str] = []
    compiled_commits: list[object] = []

    def fake_compile(
        clone_dest: Path,
        staging_dir: Path,
        *,
        variant: str = "compat",
        **kwargs: object,
    ) -> None:
        compiled_variants.append(variant)
        compiled_commits.append(kwargs.get("commit"))
        so_file = staging_dir / ZeroTtsFile.LIBZEROTTS_SO
        so_file.write_bytes(f"ELF_{variant}".encode())

    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries", side_effect=fake_compile),
        patch("tools.build_zerotts._verify_library_loadable"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value=machine),
    ):
        results = build_all_zerotts_variants(target_dir)
        assert set(results.keys()) == set(expected_variants)
        assert compiled_variants == expected_variants
        assert compiled_commits == [ZEROTTS_SOURCE_COMMIT] * len(expected_variants)
        default_link = target_dir / ZeroTtsFile.LIBZEROTTS_SO
        assert default_link.is_symlink()
        assert default_link.readlink() == Path(ZeroTtsVariant.COMPAT) / ZeroTtsFile.LIBZEROTTS_SO


def test_build_all_zerotts_variants_missing_local_source_raises(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants fails before compilation when local source is missing."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_SOURCE", tmp_path / "missing_zerotts.cpp"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value="x86_64"),
        pytest.raises(FileNotFoundError, match=r"Local ZeroTTS C\+\+ source not found at"),
    ):
        build_all_zerotts_variants(target_dir)

    leftovers = list(target_dir.glob("_build_all_*"))
    assert not leftovers


def test_build_all_zerotts_variants_mismatched_base_commit_raises(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants fails when base commit does not match requested commit."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    fake_cpp = tmp_path / "zerotts.cpp"
    fake_cpp.write_bytes(b"// fake")
    fake_base = tmp_path / "ZEROTTS_BASE_COMMIT"
    fake_base.write_text("0000000000000000000000000000000000000000\n", encoding="utf-8")

    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_SOURCE", fake_cpp),
        patch("tools.build_zerotts.LOCAL_ZEROTTS_BASE_COMMIT", fake_base),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value="x86_64"),
        pytest.raises(RuntimeError, match="does not match requested commit"),
    ):
        build_all_zerotts_variants(target_dir)

    leftovers = list(target_dir.glob("_build_all_*"))
    assert not leftovers


def test_build_all_zerotts_variants_compilation_failure(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants cleans up and raises on compilation error."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch(
            "tools.build_zerotts._compile_libraries",
            side_effect=subprocess.CalledProcessError(
                1, ["cmake"], output=b"", stderr=b"fatal build error"
            ),
        ),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value="x86_64"),
        pytest.raises(RuntimeError, match="Failed to build ZeroTTS GGML shared libraries"),
    ):
        build_all_zerotts_variants(target_dir)

    leftovers = list(target_dir.glob("_build_all_*"))
    assert not leftovers


def test_build_all_zerotts_variants_missing_staged_library(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants raises FileNotFoundError if output .so is missing."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value="x86_64"),
        pytest.raises(FileNotFoundError, match="not found after build"),
    ):
        build_all_zerotts_variants(target_dir)

    leftovers = list(target_dir.glob("_build_all_*"))
    assert not leftovers


def test_build_all_zerotts_variants_loadability_failure(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants raises RuntimeError if loadability check fails."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"

    def fake_compile(clone_dest: Path, staging_dir: Path, **kwargs: object) -> None:
        (staging_dir / ZeroTtsFile.LIBZEROTTS_SO).write_bytes(b"FAKE")

    with (
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries", side_effect=fake_compile),
        patch(
            "tools.build_zerotts._verify_library_loadable",
            side_effect=RuntimeError("load check failed"),
        ),
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=True),
        patch("platform.machine", return_value="x86_64"),
        pytest.raises(RuntimeError, match="load check failed"),
    ):
        build_all_zerotts_variants(target_dir)

    leftovers = list(target_dir.glob("_build_all_*"))
    assert not leftovers


def test_build_zerotts_cli_main_all_variants(tmp_path: Path) -> None:
    """Test tools.build_zerotts.main handles --all-variants argument."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    fake_results = {
        "compat": target_dir / "compat" / ZeroTtsFile.LIBZEROTTS_SO,
        "avx2": target_dir / "avx2" / ZeroTtsFile.LIBZEROTTS_SO,
    }
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir), "--all-variants"]),
        patch(
            "tools.build_zerotts.build_all_zerotts_variants",
            return_value=fake_results,
        ) as mock_build_all,
    ):
        exit_code = build_zerotts_main()
        assert exit_code == 0
        mock_build_all.assert_called_once()


@pytest.mark.parametrize(
    ("cli_flag", "expected_kwarg", "mock_machine"),
    [
        (["--variant", "sse4"], {"variant": "sse4"}, "x86_64"),
        (["--variant", "avx"], {"variant": "avx"}, "x86_64"),
        (["--variant", "avx2"], {"variant": "avx2"}, "x86_64"),
        (["--variant", "arm_dotprod"], {"variant": "arm_dotprod"}, "aarch64"),
        (["--native"], {"native": True}, "x86_64"),
    ],
)
def test_build_zerotts_cli_main_single_variant_options(
    tmp_path: Path,
    cli_flag: list[str],
    expected_kwarg: dict[str, object],
    mock_machine: str,
) -> None:
    """Test tools.build_zerotts.main handles variant selection CLI options."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    fake_so = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir), *cli_flag]),
        patch("platform.machine", return_value=mock_machine),
        patch(
            "tools.build_zerotts.build_zerotts_ggml_lib",
            return_value=fake_so,
        ) as mock_build,
    ):
        exit_code = build_zerotts_main()
        assert exit_code == 0
        mock_build.assert_called_once()
        for key, val in expected_kwarg.items():
            assert mock_build.call_args[1][key] == val


@pytest.mark.parametrize(
    ("flags", "expected_err"),
    [
        (
            ["--all-variants", "--variant", "avx2"],
            "Cannot combine --all-variants with --variant or --native",
        ),
        (
            ["--all-variants", "--native"],
            "Cannot combine --all-variants with --variant or --native",
        ),
        (
            ["--variant", "avx2", "--native"],
            "Cannot combine --native with --variant",
        ),
    ],
)
def test_build_zerotts_cli_main_conflicting_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: list[str], expected_err: str
) -> None:
    """Test tools.build_zerotts.main rejects conflicting CLI argument combinations."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir), *flags]),
        pytest.raises(SystemExit) as exc_info,
    ):
        build_zerotts_main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert expected_err in captured.err


@pytest.mark.parametrize(
    ("flags", "machine", "expected_err"),
    [
        (
            ["--variant", "arm_dotprod"],
            "x86_64",
            "Variant 'arm_dotprod' is not supported on host architecture 'x86_64'",
        ),
        (
            ["--variant", "avx2"],
            "aarch64",
            "Variant 'avx2' is not supported on host architecture 'aarch64'",
        ),
    ],
)
def test_build_zerotts_cli_main_unsupported_host_variant(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    machine: str,
    expected_err: str,
) -> None:
    """Test tools.build_zerotts.main rejects variants unsupported on host architecture."""
    from tools.build_zerotts import main as build_zerotts_main

    target_dir = tmp_path / "lib"
    with (
        patch("sys.argv", ["build_zerotts.py", str(target_dir), *flags]),
        patch("platform.machine", return_value=machine),
        pytest.raises(SystemExit) as exc_info,
    ):
        build_zerotts_main()
    assert exc_info.value.code == 2
    captured = capsys.readouterr()
    assert expected_err in captured.err


def test_is_toolchain_variant_supported() -> None:
    """Test _is_toolchain_variant_supported validates compiler flag support."""
    from tools.build_zerotts import _is_toolchain_variant_supported

    assert _is_toolchain_variant_supported(ZeroTtsVariant.COMPAT) is True
    assert _is_toolchain_variant_supported(ZeroTtsVariant.NATIVE) is True

    tested_variants = (
        ZeroTtsVariant.SSE4,
        ZeroTtsVariant.AVX,
        ZeroTtsVariant.AVX512,
        ZeroTtsVariant.ARM_DOTPROD,
    )
    with patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=0)):
        for var in tested_variants:
            assert _is_toolchain_variant_supported(var) is True

    with patch("tools.build_zerotts.subprocess.run", return_value=Mock(returncode=1)):
        for var in tested_variants:
            assert _is_toolchain_variant_supported(var) is False

    with patch("tools.build_zerotts.subprocess.run", side_effect=OSError("g++ not found")):
        assert _is_toolchain_variant_supported(ZeroTtsVariant.AVX512) is False


def test_build_zerotts_ggml_lib_unsupported_toolchain_fails_early(tmp_path: Path) -> None:
    """Test build_zerotts_ggml_lib raises RuntimeError early when toolchain lacks flag support."""
    from tools.build_zerotts import build_zerotts_ggml_lib

    target_dir = tmp_path / "lib"
    with (
        patch("tools.build_zerotts._is_toolchain_variant_supported", return_value=False),
        pytest.raises(RuntimeError, match="Compiler toolchain does not support required flags"),
    ):
        build_zerotts_ggml_lib(target_dir, variant=ZeroTtsVariant.AVX512)


def test_build_all_zerotts_variants_skips_unsupported_toolchain_variant(tmp_path: Path) -> None:
    """Test build_all_zerotts_variants skips variants not supported by the toolchain."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"

    def fake_supported(variant: str) -> bool:
        return variant != ZeroTtsVariant.AVX512

    def fake_compile(
        clone_dest: Path, staging_dir: Path, variant: str = ZeroTtsVariant.COMPAT, **kwargs: object
    ) -> None:
        (staging_dir / ZeroTtsFile.LIBZEROTTS_SO).write_bytes(f"FAKE_{variant}".encode())

    with (
        patch("platform.machine", return_value="x86_64"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", side_effect=fake_supported),
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries", side_effect=fake_compile),
        patch("tools.build_zerotts._verify_library_loadable"),
    ):
        results = build_all_zerotts_variants(target_dir)
        assert ZeroTtsVariant.COMPAT in results
        assert ZeroTtsVariant.SSE4 in results
        assert ZeroTtsVariant.AVX in results
        assert ZeroTtsVariant.AVX2 in results
        assert ZeroTtsVariant.AVX512 not in results


@pytest.mark.parametrize(
    ("native", "variant", "expected_flag", "unexpected_flag"),
    [
        (True, ZeroTtsVariant.NATIVE, "--native", "--variant"),
        (False, ZeroTtsVariant.AVX2, "--variant", "--native"),
    ],
)
def test_run_zerotts_build_script_flags(
    tmp_path: Path,
    native: bool,
    variant: str,
    expected_flag: str,
    unexpected_flag: str,
) -> None:
    """Test _run_zerotts_build_script passes expected flags without conflict."""
    from wyoming_vietnamese.zerotts_engine import _run_zerotts_build_script

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)
    fake_lib = target_dir / ZeroTtsFile.LIBZEROTTS_SO
    fake_lib.write_bytes(b"ELF_FAKE")

    recorded_cmd: list[str] = []

    def fake_subprocess_popen(cmd: list[str], **kwargs: object) -> Mock:
        nonlocal recorded_cmd
        recorded_cmd = list(cmd)
        mock_proc = Mock()
        mock_proc.pid = 12345
        mock_proc.communicate.return_value = ("", "")
        mock_proc.returncode = 0
        return mock_proc

    with patch(
        "wyoming_vietnamese.zerotts_engine.subprocess.Popen",
        side_effect=fake_subprocess_popen,
    ):
        res = _run_zerotts_build_script(build_script, target_dir, variant=variant, native=native)
        assert res == fake_lib
        assert expected_flag in recorded_cmd
        assert unexpected_flag not in recorded_cmd


def test_run_zerotts_build_script_publish_subdir(tmp_path: Path) -> None:
    """Test _run_zerotts_build_script places output in variant subdir when publish_subdir=True."""
    from wyoming_vietnamese.zerotts_engine import _run_zerotts_build_script

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    variant_dir = target_dir / ZeroTtsVariant.AVX2
    variant_dir.mkdir(parents=True, exist_ok=True)
    fake_lib = variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    fake_lib.write_bytes(b"ELF_VARIANT")

    recorded_cmd: list[str] = []

    def fake_subprocess_popen(cmd: list[str], **kwargs: object) -> Mock:
        nonlocal recorded_cmd
        recorded_cmd = list(cmd)
        mock_proc = Mock()
        mock_proc.pid = 12345
        mock_proc.communicate.return_value = ("", "")
        mock_proc.returncode = 0
        return mock_proc

    with patch(
        "wyoming_vietnamese.zerotts_engine.subprocess.Popen",
        side_effect=fake_subprocess_popen,
    ):
        res = _run_zerotts_build_script(
            build_script,
            target_dir,
            variant=ZeroTtsVariant.AVX2,
            native=False,
            publish_subdir=True,
        )
        assert res == fake_lib
        assert str(variant_dir) in recorded_cmd


@pytest.mark.parametrize("should_fail", [False, True])
def test_build_all_zerotts_variants_stale_variant_handling(
    tmp_path: Path, should_fail: bool
) -> None:
    """Test build_all_zerotts_variants cleans up or restores stale variant directories."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    stale_variant_dir = target_dir / ZeroTtsVariant.AVX512
    stale_variant_dir.mkdir(parents=True, exist_ok=True)
    stale_lib = stale_variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    stale_lib.write_bytes(b"OLD_STALE_AVX512")

    def fake_supported(variant: str) -> bool:
        return variant != ZeroTtsVariant.AVX512

    def fake_compile(
        clone_dest: Path, staging_dir: Path, variant: str = ZeroTtsVariant.COMPAT, **kwargs: object
    ) -> None:
        if should_fail:
            raise RuntimeError("Compilation crashed")
        (staging_dir / ZeroTtsFile.LIBZEROTTS_SO).write_bytes(f"FAKE_{variant}".encode())

    with (
        patch("platform.machine", return_value="x86_64"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", side_effect=fake_supported),
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries", side_effect=fake_compile),
        patch("tools.build_zerotts._verify_library_loadable"),
    ):
        if should_fail:
            with pytest.raises(RuntimeError, match="Compilation crashed"):
                build_all_zerotts_variants(target_dir)
            assert stale_variant_dir.exists()
            assert stale_lib.exists()
            assert stale_lib.read_bytes() == b"OLD_STALE_AVX512"
        else:
            results = build_all_zerotts_variants(target_dir)
            assert ZeroTtsVariant.AVX512 not in results
            assert not stale_variant_dir.exists()
            assert not stale_lib.exists()


def test_build_all_zerotts_variants_restores_quarantine_on_system_exit(
    tmp_path: Path,
) -> None:
    """Test build_all_zerotts_variants restores quarantined dirs on SystemExit."""
    from tools.build_zerotts import build_all_zerotts_variants

    target_dir = tmp_path / "lib"
    stale_variant_dir = target_dir / ZeroTtsVariant.AVX512
    stale_variant_dir.mkdir(parents=True, exist_ok=True)
    stale_lib = stale_variant_dir / ZeroTtsFile.LIBZEROTTS_SO
    stale_lib.write_bytes(b"OLD_STALE_AVX512")

    def fake_supported(variant: str) -> bool:
        return variant != ZeroTtsVariant.AVX512

    def fake_compile(*args: object, **kwargs: object) -> None:
        raise SystemExit(143)

    with (
        patch("platform.machine", return_value="x86_64"),
        patch("tools.build_zerotts._is_toolchain_variant_supported", side_effect=fake_supported),
        patch("tools.build_zerotts._checkout_repo"),
        patch("tools.build_zerotts._compile_libraries", side_effect=fake_compile),
        pytest.raises(SystemExit) as exc_info,
    ):
        build_all_zerotts_variants(target_dir)

    assert exc_info.value.code == 143
    assert stale_variant_dir.exists()
    assert stale_lib.exists()
    assert stale_lib.read_bytes() == b"OLD_STALE_AVX512"


def test_get_variant_build_flags_definitions_and_compiler_options() -> None:
    """Test _get_variant_build_flags emits expected CMake definitions and g++ flags per variant."""
    from tools.build_zerotts import _get_variant_build_flags

    # COMPAT
    compat_cmake, compat_gxx = _get_variant_build_flags(ZeroTtsVariant.COMPAT)
    assert "-DGGML_SSE42=OFF" in compat_cmake
    assert "-DGGML_AVX=OFF" in compat_cmake
    assert "-DGGML_AVX2=OFF" in compat_cmake
    assert "-DGGML_AVX512=OFF" in compat_cmake
    assert "-DGGML_OPENMP=ON" in compat_cmake
    assert "-DGGML_OPENMP=OFF" not in compat_cmake
    assert not compat_gxx

    # SSE4
    sse4_cmake, sse4_gxx = _get_variant_build_flags(ZeroTtsVariant.SSE4)
    assert "-DGGML_SSE42=ON" in sse4_cmake
    assert "-DGGML_AVX=OFF" in sse4_cmake
    assert "-DGGML_AVX2=OFF" in sse4_cmake
    assert "-DGGML_AVX512=OFF" in sse4_cmake
    assert "-DGGML_OPENMP=ON" in sse4_cmake
    assert "-DGGML_OPENMP=OFF" not in sse4_cmake
    assert any(flag.startswith("-DCMAKE_C_FLAGS=") for flag in sse4_cmake)
    assert any(flag.startswith("-DCMAKE_CXX_FLAGS=") for flag in sse4_cmake)
    assert "-msse4.2" in sse4_gxx
    assert "-mpopcnt" in sse4_gxx
    assert any("-O3" in flag for flag in sse4_cmake)

    # AVX
    avx_cmake, avx_gxx = _get_variant_build_flags(ZeroTtsVariant.AVX)
    assert "-DGGML_SSE42=ON" in avx_cmake
    assert "-DGGML_AVX=ON" in avx_cmake
    assert "-DGGML_AVX2=OFF" in avx_cmake
    assert "-DGGML_AVX512=OFF" in avx_cmake
    assert "-DGGML_OPENMP=ON" in avx_cmake
    assert "-DGGML_OPENMP=OFF" not in avx_cmake
    assert "-mavx" in avx_gxx

    # AVX2
    avx2_cmake, avx2_gxx = _get_variant_build_flags(ZeroTtsVariant.AVX2)
    assert "-DGGML_SSE42=ON" in avx2_cmake
    assert "-DGGML_AVX=ON" in avx2_cmake
    assert "-DGGML_AVX2=ON" in avx2_cmake
    assert "-DGGML_AVX512=OFF" in avx2_cmake
    assert "-DGGML_OPENMP=ON" in avx2_cmake
    assert "-DGGML_OPENMP=OFF" not in avx2_cmake
    assert "-mavx2" in avx2_gxx
    assert "-mfma" in avx2_gxx

    # AVX512
    avx512_cmake, avx512_gxx = _get_variant_build_flags(ZeroTtsVariant.AVX512)
    assert "-DGGML_SSE42=ON" in avx512_cmake
    assert "-DGGML_AVX=ON" in avx512_cmake
    assert "-DGGML_AVX2=ON" in avx512_cmake
    assert "-DGGML_AVX512=ON" in avx512_cmake
    assert "-DGGML_OPENMP=ON" in avx512_cmake
    assert "-DGGML_OPENMP=OFF" not in avx512_cmake
    assert "-mavx512f" in avx512_gxx
    assert "-mavx2" in avx512_gxx

    # ARM_DOTPROD
    arm_cmake, arm_gxx = _get_variant_build_flags(ZeroTtsVariant.ARM_DOTPROD)
    assert "-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod" in arm_cmake
    assert "-DGGML_OPENMP=ON" in arm_cmake
    assert "-DGGML_OPENMP=OFF" not in arm_cmake
    assert "-march=armv8.2-a+dotprod" in arm_gxx

    # NATIVE on x86 vs ARM
    with patch("platform.machine", return_value="x86_64"):
        native_cmake, native_gxx = _get_variant_build_flags(ZeroTtsVariant.NATIVE)
        assert "-DGGML_NATIVE=ON" in native_cmake
        assert "-DGGML_OPENMP=ON" in native_cmake
        assert "-DGGML_OPENMP=OFF" not in native_cmake
        assert "-march=native" in native_gxx

    with patch("platform.machine", return_value="aarch64"):
        native_arm_cmake, native_arm_gxx = _get_variant_build_flags(ZeroTtsVariant.NATIVE)
        assert "-DGGML_NATIVE=ON" in native_arm_cmake
        assert "-DGGML_OPENMP=ON" in native_arm_cmake
        assert "-DGGML_OPENMP=OFF" not in native_arm_cmake
        assert "-mcpu=native" in native_arm_gxx


def test_get_sse4_helpers_compiler_support_branches() -> None:
    """Test _get_sse4_arch_flags and _get_sse4_build_flags with compiler support flags."""
    from tools.build_zerotts import (
        _FLAG_MPOPCNT,
        _FLAG_MSSE42,
        _FLAG_MTUNE_GENERIC,
        _get_sse4_arch_flags,
        _get_sse4_build_flags,
    )

    with patch("tools.build_zerotts._is_compiler_flag_supported", return_value=True):
        assert _get_sse4_arch_flags() == ["-march=x86-64-v2", _FLAG_MTUNE_GENERIC]

    with patch("tools.build_zerotts._is_compiler_flag_supported", return_value=False):
        assert _get_sse4_arch_flags() == [_FLAG_MSSE42, _FLAG_MPOPCNT, _FLAG_MTUNE_GENERIC]
        cmake_flags, gxx_flags = _get_sse4_build_flags()
        assert "-DGGML_SSE42=ON" in cmake_flags
        assert all("-flto" not in flag for flag in gxx_flags)


def test_get_darwin_cpu_flags_timeout() -> None:
    """Test get_darwin_cpu_flags suppresses subprocess.TimeoutExpired gracefully."""
    from wyoming_vietnamese.cpu import get_darwin_cpu_flags

    with (
        patch("wyoming_vietnamese.cpu.platform.system", return_value="Darwin"),
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="arm64"),
        patch(
            "wyoming_vietnamese.cpu.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["sysctl"], timeout=5.0),
        ),
    ):
        assert get_darwin_cpu_flags() == {"asimd"}

    with (
        patch("wyoming_vietnamese.cpu.platform.system", return_value="Darwin"),
        patch("wyoming_vietnamese.cpu.platform.machine", return_value="x86_64"),
        patch(
            "wyoming_vietnamese.cpu.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["sysctl"], timeout=5.0),
        ),
    ):
        assert get_darwin_cpu_flags() == set()


def test_run_zerotts_build_script_timeout(tmp_path: Path) -> None:
    """Test _run_zerotts_build_script raises RuntimeError on timeout and cleans workspace."""
    from wyoming_vietnamese.zerotts_engine import (
        _ZEROTTS_BUILD_TIMEOUT_SECONDS,
        _run_zerotts_build_script,
    )

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    stale_build_dir = target_dir / "_build_12345_temp123"
    stale_build_dir.mkdir(parents=True, exist_ok=True)
    stale_file = stale_build_dir / "temp.o"
    stale_file.write_bytes(b"temp")

    unrelated_build_dir = target_dir / "_build_99999_temp"
    unrelated_build_dir.mkdir(parents=True, exist_ok=True)

    mock_proc = Mock()
    mock_proc.pid = 12345
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
        cmd=["python"], timeout=_ZEROTTS_BUILD_TIMEOUT_SECONDS
    )
    mock_proc.wait.return_value = 0

    with (
        patch("wyoming_vietnamese.zerotts_engine.subprocess.Popen", return_value=mock_proc),
        patch("wyoming_vietnamese.zerotts_engine.os.killpg") as mock_killpg,
        pytest.raises(
            RuntimeError,
            match=f"ZeroTTS GGML build timed out after {_ZEROTTS_BUILD_TIMEOUT_SECONDS:g} seconds",
        ),
    ):
        _run_zerotts_build_script(
            build_script,
            target_dir,
            variant=ZeroTtsVariant.COMPAT,
            native=False,
        )

    assert call(12345, signal.SIGTERM) in mock_killpg.call_args_list
    assert not stale_build_dir.exists()
    assert unrelated_build_dir.exists()


def test_terminate_process_tree_escalates_to_sigkill() -> None:
    """Test _terminate_process_tree sends SIGTERM first and escalates to SIGKILL on timeout."""
    from wyoming_vietnamese.zerotts_engine import (
        _SIGKILL_GRACE_PERIOD_SECONDS,
        _terminate_process_tree,
    )

    mock_proc = Mock()
    mock_proc.pid = 99999
    mock_proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd=["proc"], timeout=_SIGKILL_GRACE_PERIOD_SECONDS),
        0,
    ]

    with (
        patch("wyoming_vietnamese.zerotts_engine.os.killpg") as mock_killpg,
        patch("wyoming_vietnamese.zerotts_engine._is_process_group_alive", return_value=True),
    ):
        _terminate_process_tree(mock_proc)
        assert mock_killpg.call_args_list == [
            call(99999, signal.SIGTERM),
            call(99999, signal.SIGKILL),
        ]


def test_clean_zerotts_build_workspace(tmp_path: Path) -> None:
    """Test _clean_zerotts_build_workspace removes transient files and restores rollback copies."""
    from wyoming_vietnamese.zerotts_engine import _clean_zerotts_build_workspace

    # Scratch directories for current build PID (123)
    build_dir = tmp_path / "_build_123_temp456"
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "obj.o").write_bytes(b"data")

    build_all_dir = tmp_path / "_build_all_123_temp789"
    build_all_dir.mkdir(parents=True, exist_ok=True)

    # Scratch directory for concurrent build PID (999) - must NOT be touched
    unrelated_build_dir = tmp_path / "_build_999_temp"
    unrelated_build_dir.mkdir(parents=True, exist_ok=True)

    # Temporary publish files for PID 123 vs PID 999
    tmp_file_target = tmp_path / ".libzerotts.so.tmp.123"
    tmp_file_target.write_bytes(b"tmp_123")
    tmp_file_other = tmp_path / ".libzerotts.so.tmp.999"
    tmp_file_other.write_bytes(b"tmp_999")

    # Rollback files for PID 123 where destination is missing (should be restored)
    bak_file_missing = tmp_path / ".libzerotts.so.bak.123"
    bak_file_missing.write_bytes(b"PREVIOUS_VALID_LIB")

    # Rollback directory for PID 123 where destination is missing (should be restored)
    stale_dir_missing = tmp_path / ".avx2.stale.123"
    stale_dir_missing.mkdir(parents=True, exist_ok=True)
    (stale_dir_missing / "libzerotts.so").write_bytes(b"AVX2_LIB")

    # Rollback file for PID 999 from another concurrent build (must NOT be touched)
    bak_file_other = tmp_path / ".libggml.so.bak.999"
    bak_file_other.write_bytes(b"OTHER_BAK")

    # Regular unmanaged file (must NOT be touched)
    other_file = tmp_path / "README.txt"
    other_file.write_text("keep me", encoding="utf-8")

    _clean_zerotts_build_workspace(tmp_path, pid=123)

    # Scratch directories for PID 123 deleted, PID 999 preserved
    assert not build_dir.exists()
    assert not build_all_dir.exists()
    assert unrelated_build_dir.exists()

    # PID 123 tmp deleted, PID 999 tmp preserved
    assert not tmp_file_target.exists()
    assert tmp_file_other.exists()

    # PID 123 missing files restored to their original names
    restored_lib = tmp_path / ZeroTtsFile.LIBZEROTTS_SO
    assert restored_lib.exists()
    assert restored_lib.read_bytes() == b"PREVIOUS_VALID_LIB"
    assert not bak_file_missing.exists()

    restored_dir = tmp_path / ZeroTtsVariant.AVX2
    assert restored_dir.exists()
    assert (restored_dir / "libzerotts.so").read_bytes() == b"AVX2_LIB"
    assert not stale_dir_missing.exists()

    # PID 999 rollback and other files preserved
    assert bak_file_other.exists()
    assert other_file.exists()


def test_run_zerotts_build_script_failure(tmp_path: Path) -> None:
    """Test _run_zerotts_build_script raises RuntimeError on non-zero returncode."""
    from wyoming_vietnamese.zerotts_engine import _run_zerotts_build_script

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    mock_proc = Mock()
    mock_proc.pid = 12345
    mock_proc.communicate.return_value = ("", "compiler error: syntax error")
    mock_proc.returncode = 1

    with (
        patch("wyoming_vietnamese.zerotts_engine.subprocess.Popen", return_value=mock_proc),
        pytest.raises(
            RuntimeError,
            match="Failed to build ZeroTTS GGML shared library: compiler error",
        ),
    ):
        _run_zerotts_build_script(
            build_script,
            target_dir,
            variant=ZeroTtsVariant.COMPAT,
            native=False,
        )


def test_run_zerotts_build_script_invalid_variant(tmp_path: Path) -> None:
    """Test _run_zerotts_build_script validates variant before execution."""
    from wyoming_vietnamese.zerotts_engine import _run_zerotts_build_script

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid ZeroTTS variant"):
        _run_zerotts_build_script(
            build_script,
            tmp_path / "lib",
            variant="invalid_variant_123",
            native=False,
        )


def test_checkout_repo_timeout(tmp_path: Path) -> None:
    """Test _checkout_repo passes network and local timeouts to git commands."""
    from tools.build_zerotts import (
        _GIT_LOCAL_TIMEOUT_SECONDS,
        _GIT_NETWORK_TIMEOUT_SECONDS,
        _checkout_repo,
    )

    recorded_timeouts: list[object] = []

    def fake_run(_cmd: list[str], **kwargs: object) -> Mock:
        recorded_timeouts.append(kwargs.get("timeout"))
        return Mock(returncode=0)

    with patch("tools.build_zerotts.subprocess.run", side_effect=fake_run):
        _checkout_repo(
            tmp_path / "dest",
            "https://github.com/zeroweight-ai/ZeroTTS.git",
            "319c3e07c8575c1e38617f07c773ec76a780a1f1",
        )

    assert recorded_timeouts == [
        _GIT_NETWORK_TIMEOUT_SECONDS,
        _GIT_LOCAL_TIMEOUT_SECONDS,
        _GIT_NETWORK_TIMEOUT_SECONDS,
    ]


def test_is_toolchain_variant_supported_timeout() -> None:
    """Test _is_toolchain_variant_supported returns False when g++ times out."""
    from tools.build_zerotts import _is_toolchain_variant_supported

    with patch(
        "tools.build_zerotts.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["g++"], timeout=10.0),
    ):
        assert not _is_toolchain_variant_supported("avx2")


def test_format_process_error_with_timeout_expired() -> None:
    """Test _format_process_error formats subprocess.TimeoutExpired properly."""
    from tools.build_zerotts import _format_process_error

    err = subprocess.TimeoutExpired(
        cmd=["git", "clone"],
        timeout=300.0,
        output=b"cloning stdout\n",
        stderr=b"cloning stderr\n",
    )
    msg = _format_process_error(err)
    assert "timed out after 300" in msg
    assert "cloning stdout" in msg
    assert "cloning stderr" in msg


def test_run_zerotts_build_script_timeout_windows(tmp_path: Path) -> None:
    """Test _run_zerotts_build_script handles timeout on Windows using taskkill."""
    from wyoming_vietnamese.zerotts_engine import (
        _ZEROTTS_BUILD_TIMEOUT_SECONDS,
        _run_zerotts_build_script,
    )

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    stale_build_dir = target_dir / "_build_54321_temp"
    stale_build_dir.mkdir(parents=True, exist_ok=True)
    unrelated_build_dir = target_dir / "_build_99999_temp"
    unrelated_build_dir.mkdir(parents=True, exist_ok=True)

    mock_proc = Mock()
    mock_proc.pid = 54321
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
        cmd=["python"], timeout=_ZEROTTS_BUILD_TIMEOUT_SECONDS
    )
    mock_proc.wait.return_value = 0

    taskkill_calls: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        taskkill_calls.append(cmd)
        return Mock(returncode=0)

    with (
        patch("wyoming_vietnamese.zerotts_engine.platform.system", return_value="Windows"),
        patch(
            "wyoming_vietnamese.zerotts_engine.hasattr",
            side_effect=lambda obj, attr: False if attr == "killpg" else hasattr(obj, attr),
        ),
        patch("wyoming_vietnamese.zerotts_engine.subprocess.run", side_effect=fake_subprocess_run),
        patch("wyoming_vietnamese.zerotts_engine.subprocess.Popen", return_value=mock_proc),
        pytest.raises(
            RuntimeError,
            match=f"ZeroTTS GGML build timed out after {_ZEROTTS_BUILD_TIMEOUT_SECONDS:g} seconds",
        ),
    ):
        _run_zerotts_build_script(
            build_script,
            target_dir,
            variant=ZeroTtsVariant.COMPAT,
            native=False,
        )

    assert any("taskkill" in cmd[0] and "54321" in cmd for cmd in taskkill_calls)
    assert not stale_build_dir.exists()
    assert unrelated_build_dir.exists()


def test_abort_process_termination_error_does_not_skip_cleanup_or_timeout(
    tmp_path: Path,
) -> None:
    """Test process termination errors do not skip workspace cleanup or timeout error."""
    from wyoming_vietnamese.zerotts_engine import (
        _ZEROTTS_BUILD_TIMEOUT_SECONDS,
        _run_zerotts_build_script,
    )

    build_script = tmp_path / "build_zerotts.py"
    build_script.write_text("# dummy", encoding="utf-8")
    target_dir = tmp_path / "lib"
    target_dir.mkdir(parents=True, exist_ok=True)

    stale_build_dir = target_dir / "_build_11111_temp"
    stale_build_dir.mkdir(parents=True, exist_ok=True)

    mock_proc = Mock()
    mock_proc.pid = 11111
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
        cmd=["python"], timeout=_ZEROTTS_BUILD_TIMEOUT_SECONDS
    )

    with (
        patch(
            "wyoming_vietnamese.zerotts_engine._terminate_process_tree",
            side_effect=RuntimeError("kill failed"),
        ),
        patch("wyoming_vietnamese.zerotts_engine.subprocess.Popen", return_value=mock_proc),
        pytest.raises(
            RuntimeError,
            match=f"ZeroTTS GGML build timed out after {_ZEROTTS_BUILD_TIMEOUT_SECONDS:g} seconds",
        ),
    ):
        _run_zerotts_build_script(
            build_script,
            target_dir,
            variant=ZeroTtsVariant.COMPAT,
            native=False,
        )

    assert not stale_build_dir.exists()


def test_terminate_process_tree_descendants_alive_even_if_child_exited() -> None:
    """Test _terminate_process_tree sends SIGKILL when descendants remain even if child exited."""
    from wyoming_vietnamese.zerotts_engine import _terminate_process_tree

    mock_proc = Mock()
    mock_proc.pid = 88888
    mock_proc.wait.return_value = 0

    killpg_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))

    with (
        patch("wyoming_vietnamese.zerotts_engine.os.killpg", side_effect=fake_killpg),
        patch("wyoming_vietnamese.zerotts_engine._is_process_group_alive", return_value=True),
    ):
        _terminate_process_tree(mock_proc)

    assert (88888, signal.SIGTERM) in killpg_calls
    assert (88888, signal.SIGKILL) in killpg_calls


def test_terminate_process_tree_descendants_dead_no_sigkill() -> None:
    """Test _terminate_process_tree does not send SIGKILL if no descendants remain."""
    from wyoming_vietnamese.zerotts_engine import _terminate_process_tree

    mock_proc = Mock()
    mock_proc.pid = 88888
    mock_proc.wait.return_value = 0

    killpg_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))

    with (
        patch("wyoming_vietnamese.zerotts_engine.os.killpg", side_effect=fake_killpg),
        patch("wyoming_vietnamese.zerotts_engine._is_process_group_alive", return_value=False),
    ):
        _terminate_process_tree(mock_proc)

    assert (88888, signal.SIGTERM) in killpg_calls
    assert (88888, signal.SIGKILL) not in killpg_calls


def test_is_process_group_alive() -> None:
    """Test _is_process_group_alive returns True when group exists and False when not found."""
    from wyoming_vietnamese.zerotts_engine import _is_process_group_alive

    with patch("wyoming_vietnamese.zerotts_engine.os.killpg", return_value=None):
        assert _is_process_group_alive(12345) is True

    with patch("wyoming_vietnamese.zerotts_engine.os.killpg", side_effect=ProcessLookupError):
        assert _is_process_group_alive(12345) is False

    with patch("wyoming_vietnamese.zerotts_engine.os.killpg", side_effect=PermissionError):
        assert _is_process_group_alive(12345) is True


def test_run_cmake_build_success() -> None:
    """Test _run_cmake_build starts CMake in new session and waits for completion."""
    from tools.build_zerotts import _run_cmake_build

    mock_proc = Mock()
    mock_proc.communicate.return_value = (b"Built target", b"")
    mock_proc.returncode = 0

    with patch("tools.build_zerotts.subprocess.Popen", return_value=mock_proc) as mock_popen:
        _run_cmake_build(["cmake", "--build", "/tmp/build"], timeout=60.0)
        mock_popen.assert_called_once()
        _, kwargs = mock_popen.call_args
        assert kwargs.get("start_new_session") is True


def test_run_cmake_build_adopts_managed_session() -> None:
    """Test _run_cmake_build starts new session even when running under managed session."""
    from tools.build_zerotts import _run_cmake_build

    mock_proc = Mock()
    mock_proc.communicate.return_value = (b"Built target", b"")
    mock_proc.returncode = 0

    with (
        patch("tools.build_zerotts.os.getpgrp", return_value=12345),
        patch("tools.build_zerotts.os.getpid", return_value=12345),
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_proc) as mock_popen,
    ):
        _run_cmake_build(["cmake", "--build", "/tmp/build"], timeout=60.0)
        mock_popen.assert_called_once()
        _, kwargs = mock_popen.call_args
        assert kwargs.get("start_new_session") is True


def test_run_cmake_build_called_process_error() -> None:
    """Test _run_cmake_build raises CalledProcessError when returncode is non-zero."""
    from tools.build_zerotts import _run_cmake_build

    mock_proc = Mock()
    mock_proc.communicate.return_value = (b"", b"Error: build failed")
    mock_proc.returncode = 2

    with (
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_proc),
        pytest.raises(subprocess.CalledProcessError) as exc_info,
    ):
        _run_cmake_build(["cmake", "--build", "/tmp/build"], timeout=60.0)

    assert exc_info.value.returncode == 2
    assert exc_info.value.stderr == b"Error: build failed"


def test_run_cmake_build_timeout_terminates_group() -> None:
    """Test _run_cmake_build terminates process group on timeout and raises TimeoutExpired."""
    from tools.build_zerotts import _run_cmake_build

    mock_proc = Mock()
    mock_proc.pid = 77777
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
        cmd=["cmake", "--build"],
        timeout=10.0,
        output=b"partial build stdout",
        stderr=b"partial build stderr",
    )
    mock_proc.wait.return_value = 0

    killpg_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))

    with (
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_proc),
        patch("tools.build_zerotts.os.killpg", side_effect=fake_killpg),
        patch("tools.build_zerotts._is_cmake_process_group_alive", return_value=True),
        pytest.raises(subprocess.TimeoutExpired) as exc_info,
    ):
        _run_cmake_build(["cmake", "--build", "/tmp/build"], timeout=10.0)

    assert (77777, signal.SIGTERM) in killpg_calls
    assert (77777, signal.SIGKILL) in killpg_calls
    assert exc_info.value.output == b"partial build stdout"
    assert exc_info.value.stderr == b"partial build stderr"


def test_run_cmake_build_timeout_bounded_communicate_captures_trailing_output() -> None:
    """Test _run_cmake_build captures trailing output via bounded communicate on timeout."""
    from tools.build_zerotts import _run_cmake_build

    mock_proc = Mock()
    mock_proc.pid = 88888
    mock_proc.communicate.side_effect = [
        subprocess.TimeoutExpired(cmd=["cmake", "--build"], timeout=10.0),
        (b"trailing stdout", b"trailing stderr"),
    ]
    mock_proc.wait.return_value = 0

    with (
        patch("tools.build_zerotts.subprocess.Popen", return_value=mock_proc),
        patch("tools.build_zerotts.os.killpg"),
        patch("tools.build_zerotts._is_cmake_process_group_alive", return_value=False),
        pytest.raises(subprocess.TimeoutExpired) as exc_info,
    ):
        _run_cmake_build(["cmake", "--build", "/tmp/build"], timeout=10.0)

    assert exc_info.value.output == b"trailing stdout"
    assert exc_info.value.stderr == b"trailing stderr"


def test_terminate_cmake_process_tree_windows() -> None:
    """Test _terminate_cmake_process_tree uses taskkill on Windows without calling os.killpg."""
    from tools.build_zerotts import _terminate_cmake_process_tree

    mock_proc = Mock()
    mock_proc.pid = 66666
    mock_proc.wait.return_value = 0

    taskkill_cmds: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: object) -> Mock:
        taskkill_cmds.append(cmd)
        return Mock(returncode=0)

    with (
        patch("tools.build_zerotts.platform.system", return_value="Windows"),
        patch(
            "tools.build_zerotts.hasattr",
            side_effect=lambda obj, attr: False if attr == "killpg" else hasattr(obj, attr),
        ),
        patch("tools.build_zerotts.subprocess.run", side_effect=fake_subprocess_run),
    ):
        _terminate_cmake_process_tree(mock_proc)

    assert any("taskkill" in cmd[0] and "66666" in cmd for cmd in taskkill_cmds)


def test_is_cmake_process_group_alive() -> None:
    """Test _is_cmake_process_group_alive returns True when group exists and False when absent."""
    from tools.build_zerotts import _is_cmake_process_group_alive

    with patch("tools.build_zerotts.os.killpg", return_value=None):
        assert _is_cmake_process_group_alive(12345) is True

    with patch("tools.build_zerotts.os.killpg", side_effect=ProcessLookupError):
        assert _is_cmake_process_group_alive(12345) is False

    with patch("tools.build_zerotts.os.killpg", side_effect=PermissionError):
        assert _is_cmake_process_group_alive(12345) is True


def test_private_final_timeouts() -> None:
    """Test private final timeouts in build and engine modules."""
    from tools.build_zerotts import (
        _MAX_CMAKE_TEARDOWN_SECONDS as BUILD_MAX_TEARDOWN,
    )
    from tools.build_zerotts import (
        _PROCESS_TERMINATION_TIMEOUT_SECONDS as BUILD_TERM_TIMEOUT,
    )
    from wyoming_vietnamese.zerotts_engine import (
        _PROCESS_TERMINATION_TIMEOUT_SECONDS as ENGINE_TERM_TIMEOUT,
    )
    from wyoming_vietnamese.zerotts_engine import (
        _SIGKILL_GRACE_PERIOD_SECONDS as ENGINE_SIGKILL_GRACE_PERIOD,
    )
    from wyoming_vietnamese.zerotts_engine import (
        _ZEROTTS_BUILD_TIMEOUT_SECONDS as ENGINE_BUILD_TIMEOUT,
    )

    assert BUILD_TERM_TIMEOUT == 5.0
    assert ENGINE_TERM_TIMEOUT == 5.0
    assert ENGINE_BUILD_TIMEOUT == 1800.0
    assert BUILD_MAX_TEARDOWN == 10.0
    assert ENGINE_SIGKILL_GRACE_PERIOD == 15.0
    assert ENGINE_SIGKILL_GRACE_PERIOD > BUILD_MAX_TEARDOWN


def test_build_zerotts_sigterm_handler() -> None:
    """Test _handle_sigterm tears down active CMake process and exits."""
    import tools.build_zerotts as bz

    mock_proc = Mock()
    mock_proc.pid = 98765
    mock_proc.wait.return_value = 0

    with (
        patch.object(bz, "_ACTIVE_CMAKE_PROC", mock_proc),
        patch("tools.build_zerotts._terminate_cmake_process_tree") as mock_term,
        pytest.raises(SystemExit) as exc_info,
    ):
        bz._handle_sigterm(signal.SIGTERM, None)

    mock_term.assert_called_once_with(mock_proc)
    assert exc_info.value.code == 128 + signal.SIGTERM


def test_build_zerotts_sigterm_handler_no_active_proc() -> None:
    """Test _handle_sigterm exits cleanly when no CMake process is active."""
    import tools.build_zerotts as bz

    with (
        patch.object(bz, "_ACTIVE_CMAKE_PROC", None),
        patch("tools.build_zerotts._terminate_cmake_process_tree") as mock_term,
        pytest.raises(SystemExit) as exc_info,
    ):
        bz._handle_sigterm(signal.SIGTERM, None)

    mock_term.assert_not_called()
    assert exc_info.value.code == 128 + signal.SIGTERM


def test_build_zerotts_handle_build_signals_context_manager() -> None:
    """Test _handle_build_signals registers and restores signal handlers."""
    from tools.build_zerotts import _handle_build_signals, _handle_sigterm

    original_handler = signal.getsignal(signal.SIGTERM)
    with _handle_build_signals():
        current_handler = signal.getsignal(signal.SIGTERM)
        assert current_handler is _handle_sigterm

    restored_handler = signal.getsignal(signal.SIGTERM)
    assert restored_handler == original_handler


@pytest.mark.parametrize(
    ("total_threads", "expected_ggml", "expected_codec"),
    [
        (0, 1, 1),
        (-4, 1, 1),
        (1, 1, 1),
        (2, 1, 1),
        (3, 3, 1),
        (4, 4, 1),
        (5, 3, 2),
        (6, 4, 2),
        (8, 6, 2),
        (10, 7, 3),
        (12, 9, 3),
        (16, 12, 4),
        (20, 16, 4),
    ],
)
def test_resolve_zerotts_thread_budget_pipelined(
    total_threads: int, expected_ggml: int, expected_codec: int
) -> None:
    """Test dynamic thread budget allocation under pipelined streaming."""
    ggml, codec = resolve_zerotts_thread_budget(total_threads, pipelined=True)
    assert ggml == expected_ggml
    assert codec == expected_codec
    if total_threads in {3, 4}:
        assert ggml + codec == total_threads + 1
    elif total_threads >= 2:
        assert ggml + codec <= total_threads


@pytest.mark.parametrize(
    ("total_threads", "expected_ggml", "expected_codec"),
    [
        (0, 1, 1),
        (-4, 1, 1),
        (1, 1, 1),
        (2, 1, 1),
        (3, 2, 1),
        (4, 3, 1),
        (5, 3, 2),
        (6, 4, 2),
        (8, 6, 2),
        (10, 7, 3),
        (12, 9, 3),
        (16, 12, 4),
        (20, 16, 4),
    ],
)
def test_resolve_zerotts_thread_budget_strict(
    total_threads: int, expected_ggml: int, expected_codec: int
) -> None:
    """Test strict thread budget allocation under pipelined streaming (opportunistic=False)."""
    ggml, codec = resolve_zerotts_thread_budget(total_threads, pipelined=True, opportunistic=False)
    assert ggml == expected_ggml
    assert codec == expected_codec
    if total_threads >= 2:
        assert ggml + codec <= total_threads


def test_resolve_zerotts_thread_budget_custom_codec_override() -> None:
    """Test explicit codec thread count overrides dynamic calculation."""
    # Standard override within budget
    ggml, codec = resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=2)
    assert ggml == 2
    assert codec == 2

    # Non-positive override clamps to 1; under opportunistic budgeting on 4 cores, GGML gets 4
    ggml, codec = resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=0)
    assert ggml == 4
    assert codec == 1

    ggml, codec = resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=-2)
    assert ggml == 4
    assert codec == 1

    # Override >= total budget preserves the budget limit (codec capped at total - 1)
    ggml, codec = resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=4)
    assert ggml == 1
    assert codec == 3
    assert ggml + codec <= 4

    ggml, codec = resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=10)
    assert ggml == 1
    assert codec == 3
    assert ggml + codec <= 4

    # Budget of 1 thread always yields (1, 1)
    ggml, codec = resolve_zerotts_thread_budget(1, pipelined=True, codec_threads=4)
    assert ggml == 1
    assert codec == 1


def test_resolve_zerotts_thread_budget_non_pipelined() -> None:
    """Test non-pipelined thread allocation gives full budget to GGML."""
    assert resolve_zerotts_thread_budget(1, pipelined=False) == (1, 1)
    assert resolve_zerotts_thread_budget(2, pipelined=False) == (2, 1)
    assert resolve_zerotts_thread_budget(4, pipelined=False) == (4, 2)
    assert resolve_zerotts_thread_budget(8, pipelined=False) == (8, 4)
    assert resolve_zerotts_thread_budget(16, pipelined=False) == (16, 4)

    # Explicit codec override
    assert resolve_zerotts_thread_budget(4, pipelined=False, codec_threads=3) == (4, 3)
    assert resolve_zerotts_thread_budget(4, pipelined=False, codec_threads=0) == (4, 1)
    assert resolve_zerotts_thread_budget(4, pipelined=False, codec_threads=-1) == (4, 1)


def test_zerotts_engine_dynamic_thread_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test ZeroTtsGgmlEngine sets up dynamic thread allocation across configurations."""
    # Explicit 2 threads
    engine, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=2)
    assert engine.threads == 1
    assert engine.codec_threads == 1
    assert engine.total_threads == 2
    assert engine.pipelined is True

    # Single-thread system: auto-disables pipelining to avoid thread contention
    engine_single, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=1)
    assert engine_single.threads == 1
    assert engine_single.codec_threads == 1
    assert engine_single.total_threads == 1
    assert engine_single.pipelined is False

    # Auto thread detection with num_threads=0, resolving to 4 threads (opportunistic)
    with patch("wyoming_vietnamese.zerotts_engine.resolve_cpu_threads", return_value=4):
        engine_auto, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=0)
        assert engine_auto.total_threads == 4
        assert engine_auto.threads == 4
        assert engine_auto.codec_threads == 1
        assert engine_auto.pipelined is True

        # Strict budget opt-out with opportunistic=False
        engine_strict, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=0, opportunistic=False)
        assert engine_strict.total_threads == 4
        assert engine_strict.threads == 3
        assert engine_strict.codec_threads == 1
        assert engine_strict.pipelined is True

        # Strict budget with explicit codec_threads override
        engine_codec, _, _, _ = _setup_engine_fixture(
            tmp_path, num_threads=0, codec_threads=2, opportunistic=False
        )
        assert engine_codec.total_threads == 4
        assert engine_codec.threads == 2
        assert engine_codec.codec_threads == 2
        assert engine_codec.pipelined is True

        # Strict budget with explicit ZEROTTS_GGML_THREADS override
        monkeypatch.setenv(ZeroTtsEnv.GGML_THREADS, "2")
        engine_ggml, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=0, opportunistic=False)
        assert engine_ggml.total_threads == 4
        assert engine_ggml.threads == 2
        assert engine_ggml.codec_threads == 2
        assert engine_ggml.pipelined is True
        monkeypatch.delenv(ZeroTtsEnv.GGML_THREADS, raising=False)

    # Negative thread count raises ValueError
    with pytest.raises(ValueError, match="configured threads must not be negative"):
        _setup_engine_fixture(tmp_path, num_threads=-1)


def test_zerotts_engine_pipelining_explicit_override(tmp_path: Path) -> None:
    """Test ZeroTtsGgmlEngine respects explicit pipelined argument."""

    def _create_engine(*, pipelined: bool | None = None) -> ZeroTtsGgmlEngine:
        engine, _, _, _ = _setup_engine_fixture(tmp_path, num_threads=4, pipelined=pipelined)
        return engine

    # Default is pipelined (when total_threads > 1, opportunistic allocates 4 to GGML)
    engine_default = _create_engine()
    assert engine_default.pipelined is True
    assert engine_default.threads == 4
    assert engine_default.codec_threads == 1

    # Explicit pipelined=False dedicates all threads to GGML
    engine_off = _create_engine(pipelined=False)
    assert engine_off.pipelined is False
    assert engine_off.threads == 4
    assert engine_off.codec_threads == 2

    # Explicit pipelined=True enables pipelining
    engine_on = _create_engine(pipelined=True)
    assert engine_on.pipelined is True


def test_zerotts_engine_inplace_tensor_reuse_and_zero_copy_buffers(tmp_path: Path) -> None:
    """Test Technique 4: in-place au_buf reuse and zero-copy codec decoding."""
    engine, fake_cdll, fake_stream_decoder, _ = _setup_engine_fixture(tmp_path, num_threads=2)

    # 1. Pre-allocated au_buf and pointer
    assert hasattr(engine, "_au_buf")
    assert isinstance(engine._au_buf, np.ndarray)
    assert engine._au_buf.dtype == np.float32
    assert engine._au_buf.shape == (engine.num_codebooks,)
    assert engine._au_buf_ptr is not None

    # 2. _execute_frame_step modifies _au_buf in place without allocating a new buffer
    original_buf = engine._au_buf
    codes_buf = (ctypes.c_int32 * engine.num_codebooks)()
    is_eoa = ctypes.c_int(0)
    engine._execute_frame_step(0, forbid_eoa=True, codes_buf=codes_buf, is_eoa=is_eoa)
    assert engine._au_buf is original_buf
    assert fake_cdll.zerotts_frame.called

    # 3. _generate_code_frames yields int32 arrays
    step_count = 0
    eoa_signalled = False

    def fake_frame_eoa(*args: object, **kwargs: object) -> int:
        nonlocal step_count, eoa_signalled
        step_count += 1
        if step_count >= 5:
            eoa_arg = args[6] if len(args) > 6 else kwargs.get("is_eoa")
            eoa_target = getattr(eoa_arg, "_obj", eoa_arg)
            if isinstance(eoa_target, ctypes.c_int):
                eoa_target.value = 1
                eoa_signalled = True
        return 0

    fake_cdll.zerotts_frame.side_effect = fake_frame_eoa
    frames = list(engine._generate_code_frames())
    assert eoa_signalled
    assert len(frames) == 6
    for frame in frames:
        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.int32
        assert frame.shape == (engine.num_codebooks,)

    # 4. _decode_audio_chunk accepts both contiguous 3D numpy arrays and legacy frame lists
    fake_stream_decoder.decode_chunk.return_value = np.zeros(960, dtype=np.float32)
    chunk_array = np.zeros((1, engine.num_codebooks, 8), dtype=np.int32)
    audio_from_arr = engine._decode_audio_chunk(fake_stream_decoder, chunk_array)
    assert audio_from_arr is not None
    assert audio_from_arr.shape == (960,)
    assert fake_stream_decoder.decode_chunk.call_args[0][0] is chunk_array

    # Legacy list input fallback
    frame_list = [np.zeros(engine.num_codebooks, dtype=np.int32) for _ in range(4)]
    audio_from_list = engine._decode_audio_chunk(fake_stream_decoder, frame_list)
    assert audio_from_list is not None
    assert audio_from_list.shape == (960,)

    # 5. Non-pipelined streaming uses zero-copy chunk buffers
    engine_seq, fake_seq_cdll, fake_seq_stream, _ = _setup_engine_fixture(tmp_path, num_threads=1)

    def fake_seq_frame_eoa(*args: object, **kwargs: object) -> int:
        eoa_arg = args[6] if len(args) > 6 else kwargs.get("is_eoa")
        eoa_target = getattr(eoa_arg, "_obj", eoa_arg)
        if isinstance(eoa_target, ctypes.c_int):
            eoa_target.value = 1
        return 0

    fake_seq_cdll.zerotts_frame.side_effect = fake_seq_frame_eoa
    chunks_seq = list(engine_seq.infer_stream("Xin chào Việt Nam", voice="Mai Chi"))
    assert chunks_seq
    assert fake_seq_stream.close.called


def test_resolve_zerotts_thread_budget_ggml_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test dynamic thread allocation with ggml_threads and environment variables."""
    # Explicit ggml_threads override (opportunistic allows up to total threads for N <= 4)
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=2) == (2, 2)
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=10) == (4, 1)
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=0) == (1, 3)
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=-2) == (1, 3)
    assert resolve_zerotts_thread_budget(1, pipelined=True, ggml_threads=2) == (1, 1)

    # Explicit codec_threads override (under opportunistic, c_threads=1 gives ggml=4)
    assert resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=0) == (4, 1)
    assert resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=-3) == (4, 1)

    # Explicit override coverage for 3-thread boundary and codec_threads > 1
    assert resolve_zerotts_thread_budget(3, pipelined=True, codec_threads=1) == (3, 1)
    assert resolve_zerotts_thread_budget(4, pipelined=True, codec_threads=2) == (2, 2)
    assert resolve_zerotts_thread_budget(3, pipelined=True, ggml_threads=3) == (3, 1)
    assert resolve_zerotts_thread_budget(3, pipelined=True, ggml_threads=2) == (2, 1)

    # Both ggml_threads and codec_threads specified
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=2, codec_threads=1) == (
        2,
        1,
    )
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=3, codec_threads=2) == (
        2,
        2,
    )
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=5, codec_threads=5) == (
        1,
        3,
    )
    # Both overrides with opportunistic mode (preserves (4, 1) and (3, 1))
    assert resolve_zerotts_thread_budget(4, pipelined=True, ggml_threads=4, codec_threads=1) == (
        4,
        1,
    )
    assert resolve_zerotts_thread_budget(
        4, pipelined=True, ggml_threads=4, codec_threads=1, opportunistic=False
    ) == (3, 1)
    assert resolve_zerotts_thread_budget(3, pipelined=True, ggml_threads=3, codec_threads=1) == (
        3,
        1,
    )
    assert resolve_zerotts_thread_budget(
        3, pipelined=True, ggml_threads=3, codec_threads=1, opportunistic=False
    ) == (2, 1)

    # Two-core overrides do not oversubscribe (total <= 2 stays within budget)
    assert resolve_zerotts_thread_budget(2, pipelined=True, codec_threads=1) == (1, 1)
    assert resolve_zerotts_thread_budget(2, pipelined=True, ggml_threads=2) == (1, 1)
    assert resolve_zerotts_thread_budget(2, pipelined=True, ggml_threads=2, codec_threads=1) == (
        1,
        1,
    )

    # Strict budgeting policy (opportunistic=False)
    assert resolve_zerotts_thread_budget(4, pipelined=True, opportunistic=False) == (3, 1)
    assert resolve_zerotts_thread_budget(3, pipelined=True, opportunistic=False) == (2, 1)
    assert resolve_zerotts_thread_budget(
        4, pipelined=True, codec_threads=1, opportunistic=False
    ) == (3, 1)
    assert resolve_zerotts_thread_budget(
        4, pipelined=True, ggml_threads=4, opportunistic=False
    ) == (3, 1)
    assert resolve_zerotts_thread_budget(
        3, pipelined=True, ggml_threads=3, opportunistic=False
    ) == (2, 1)

    # Non-pipelined with ggml_threads / codec_threads
    assert resolve_zerotts_thread_budget(4, pipelined=False, ggml_threads=3) == (3, 2)
    assert resolve_zerotts_thread_budget(4, pipelined=False, ggml_threads=2, codec_threads=1) == (
        2,
        1,
    )
    assert resolve_zerotts_thread_budget(4, pipelined=False, ggml_threads=-1, codec_threads=0) == (
        1,
        1,
    )

    # Environment variables (valid and invalid fallbacks)
    monkeypatch.setenv(ZeroTtsEnv.GGML_THREADS, "3")
    monkeypatch.setenv(ZeroTtsEnv.CODEC_THREADS, "1")
    assert resolve_zerotts_thread_budget(4, pipelined=True) == (3, 1)

    monkeypatch.setenv(ZeroTtsEnv.GGML_THREADS, "invalid")
    monkeypatch.setenv(ZeroTtsEnv.CODEC_THREADS, "-5")
    assert resolve_zerotts_thread_budget(4, pipelined=True) == (4, 1)


def test_zerotts_engine_codec_int8_binding_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test _init_neural_codec binds INT8 ONNX session when present and falls back gracefully."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    voices = (ZEROTTS_VOICES[0],)
    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 123456
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    fake_tokenizer = Mock(return_value=[1, 2, 3])
    fake_decoder = MagicMock()
    fake_decoder._decode_step_sess = "FP32_SESSION"
    fake_codec_cls = Mock(return_value=fake_decoder)

    # 1. codec_int8=False (default) leaves FP32 session alone
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_fp32 = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=False,
        )
        assert engine_fp32._codec._decode_step_sess == "FP32_SESSION"

    # 2. codec_int8=True when INT8 asset file exists replaces session
    int8_path = model_dir / "onnx" / "codec" / ZeroTtsFile.DECODE_STEP_INT8_ONNX
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    int8_path.write_bytes(b"INT8_DUMMY_ONNX")
    fake_ort_session = MagicMock()

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
        patch("onnxruntime.InferenceSession", return_value=fake_ort_session) as mock_ort,
    ):
        engine_int8 = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=True,
        )
        assert engine_int8._codec._decode_step_sess is fake_ort_session
        mock_ort.assert_called_once()
        assert mock_ort.call_args[0][0] == str(int8_path)
        assert mock_ort.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
        assert mock_ort.call_args.kwargs["sess_options"] is not None

    # 3. codec_int8=True when INT8 asset is missing gracefully falls back to FP32
    int8_path.unlink()
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        fake_decoder._decode_step_sess = "FP32_FALLBACK_SESSION"
        engine_missing = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=True,
        )
        assert engine_missing._codec._decode_step_sess == "FP32_FALLBACK_SESSION"

    # 4. codec_int8=True when session creation raises exception retains FP32 session
    int8_path.write_bytes(b"INT8_CORRUPT_ONNX")
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
        patch("onnxruntime.InferenceSession", side_effect=RuntimeError("Corrupt INT8 file")),
    ):
        fake_decoder._decode_step_sess = "FP32_RETAINED_ON_ERROR"
        engine_fail = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=True,
        )
        assert engine_fail._codec._decode_step_sess == "FP32_RETAINED_ON_ERROR"

    # 5. codec_int8=True when decoder lacks _decode_step_sess attribute
    fake_decoder_no_attr = MagicMock(spec=[])
    fake_codec_cls_no_attr = Mock(return_value=fake_decoder_no_attr)
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls_no_attr),
    ):
        engine_no_attr = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=True,
        )
        assert not hasattr(engine_no_attr._codec, "_decode_step_sess")


def test_zerotts_engine_edge_env_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test ZeroTtsGgmlEngine resolves codec_int8 via argument, model hint, and edge host CPU."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    q4_path = model_dir / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL
    q4_path.write_bytes(b"GGUF_Q4")
    generic_path = model_dir / "custom.gguf"
    generic_path.write_bytes(b"GGUF_CUSTOM")

    voices = (ZEROTTS_VOICES[0],)
    fake_cdll = MagicMock()
    fake_cdll.zerotts_init_from_file.return_value = 123456
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    fake_tokenizer = Mock(return_value=[1, 2, 3])
    fake_decoder = MagicMock()
    fake_codec_cls = Mock(return_value=fake_decoder)

    # 1. Explicit codec_int8=True argument
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_true = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
            codec_int8=True,
        )
        assert engine_true.codec_int8 is True

    # 2. Explicit codec_int8=False argument
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_false = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=q4_path,
            voices=voices,
            codec_int8=False,
        )
        assert engine_false.codec_int8 is False

    # 3. Model hint auto-detection: Q4 activates INT8, Q8 retains FP32
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_q4 = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=q4_path,
            voices=voices,
        )
        assert engine_q4.codec_int8 is True

        engine_q8 = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=gguf_path,
            voices=voices,
        )
        assert engine_q8.codec_int8 is False

    # 4. Unset on edge CPU (SSE4) auto-enables INT8 for generic models
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.SSE4
    )
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_edge = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=generic_path,
            voices=voices,
        )
        assert engine_edge.codec_int8 is True

    # 5. Unset on desktop CPU (AVX2) leaves INT8 disabled for generic models
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )
    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=fake_tokenizer),
        patch("zerotts.codec.MossCodecDecoder", fake_codec_cls),
    ):
        engine_desktop = ZeroTtsGgmlEngine(
            model_dir=model_dir,
            gguf_path=generic_path,
            voices=voices,
        )
        assert engine_desktop.codec_int8 is False


def test_quantize_codec_math_helpers() -> None:
    """Test fidelity verification metric calculations in tools.quantize_codec."""
    from tools.quantize_codec import (
        compute_cosine_similarity,
        compute_nmse,
        compute_spectral_l1,
    )

    # Identical arrays
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(compute_cosine_similarity(x, x) - 1.0) < 1e-6
    assert abs(compute_nmse(x, x)) < 1e-6
    assert abs(compute_spectral_l1(x, x)) < 1e-6

    # Orthogonal arrays
    y = np.array([2.0, -1.0, 4.0, -3.0])
    assert abs(compute_cosine_similarity(x, y)) < 1e-6

    # Zero arrays
    zeros = np.zeros(4)
    assert compute_cosine_similarity(zeros, zeros) == 1.0
    assert compute_cosine_similarity(x, zeros) == 0.0
    assert compute_nmse(zeros, zeros) == 0.0
    assert compute_spectral_l1(zeros, zeros) == 0.0


def test_quantize_codec_pipeline_helpers(tmp_path: Path) -> None:
    """Test quantization pipeline helpers including sha256 and state builder."""
    import hashlib

    from tools.quantize_codec import (
        _build_synthetic_streaming_state,
        _file_sha256,
        quantize_moss_codec_step,
    )

    # File sha256
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"hello_world")
    digest = hashlib.sha256(b"hello_world").hexdigest()
    assert _file_sha256(sample) == digest

    # Synthetic streaming state
    meta = {
        "streaming_decode": {
            "transformer_offsets": [{"input_name": "in_off", "shape": [1, 1]}],
            "attention_caches": [
                {
                    "offset_input_name": "att_off",
                    "offset_shape": [1],
                    "cached_keys_input_name": "keys",
                    "cache_shape": [1, 2, 3],
                    "cached_values_input_name": "vals",
                    "cached_positions_input_name": "pos",
                    "positions_shape": [1, 4],
                }
            ],
        }
    }
    state = _build_synthetic_streaming_state(meta)
    assert "in_off" in state
    assert "att_off" in state
    assert "keys" in state
    assert "vals" in state
    assert "pos" in state
    assert state["pos"][0, 0] == -1

    # Missing source file
    empty_dir = tmp_path / "empty_codec"
    empty_dir.mkdir()
    assert quantize_moss_codec_step(empty_dir) is None

    # Missing meta_path without skip_verify returns None
    src_dir = tmp_path / "codec_missing_meta"
    src_dir.mkdir()
    (src_dir / ZeroTtsFile.DECODE_STEP_ONNX).write_bytes(b"dummy_src")
    fake_ort_quant = MagicMock()
    fake_ort_quant.quantize_dynamic.side_effect = lambda **kwargs: Path(
        kwargs["model_output"]
    ).write_bytes(b"dummy_int8")
    with patch(
        "importlib.import_module",
        side_effect=lambda name: fake_ort_quant if "onnx" in name else MagicMock(),
    ):
        assert quantize_moss_codec_step(src_dir, skip_verify=False) is None
        # With skip_verify=True, missing meta_path allows quantization to proceed
        int8_res = quantize_moss_codec_step(src_dir, skip_verify=True)
        assert int8_res is not None
        assert int8_res.is_file()


def test_zerotts_advance_tail_countdown() -> None:
    """Test tail countdown advance logic for post-EOA frame flushing."""
    from wyoming_vietnamese.zerotts_engine import ZeroTtsGgmlEngine

    # Before EOA
    tail, should_stop = ZeroTtsGgmlEngine._advance_tail_countdown(-1, is_eoa=False)
    assert tail == -1
    assert should_stop is False

    # EOA triggered with extra_frames=1
    tail, should_stop = ZeroTtsGgmlEngine._advance_tail_countdown(-1, is_eoa=True, extra_frames=1)
    assert tail == 1
    assert should_stop is False

    # First tail frame consumed
    tail, should_stop = ZeroTtsGgmlEngine._advance_tail_countdown(1, is_eoa=False, extra_frames=1)
    assert tail == 0
    assert should_stop is True


def test_zerotts_resolve_engine_options_max_codebooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _resolve_engine_options codebook depth resolution and bounding."""
    from wyoming_vietnamese.zerotts_engine import _resolve_engine_options

    # Explicit override within range
    _, _, _, _, cbk = _resolve_engine_options(2, None, None, max_codebooks=10)
    assert cbk == 10

    # Explicit override clamped to minimum (4) and maximum (16)
    _, _, _, _, cbk_min = _resolve_engine_options(2, None, None, max_codebooks=1)
    assert cbk_min == ZeroTtsCodebook.MIN
    _, _, _, _, cbk_max = _resolve_engine_options(2, None, None, max_codebooks=32)
    assert cbk_max == ZeroTtsCodebook.MAX

    # Environment variable override
    monkeypatch.setenv(ZeroTtsEnv.MAX_CODEBOOKS, "8")
    _, _, _, _, cbk_env = _resolve_engine_options(2, None, None)
    assert cbk_env == 8
    monkeypatch.delenv(ZeroTtsEnv.MAX_CODEBOOKS, raising=False)

    # Edge CPU defaults to 12
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.is_zerotts_edge_variant", lambda: True)
    _, _, _, _, cbk_edge = _resolve_engine_options(2, None, None)
    assert cbk_edge == ZeroTtsCodebook.MEDIUM

    # Standard/desktop CPU defaults to 16
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.is_zerotts_edge_variant", lambda: False)
    _, _, _, _, cbk_desktop = _resolve_engine_options(2, None, None)
    assert cbk_desktop == ZeroTtsCodebook.DEFAULT

    # Quality tier defaults when max_codebooks is not explicitly set
    monkeypatch.setenv(ZeroTtsEnv.QUALITY, "high")
    _, _, _, _, cbk_q_high = _resolve_engine_options(2, None, None)
    assert cbk_q_high == ZeroTtsCodebook.HIGH

    monkeypatch.setenv(ZeroTtsEnv.QUALITY, "medium")
    _, _, _, _, cbk_q_med = _resolve_engine_options(2, None, None)
    assert cbk_q_med == ZeroTtsCodebook.MEDIUM

    monkeypatch.setenv(ZeroTtsEnv.QUALITY, "low")
    _, _, _, _, cbk_q_low = _resolve_engine_options(2, None, None)
    assert cbk_q_low == ZeroTtsCodebook.LOW
    monkeypatch.delenv(ZeroTtsEnv.QUALITY, raising=False)


@pytest.mark.parametrize(
    ("max_cbk", "expected"),
    [
        (12, [*range(1, 13), 0, 0, 0, 0]),
        (16, list(range(1, 17))),
    ],
)
def test_zerotts_zero_residual_codebooks(max_cbk: int, expected: list[int]) -> None:
    """Test _zero_residual_codebooks clears tokens beyond max_codebooks."""
    from wyoming_vietnamese.zerotts_engine import ZeroTtsGgmlEngine

    buf_type = ctypes.c_int32 * 16
    buf = buf_type(*range(1, 17))
    ZeroTtsGgmlEngine._zero_residual_codebooks(buf, max_cbk, 16)
    assert list(buf) == expected


def test_zerotts_engine_initialization_sets_max_codebooks(tmp_path: Path) -> None:
    """Test engine initialization binds max_codebooks to native library and avoids env pollution."""
    engine, fake_cdll, _, _ = _setup_engine_fixture(tmp_path, max_codebooks=10)
    assert engine.max_codebooks == 10
    fake_cdll.zerotts_set_max_codebooks.assert_called_once_with(123456, 10)
    # Ensure os.environ is NOT mutated
    assert os.environ.get(ZeroTtsEnv.MAX_CODEBOOKS) is None


def test_zerotts_engine_initialization_without_native_set_max_codebooks(tmp_path: Path) -> None:
    """Test engine keeps max_codebooks at full depth without native set_max_codebooks."""
    model_dir, gguf_path = _setup_mock_zerotts_assets(tmp_path)
    voices = (ZEROTTS_VOICES[0], ZEROTTS_VOICES[1])

    fake_cdll = MagicMock(
        spec=["zerotts_init_from_file", "zerotts_hparams_of", "zerotts_sampling_defaults"]
    )
    fake_cdll.zerotts_init_from_file.return_value = 123456
    dummy_hp = _ZeroTtsHParams(d_model=64, n_voice_queries=32, num_codebooks=8)
    fake_cdll.zerotts_hparams_of.return_value = ctypes.pointer(dummy_hp)

    with (
        patch("wyoming_vietnamese.zerotts_engine.resolve_zerotts_ggml_lib", return_value=fake_cdll),
        patch("zerotts.tokenizer.load_tokenizer", return_value=Mock(return_value=[1, 2, 3])),
        patch("zerotts.codec.MossCodecDecoder", return_value=MagicMock()),
    ):
        engine = ZeroTtsGgmlEngine(
            model_dir=model_dir, gguf_path=gguf_path, voices=voices, max_codebooks=4
        )
        assert engine.max_codebooks == 8
