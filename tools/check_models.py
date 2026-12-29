"""Compare the remote speech model catalogues with the local pins."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from email.message import Message
from hashlib import sha256
from pathlib import Path
from typing import Final, Protocol
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wyoming_vietnamese.const import (
    DEFAULT_STT_ENGINE,
    HUGGINGFACE_API_MODELS_URL,
    HUGGINGFACE_BASE_URL,
    ZEROTTS_REPO_ID,
    NghiTtsFile,
    ZeroTtsFile,
)
from wyoming_vietnamese.const import (
    NGHITTS_MODEL_BASE_URL as _NGHITTS_MODEL_BASE_URL_SOURCE,
)
from wyoming_vietnamese.stt_model import (
    DEFAULT_STT_MODEL,
    STT_MODELS,
    AnySttModel,
)
from wyoming_vietnamese.tts_model import (
    CODEC_ENCODER,
    NGHITTS_VOICES,
    VOICE_ENCODER,
    ZEROTTS_MODEL,
    ZEROTTS_VOICES,
    EncoderSpec,
    NghiTtsArtifact,
    NghiTtsVoiceSpec,
    normalize_voice_id,
)

_USER_AGENT: Final = "wyoming-vietnamese-model-check/1.0"
_DEFAULT_TIMEOUT_SECONDS: Final = 60
_TINYASR_COMMIT: Final = Path(__file__).resolve().parent / "src" / "TINYASR_COMMIT"
_TINYASR_REF_URL: Final = "https://api.github.com/repos/dkaraush/tinyasr/git/ref/heads/main"
_HASH_WORKERS: Final = 4
_HF_API_BASE_URL: Final = HUGGINGFACE_API_MODELS_URL
_NGHITTS_MODEL_BASE_URL: Final = _NGHITTS_MODEL_BASE_URL_SOURCE.rstrip("/")
_MAX_JSON_RESPONSE_BYTES: Final = 4 * 1024 * 1024
_SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_PATTERN: Final = re.compile(r"[0-9a-f]{40}")
_REPO_PATTERN: Final = re.compile(r"""repo\s*=\s*["'](?P<repo>[^"']+)["']""")
_PIN_VALUE: Final = r"""["'](?P<value>[^"']+)["']"""
_HF_REVISION_PIN: Final = re.compile(_REPO_PATTERN.pattern + r"\s*,\s*revision\s*=\s*" + _PIN_VALUE)
_ZEROTTS_REVISION_PIN: Final = re.compile(
    r"repo\s*=\s*ZEROTTS_REPO_ID\s*,\s*revision\s*=\s*" + _PIN_VALUE
)
_CODEC_PIN: Final = re.compile(
    r"""ZEROTTS_CODEC_INT8_SHA256\s*=\s*["'](?P<value>[0-9a-fA-F]{64})["']"""
)
_STT_PIN: Final = re.compile(
    r"""SttArtifact\(\s*["'](?P<file>[^"']+)["']\s*,\s*["'][^"']*["']\s*,\s*""" + _PIN_VALUE
)
_FILE_EXPR: Final = r"""(?:ZeroTtsFile\.\w+|f?["'][^"']*["'])"""
_ZEROTTS_PIN: Final = re.compile(
    rf"ZeroTtsArtifact\(\s*(?P<file>{_FILE_EXPR})\s*,\s*{_FILE_EXPR}\s*,\s*" + _PIN_VALUE
)
_VOICE_ARGS: Final = r"""\(\s*["'](?P<key>[^"']+)["']\s*,\s*["'](?P<name>[^"']*)["']\s*,\s*"""
_NGHITTS_VOICE_PIN: Final = re.compile(
    r"\b(?P<func>_voice|_south_voice)" + _VOICE_ARGS + _PIN_VALUE
)
_ZEROTTS_VOICE_PIN: Final = re.compile(
    r"\b_zerotts_voice" + _VOICE_ARGS + r"""(?:["'][^"']*["']\s*,\s*)+""" + _PIN_VALUE
)
_NGHITTS_CONFIG_PIN_PATTERN: Final = re.compile(
    r"(?P<const_name>_NGHITTS_(?:COMMON|SOUTH)_CONFIG_SHA256)\s*=\s*"
    r"""["'](?P<digest>[^"']+)["']"""
)
_NGHITTS_CONFIG_CONSTANT_BY_DECLARATION: Final[dict[str, str]] = {
    "_voice": "_NGHITTS_COMMON_CONFIG_SHA256",
    "_south_voice": "_NGHITTS_SOUTH_CONFIG_SHA256",
}
_REVISION_PATTERN: Final = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_ZEROTTS_CORE_FILES: Final = tuple(artifact.remote_name for artifact in ZEROTTS_MODEL.artifacts)
_LINK_HEADER_PATTERN: Final = re.compile(r"<([^>]+)>([^,]*)")
_REL_PARAM_PATTERN: Final = re.compile(r"""\brel\s*=\s*(?:"([^"]*)"|([^"\s,;]+))""", re.IGNORECASE)
_MAX_TREE_PAGES: Final = 1000
_BUNDLED_ASSETS_DIR: Final[Path] = (
    Path(__file__).resolve().parent.parent / "wyoming_vietnamese" / "assets"
)
_ZEROTTS_LOCAL_ARTIFACT_NAMES: Final[frozenset[str]] = frozenset(
    {f"onnx/codec/{ZeroTtsFile.DECODE_STEP_INT8_ONNX}"}
)


class ModelCheckError(RuntimeError):
    """Report malformed or unavailable remote model metadata."""


@dataclass(frozen=True, slots=True)
class ArtifactComparison:
    """Compare one local artifact pin with its remote digest."""

    remote_name: str
    local_sha256: str | None
    remote_sha256: str | None
    remote_present: bool = True

    @property
    def status(self) -> str:
        """Return the comparison status for this artifact."""
        if not self.remote_present:
            return "REMOVED"
        if self.remote_sha256 is None:
            return "UNKNOWN"
        if self.local_sha256 is None:
            return "NEW"
        return "MATCH" if self.local_sha256 == self.remote_sha256 else "CHANGED"


@dataclass(frozen=True, slots=True)
class VoiceComparison:
    """Compare one local TTS voice with a remote voice entry."""

    name: str
    voice_id: str | None
    artifacts: tuple[ArtifactComparison, ...]

    @property
    def status(self) -> str:
        """Return the aggregate comparison status for this voice."""
        statuses = {artifact.status for artifact in self.artifacts}
        if "CHANGED" in statuses:
            return "CHANGED"
        if "REMOVED" in statuses:
            return "REMOVED"
        if "UNKNOWN" in statuses:
            return "UNKNOWN"
        return "NEW" if "NEW" in statuses else "MATCH"


@dataclass(frozen=True, slots=True)
class TtsComparison:
    """Compare the complete local and remote TTS catalogues."""

    remote_names: tuple[str, ...]
    local_names: tuple[str, ...]
    voices: tuple[VoiceComparison, ...]
    hashes_checked: bool

    @property
    def added_names(self) -> tuple[str, ...]:
        """Return remote voices not yet present in the local catalogue."""
        local_names = set(self.local_names)
        return tuple(name for name in self.remote_names if name not in local_names)

    @property
    def removed_names(self) -> tuple[str, ...]:
        """Return local voices no longer present in the remote catalogue."""
        remote_names = set(self.remote_names)
        return tuple(name for name in self.local_names if name not in remote_names)

    @property
    def needs_update(self) -> bool:
        """Return whether the local TTS model definitions need review."""
        return bool(
            self.added_names
            or self.removed_names
            or any(voice.status in {"CHANGED", "NEW", "REMOVED"} for voice in self.voices)
        )


@dataclass(frozen=True, slots=True)
class HfModelComparison:
    """Compare one local model pin with Hugging Face."""

    engine: str
    repo: str
    local_revision: str
    remote_revision: str
    artifacts: tuple[ArtifactComparison, ...]

    @property
    def revision_changed(self) -> bool:
        """Return whether the remote repository head moved past the local pin."""
        return self.remote_revision != self.local_revision

    @property
    def needs_update(self) -> bool:
        """Return whether this model definition needs review."""
        return self.revision_changed or any(
            artifact.status in {"CHANGED", "NEW", "REMOVED"} for artifact in self.artifacts
        )


SttModelComparison = HfModelComparison


@dataclass(frozen=True, slots=True)
class SttComparison:
    """Compare the local STT revisions and required files with Hugging Face."""

    models: tuple[SttModelComparison, ...]

    def _default_model(self) -> SttModelComparison | None:
        """Return the comparison entry for the default STT engine."""
        for model in self.models:
            if model.engine == DEFAULT_STT_ENGINE:
                return model
        return self.models[0] if self.models else None

    @property
    def repo(self) -> str:
        """Return the default STT model repository."""
        default = self._default_model()
        return default.repo if default else DEFAULT_STT_MODEL.repo

    @property
    def local_revision(self) -> str:
        """Return the default STT model local revision."""
        default = self._default_model()
        return default.local_revision if default else DEFAULT_STT_MODEL.revision

    @property
    def remote_revision(self) -> str:
        """Return the default STT model remote revision."""
        default = self._default_model()
        return default.remote_revision if default else ""

    @property
    def artifacts(self) -> tuple[ArtifactComparison, ...]:
        """Return all artifact comparisons across all STT models."""
        return tuple(artifact for model in self.models for artifact in model.artifacts)

    @property
    def revision_changed(self) -> bool:
        """Return whether any remote repository head moved past the local pin."""
        return any(model.revision_changed for model in self.models)

    @property
    def needs_update(self) -> bool:
        """Return whether any local STT model definition needs review."""
        return any(model.needs_update for model in self.models)


@dataclass(frozen=True, slots=True)
class ZeroTtsComparison:
    """Compare the local ZeroTTS voice catalogue and required files with Hugging Face."""

    repo: str
    remote_revision: str
    remote_voice_ids: tuple[str, ...]
    local_voice_ids: tuple[str, ...]
    artifacts: tuple[ArtifactComparison, ...]
    voices: tuple[VoiceComparison, ...] = ()
    hashes_checked: bool = True
    encoders: tuple[HfModelComparison, ...] = ()

    @property
    def revision_changed(self) -> bool:
        """Return whether the remote repository head moved past the local pin."""
        return self.remote_revision != ZEROTTS_MODEL.revision

    @property
    def added_voice_ids(self) -> tuple[str, ...]:
        """Return remote voice IDs not present in the local catalogue."""
        local = set(self.local_voice_ids)
        return tuple(v for v in self.remote_voice_ids if v not in local)

    @property
    def removed_voice_ids(self) -> tuple[str, ...]:
        """Return local voice IDs no longer present in the remote repository."""
        remote = set(self.remote_voice_ids)
        return tuple(v for v in self.local_voice_ids if v not in remote)

    @property
    def needs_update(self) -> bool:
        """Return whether the local ZeroTTS model or voice catalogue needs review."""
        return bool(
            self.revision_changed
            or self.added_voice_ids
            or self.removed_voice_ids
            or any(encoder.needs_update for encoder in self.encoders)
            or any(artifact.status in {"CHANGED", "NEW", "REMOVED"} for artifact in self.artifacts)
            or any(voice.status in {"CHANGED", "NEW", "REMOVED"} for voice in self.voices)
        )


@dataclass(frozen=True, slots=True)
class RuntimeComparison:
    """Compare the native source pin separately from the Hugging Face weights."""

    local_revision: str
    remote_revision: str

    @property
    def needs_update(self) -> bool:
        """Flag upstream changes for review without automatically building new code."""
        return self.local_revision != self.remote_revision


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Hold the complete remote-versus-local comparison result."""

    tts: TtsComparison
    stt: SttComparison
    zerotts: ZeroTtsComparison
    tinyasr_runtime: RuntimeComparison | None = None

    @property
    def nghitts(self) -> TtsComparison:
        """Return the NghiTTS comparison."""
        return self.tts

    @property
    def needs_update(self) -> bool:
        """Return whether any local model definition needs review."""
        return (
            self.tts.needs_update
            or self.stt.needs_update
            or self.zerotts.needs_update
            or (self.tinyasr_runtime is not None and self.tinyasr_runtime.needs_update)
        )


class _JsonResponseList(list[object]):
    """JSON list response with optional attached HTTP response headers."""

    headers: Message | None = None
    url: str | None = None


def _iter_link_headers(headers: object) -> list[str]:
    """Collect raw Link header strings from response headers."""
    if isinstance(headers, Message):
        vals = headers.get_all("Link")
        return list(vals) if vals else []
    if isinstance(headers, Mapping):
        val = headers.get("Link")
        if isinstance(val, str):
            return [val]
        if isinstance(val, (list, tuple)):
            return [str(item) for item in val if item is not None]
    return []


def _extract_next_link(headers: object, current_url: str) -> str | None:
    """Extract the next page URL from HTTP Link headers with rel="next"."""
    for link_header in _iter_link_headers(headers):
        for match in _LINK_HEADER_PATTERN.finditer(link_header):
            target = match.group(1).strip()
            params = match.group(2)
            rel_match = _REL_PARAM_PATTERN.search(params)
            if not rel_match:
                continue
            rel_val = (rel_match.group(1) or rel_match.group(2) or "").lower()
            if "next" in rel_val.split():
                return urljoin(current_url, target)
    return None


def _request_json(url: str, timeout: int) -> object:
    """Fetch and decode one JSON API response."""
    request = Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(request, timeout=timeout) as response:
            return _handle_json_response(response)
    except Exception as err:
        raise ModelCheckError(f"Could not fetch JSON from {url}: {err}") from err


class _ReadableResponse(Protocol):
    """Minimal protocol for readable HTTP response streams."""

    def read(self, size: int = -1, /) -> bytes:
        """Read up to size bytes from the response stream."""
        ...


def _extract_response_url(response: _ReadableResponse) -> str | None:
    """Extract a response URL from an HTTP response or test double."""
    url_attr = getattr(response, "url", None)
    if isinstance(url_attr, str):
        return url_attr
    geturl = getattr(response, "geturl", None)
    if isinstance(geturl, Callable):
        result = geturl()
        if isinstance(result, str):
            return result
    return None


def _handle_json_response(response: _ReadableResponse) -> object:
    """Decode a size-bounded JSON response, preserving headers on list results."""
    body = bytearray()
    while True:
        read_size = min(64 * 1024, _MAX_JSON_RESPONSE_BYTES - len(body) + 1)
        chunk = response.read(read_size)
        if not chunk:
            break
        body.extend(chunk)
        if len(body) > _MAX_JSON_RESPONSE_BYTES:
            raise ValueError(f"JSON response exceeds {_MAX_JSON_RESPONSE_BYTES} bytes")
    data = json.loads(body)
    headers = getattr(response, "headers", None)
    response_url = _extract_response_url(response)
    if isinstance(data, list):
        result = _JsonResponseList(data)
        result.headers = headers
        result.url = response_url
        return result
    return data


def _request_sha256(url: str, timeout: int) -> str | None:
    """Stream one remote artifact and return its digest, or None for HTTP 404."""
    request = Request(url, headers={"User-Agent": _USER_AGENT})
    digest = sha256()
    try:
        with urlopen(request, timeout=timeout) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
    except HTTPError as err:
        if err.code == 404:
            err.close()
            return None
        raise ModelCheckError(f"Could not hash remote artifact {url}: {err}") from err
    except Exception as err:
        raise ModelCheckError(f"Could not hash remote artifact {url}: {err}") from err
    return digest.hexdigest()


def _require_dict(value: object, context: str) -> dict[str, object]:
    """Validate one decoded JSON object."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ModelCheckError(f"Unexpected JSON object from {context}")
    return value


def _require_string(value: object, context: str) -> str:
    """Validate one decoded JSON string."""
    if not isinstance(value, str) or not value:
        raise ModelCheckError(f"Missing string field {context}")
    return value


def _require_string_list(value: object, context: str) -> tuple[str, ...]:
    """Validate one decoded JSON string list."""
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ModelCheckError(f"Missing string list {context}")
    return tuple(value)


def _normalize_sha256_digest(value: object) -> str | None:
    """Return a validated SHA-256 digest from a Hugging Face LFS OID."""
    if not isinstance(value, str):
        return None
    digest = value.removeprefix("sha256:")
    return digest if _SHA256_PATTERN.fullmatch(digest) else None


def _sha256_file(path: Path, chunk_size: int = 64 * 1024) -> str:
    """Calculate the SHA-256 digest of a file incrementally."""
    hasher = sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _remote_voice_names(timeout: int) -> tuple[str, ...]:
    """Read the NghiTTS voice catalogue."""
    payload = _require_dict(
        _request_json(f"{_NGHITTS_MODEL_BASE_URL.rsplit('/', 1)[0]}/models", timeout),
        "NghiTTS model catalogue",
    )
    return _require_string_list(payload.get("models"), "NghiTTS models")


def _artifact_url(artifact: NghiTtsArtifact) -> str:
    """Build the URL for one NghiTTS voice artifact."""
    return f"{_NGHITTS_MODEL_BASE_URL}/{quote(artifact.remote_name, safe='')}"


def _remote_voice_artifacts(
    artifacts: tuple[NghiTtsArtifact, ...],
    futures: tuple[Future[str | None], ...],
) -> tuple[ArtifactComparison, ...]:
    """Build artifact comparisons from futures submitted to the shared pool."""
    comparisons: list[ArtifactComparison] = []
    for artifact, future in zip(artifacts, futures, strict=True):
        remote_sha256 = future.result()
        comparisons.append(
            ArtifactComparison(
                artifact.remote_name,
                artifact.sha256 or None,
                remote_sha256,
                remote_sha256 is not None,
            )
        )
    return tuple(comparisons)


def _slugify_voice_name(name: str) -> str:
    """Return the repository's conventional ID form for a display name."""
    return normalize_voice_id(name)


def _voice_artifacts_for_name(name: str) -> tuple[NghiTtsArtifact, ...]:
    """Build the standard NghiTTS artifact names for a display name."""
    return tuple(
        NghiTtsArtifact(remote_name, local_name, "")
        for remote_name, local_name in (
            (f"{name}.onnx", NghiTtsFile.MODEL),
            (f"{name}.onnx.json", NghiTtsFile.CONFIG),
        )
    )


def _compare_tts_hashed(
    remote_names: tuple[str, ...],
    local_by_name: Mapping[str, NghiTtsVoiceSpec],
    timeout: int,
) -> list[VoiceComparison]:
    """Compare remote NghiTTS voices while fetching and hashing artifacts."""
    remote_jobs: list[
        tuple[
            str,
            str | None,
            tuple[NghiTtsArtifact, ...],
            tuple[Future[str | None], ...],
        ]
    ] = []
    executor = ThreadPoolExecutor(max_workers=_HASH_WORKERS)
    try:
        for name in remote_names:
            local_voice = local_by_name.get(name)
            artifacts = local_voice.artifacts if local_voice else _voice_artifacts_for_name(name)
            futures = tuple(
                executor.submit(_request_sha256, _artifact_url(artifact), timeout)
                for artifact in artifacts
            )
            remote_jobs.append((name, local_voice.id if local_voice else None, artifacts, futures))
        return [
            VoiceComparison(name, voice_id, _remote_voice_artifacts(artifacts, futures))
            for name, voice_id, artifacts, futures in remote_jobs
        ]
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _compare_tts_unhashed(
    remote_names: tuple[str, ...],
    local_by_name: Mapping[str, NghiTtsVoiceSpec],
) -> list[VoiceComparison]:
    """Compare remote NghiTTS voices without fetching or hashing artifacts."""
    voices: list[VoiceComparison] = []
    for name in remote_names:
        local_voice = local_by_name.get(name)
        artifacts = local_voice.artifacts if local_voice else _voice_artifacts_for_name(name)
        comparisons = tuple(
            ArtifactComparison(artifact.remote_name, artifact.sha256 or None, None)
            for artifact in artifacts
        )
        voices.append(VoiceComparison(name, local_voice.id if local_voice else None, comparisons))
    return voices


def _compare_tts(timeout: int, *, hash_artifacts: bool) -> TtsComparison:
    """Compare the NghiTTS remote catalogue and artifacts with local pins."""
    remote_names = _remote_voice_names(timeout)
    local_by_name = {voice.name: voice for voice in NGHITTS_VOICES}
    voices = (
        _compare_tts_hashed(remote_names, local_by_name, timeout)
        if hash_artifacts
        else _compare_tts_unhashed(remote_names, local_by_name)
    )

    remote_name_set = set(remote_names)
    for local_voice in NGHITTS_VOICES:
        if local_voice.name in remote_name_set:
            continue
        comparisons = tuple(
            ArtifactComparison(artifact.remote_name, artifact.sha256, None, False)
            for artifact in local_voice.artifacts
        )
        voices.append(VoiceComparison(local_voice.name, local_voice.id, comparisons))

    return TtsComparison(
        remote_names,
        tuple(voice.name for voice in NGHITTS_VOICES),
        tuple(voices),
        hash_artifacts,
    )


def _remote_hf_revision(repo: str, timeout: int) -> str:
    """Read the current revision for a Hugging Face repository."""
    url = f"{_HF_API_BASE_URL}/{quote(repo, safe='/')}"
    payload = _require_dict(_request_json(url, timeout), f"Hugging Face model {repo}")
    revision = _require_string(payload.get("sha"), "Hugging Face model sha")
    if not _REVISION_PATTERN.fullmatch(revision):
        raise ModelCheckError(
            f"Hugging Face model {repo} returned an invalid revision: {revision!r}"
        )
    return revision


def _validate_tree_url(candidate_url: str, expected_tree_url: str) -> None:
    """Validate that candidate_url matches the scheme, host, and tree endpoint path."""
    expected = urlsplit(expected_tree_url)
    candidate = urlsplit(candidate_url)
    if (
        candidate.scheme.lower() != expected.scheme.lower()
        or candidate.netloc.lower() != expected.netloc.lower()
        or candidate.path != expected.path
    ):
        raise ModelCheckError(
            f"URL {candidate_url!r} is outside expected Hugging Face tree endpoint "
            f"{expected_tree_url!r}"
        )


def _parse_hf_tree_entry(raw_entry: object, repo: str) -> tuple[str, str | None] | None:
    """Extract the file path and SHA-256 digest from one Hugging Face tree entry.

    Returns None if the entry type is not 'file'.
    """
    entry = _require_dict(raw_entry, f"Hugging Face model tree for {repo}")
    if entry.get("type") != "file":
        return None
    path = _require_string(entry.get("path"), "Hugging Face tree path")
    lfs = entry.get("lfs")
    if isinstance(lfs, dict):
        return path, _normalize_sha256_digest(lfs.get("oid"))
    # Non-LFS entries expose git blob OIDs, not comparable SHA-256 digests; keep them
    # UNKNOWN without making the comparison require an update.
    return path, None


def _collect_tree_page_entries(
    payload: list[object],
    repo: str,
    entries: dict[str, str | None],
) -> None:
    """Parse valid file entries from a Hugging Face tree payload page into the entries map.

    Args:
        payload: List of raw tree entry objects from the API response.
        repo: Hugging Face repository identifier.
        entries: Target dictionary mapping file path to SHA-256 digest or None.
    """
    for raw_entry in payload:
        parsed = _parse_hf_tree_entry(raw_entry, repo)
        if parsed is not None:
            path, digest = parsed
            entries[path] = digest


def _remote_hf_tree_entries(repo: str, revision: str, timeout: int) -> dict[str, str | None]:
    """Read remote file paths and SHA-256 digests from a Hugging Face repository tree."""
    expected_tree_url = (
        f"{_HF_API_BASE_URL}/{quote(repo, safe='/')}/tree/{quote(revision, safe='')}"
    )
    url: str | None = f"{expected_tree_url}?recursive=true"
    entries: dict[str, str | None] = {}
    visited_urls: set[str] = set()

    while url is not None:
        if url in visited_urls:
            raise ModelCheckError(
                f"Repeated URL in Hugging Face model tree pagination for {repo}: {url}"
            )
        if len(visited_urls) >= _MAX_TREE_PAGES:
            raise ModelCheckError(
                f"Exceeded maximum tree page count of {_MAX_TREE_PAGES} for {repo}"
            )
        visited_urls.add(url)
        payload = _request_json(url, timeout)
        if not isinstance(payload, list):
            raise ModelCheckError(f"Unexpected Hugging Face model tree response for {repo}")

        if response_url := getattr(payload, "url", None):
            _validate_tree_url(response_url, expected_tree_url)

        _collect_tree_page_entries(payload, repo, entries)

        headers = getattr(payload, "headers", None)
        next_url = _extract_next_link(headers, url)
        if next_url is not None:
            _validate_tree_url(next_url, expected_tree_url)
        url = next_url

    return entries


def _remote_stt_revision(timeout: int, spec: AnySttModel = DEFAULT_STT_MODEL) -> str:
    """Read the current Hugging Face repository revision for STT."""
    return _remote_hf_revision(spec.repo, timeout)


def _remote_stt_artifacts(
    revision: str, timeout: int, spec: AnySttModel = DEFAULT_STT_MODEL
) -> dict[str, str | None]:
    """Read remote SHA-256 digests for the pinned STT file names."""
    return _remote_hf_tree_entries(spec.repo, revision, timeout)


def _compare_stt_model(spec: AnySttModel, engine: str, timeout: int) -> SttModelComparison:
    """Compare one pinned STT model with the current Hugging Face head."""
    remote_revision = _remote_stt_revision(timeout, spec)
    remote_artifacts = _remote_stt_artifacts(remote_revision, timeout, spec)
    comparisons = tuple(
        ArtifactComparison(
            artifact.remote_name,
            artifact.sha256,
            remote_artifacts.get(artifact.remote_name),
            artifact.remote_name in remote_artifacts,
        )
        for artifact in spec.artifacts
    )
    return SttModelComparison(
        engine=engine,
        repo=spec.repo,
        local_revision=spec.revision,
        remote_revision=remote_revision,
        artifacts=comparisons,
    )


def _compare_stt(timeout: int) -> SttComparison:
    """Compare the pinned STT files with the current Hugging Face head."""
    models = tuple(_compare_stt_model(spec, engine, timeout) for engine, spec in STT_MODELS.items())
    return SttComparison(models)


def _parse_zerotts_voice_id(path: str) -> str | None:
    """Extract a valid ZeroTTS voice ID from one remote path, or return None."""
    if not path.startswith("voices/"):
        return None
    rel = path.removeprefix("voices/").strip("/")
    if rel.endswith("/voice.npz"):
        voice_id = rel.removesuffix("/voice.npz").strip()
    elif rel.endswith(".npz"):
        voice_id = rel.removesuffix(".npz").strip()
    else:
        return None
    return voice_id if voice_id and "/" not in voice_id else None


def _extract_zerotts_voice_ids(tree_paths: Iterable[str]) -> tuple[str, ...]:
    """Extract unique voice IDs from remote ZeroTTS voice paths."""
    voice_ids = {
        voice_id for path in tree_paths if (voice_id := _parse_zerotts_voice_id(path)) is not None
    }
    return tuple(sorted(voice_ids))


def _build_zerotts_artifact_comparison(
    remote_name: str,
    local_sha256: str | None,
    remote_entries: Mapping[str, str | None],
    fetched_hashes: Mapping[str, str | None],
    *,
    hash_artifacts: bool = True,
    bundled_assets_dir: Path = _BUNDLED_ASSETS_DIR,
) -> ArtifactComparison:
    """Build one artifact comparison for ZeroTTS, resolving remote presence and hashes."""
    if remote_name in _ZEROTTS_LOCAL_ARTIFACT_NAMES:
        candidate = bundled_assets_dir / remote_name
        if not candidate.is_file():
            flat_candidate = bundled_assets_dir / Path(remote_name).name
            if flat_candidate.is_file():
                candidate = flat_candidate
        if candidate.is_file():
            if local_sha256 is None:
                raise ModelCheckError(
                    f"Bundled ZeroTTS artifact {remote_name!r} has no pinned SHA-256 digest"
                )
            if hash_artifacts:
                actual_sha = _sha256_file(candidate)
                if actual_sha != local_sha256:
                    raise ModelCheckError(
                        f"Bundled ZeroTTS artifact {remote_name!r} does not match its pinned "
                        f"SHA-256 digest ({actual_sha} != {local_sha256}); refusing to "
                        "self-certify a modified local asset"
                    )
            return ArtifactComparison(
                remote_name=remote_name,
                local_sha256=local_sha256,
                remote_sha256=local_sha256 if hash_artifacts else None,
                remote_present=True,
            )
        return ArtifactComparison(
            remote_name=remote_name,
            local_sha256=local_sha256,
            remote_sha256=None,
            remote_present=False,
        )

    present = remote_name in remote_entries
    remote_sha = remote_entries.get(remote_name)
    if remote_sha is None and remote_name in fetched_hashes:
        remote_sha = fetched_hashes[remote_name]
        if remote_sha is None:
            present = False
    return ArtifactComparison(
        remote_name=remote_name,
        local_sha256=local_sha256,
        remote_sha256=remote_sha,
        remote_present=present,
    )


def _compare_encoder(
    spec: EncoderSpec, name: str, timeout: int, *, hash_artifacts: bool
) -> HfModelComparison:
    """Use LFS SHA-256 where available and hash other files at the same remote revision."""
    revision = _remote_hf_revision(spec.repo, timeout)
    entries = _remote_hf_tree_entries(spec.repo, revision, timeout)
    comparisons = []
    for artifact in spec.artifacts:
        path = artifact.remote_name
        present = path in entries
        digest = entries.get(path)
        if hash_artifacts and present and digest is None:
            url = f"{HUGGINGFACE_BASE_URL}/{spec.repo}/resolve/{revision}/{quote(path, safe='/')}"
            digest = _request_sha256(url, timeout)
            present = digest is not None
        comparisons.append(ArtifactComparison(path, artifact.sha256, digest, present))
    return HfModelComparison(name, spec.repo, spec.revision, revision, tuple(comparisons))


def _compare_zerotts(
    timeout: int,
    *,
    hash_artifacts: bool = True,
    bundled_assets_dir: Path = _BUNDLED_ASSETS_DIR,
    encoders: tuple[HfModelComparison, ...] = (),
) -> ZeroTtsComparison:
    """Compare the ZeroTTS voice catalogue and required files with Hugging Face."""
    remote_revision = _remote_hf_revision(ZEROTTS_REPO_ID, timeout)
    remote_entries = _remote_hf_tree_entries(ZEROTTS_REPO_ID, remote_revision, timeout)
    remote_voices = _extract_zerotts_voice_ids(remote_entries)
    local_voices = tuple(voice.id for voice in ZEROTTS_VOICES)

    fetched_hashes: dict[str, str | None] = {}
    if hash_artifacts:
        declared_artifacts = (
            *ZEROTTS_MODEL.artifacts,
            *(voice.artifact for voice in ZEROTTS_VOICES),
        )
        if missing_hashes := [
            art.remote_name
            for art in declared_artifacts
            if art.remote_name not in _ZEROTTS_LOCAL_ARTIFACT_NAMES
            and art.remote_name in remote_entries
            and remote_entries.get(art.remote_name) is None
        ]:
            with ThreadPoolExecutor(max_workers=min(len(missing_hashes), _HASH_WORKERS)) as pool:
                futures = {
                    name: pool.submit(
                        _request_sha256,
                        (
                            f"{HUGGINGFACE_BASE_URL}/{ZEROTTS_REPO_ID}/raw/"
                            f"{quote(remote_revision, safe='')}/{quote(name, safe='/')}"
                        ),
                        timeout,
                    )
                    for name in missing_hashes
                }
                fetched_hashes = {name: future.result() for name, future in futures.items()}

    artifact_comparisons = tuple(
        _build_zerotts_artifact_comparison(
            artifact.remote_name,
            artifact.sha256,
            remote_entries,
            fetched_hashes,
            hash_artifacts=hash_artifacts,
            bundled_assets_dir=bundled_assets_dir,
        )
        for artifact in ZEROTTS_MODEL.artifacts
    )

    voice_comparisons = tuple(
        VoiceComparison(
            voice.name,
            voice.id,
            (
                _build_zerotts_artifact_comparison(
                    voice.artifact.remote_name,
                    voice.artifact.sha256,
                    remote_entries,
                    fetched_hashes,
                    hash_artifacts=hash_artifacts,
                    bundled_assets_dir=bundled_assets_dir,
                ),
            ),
        )
        for voice in ZEROTTS_VOICES
    )

    return ZeroTtsComparison(
        repo=ZEROTTS_REPO_ID,
        remote_revision=remote_revision,
        remote_voice_ids=remote_voices,
        local_voice_ids=local_voices,
        artifacts=artifact_comparisons,
        voices=voice_comparisons,
        hashes_checked=hash_artifacts,
        encoders=encoders,
    )


def _compare_tinyasr_runtime(timeout: int) -> RuntimeComparison:
    """Check the exact Git pin consumed by build_tinyasr.sh against upstream main."""
    local = _TINYASR_COMMIT.read_text(encoding="utf-8").strip()
    if not _GIT_COMMIT_PATTERN.fullmatch(local):
        raise ModelCheckError(f"Invalid TinyASR commit in {_TINYASR_COMMIT}")
    response = _request_json(_TINYASR_REF_URL, timeout)
    ref = response.get("object") if isinstance(response, dict) else None
    remote = ref.get("sha") if isinstance(ref, dict) and ref.get("type") == "commit" else None
    if not isinstance(remote, str) or not _GIT_COMMIT_PATTERN.fullmatch(remote):
        raise ModelCheckError("Invalid TinyASR GitHub branch reference")
    return RuntimeComparison(local, remote)


def compare_models(
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
    *,
    hash_tts: bool = True,
    bundled_assets_dir: Path = _BUNDLED_ASSETS_DIR,
) -> ComparisonReport:
    """Compare remote metadata with local speech model definitions.

    ``hash_tts`` controls artifact-body hashing for both NghiTTS and ZeroTTS.
    ``bundled_assets_dir`` specifies the directory for local bundled assets.
    """
    return ComparisonReport(
        _compare_tts(timeout, hash_artifacts=hash_tts),
        _compare_stt(timeout),
        _compare_zerotts(
            timeout,
            hash_artifacts=hash_tts,
            bundled_assets_dir=bundled_assets_dir,
            encoders=(
                _compare_encoder(VOICE_ENCODER, "voice_encoder", timeout, hash_artifacts=hash_tts),
                _compare_encoder(CODEC_ENCODER, "codec_encoder", timeout, hash_artifacts=hash_tts),
            ),
        ),
        tinyasr_runtime=_compare_tinyasr_runtime(timeout),
    )


def _format_artifact(artifact: ArtifactComparison) -> str:
    """Format one artifact comparison for terminal output."""
    remote_sha = artifact.remote_sha256 or "unavailable"
    local_sha = artifact.local_sha256 or "none"
    return f"    {artifact.status:<7} {artifact.remote_name} local={local_sha} remote={remote_sha}"


def _print_tts_report(tts: TtsComparison) -> None:
    """Print the NghiTTS comparison results."""
    print("TTS (NghiTTS)")
    print(f"  Remote voices: {len(tts.remote_names)}")
    print(f"  Local voices:  {len(tts.local_names)}")
    if not tts.hashes_checked:
        print("  Artifact hashes: SKIPPED (use the default mode for integrity checks)")
    for name in tts.added_names:
        print(f"  ADD     {name} (suggested id: {_slugify_voice_name(name)})")
    for name in tts.removed_names:
        print(f"  REMOVE  {name}")
    for voice in tts.voices:
        status = voice.status
        if status in {"MATCH", "UNKNOWN"}:
            continue
        if status == "REMOVED" and voice.name in tts.removed_names:
            continue
        print(f"  {status:<7} {voice.name}")
        for artifact in voice.artifacts:
            print(_format_artifact(artifact))


def _print_zerotts_report(zerotts: ZeroTtsComparison) -> None:
    """Print the ZeroTTS comparison results."""
    revision_status = "CHANGED" if zerotts.revision_changed else "MATCH"
    print("ZeroTTS")
    print(f"  Repository:    {zerotts.repo}")
    print(
        f"  {revision_status:<7} revision local={ZEROTTS_MODEL.revision} "
        f"remote={zerotts.remote_revision}"
    )
    print(f"  Remote voices: {len(zerotts.remote_voice_ids)}")
    print(f"  Local voices:  {len(zerotts.local_voice_ids)}")
    if not zerotts.hashes_checked:
        print("  Artifact hashes: SKIPPED (use the default mode for integrity checks)")
    for voice_id in zerotts.added_voice_ids:
        print(f"  ADD     {voice_id}")
    for voice_id in zerotts.removed_voice_ids:
        print(f"  REMOVE  {voice_id}")
    for artifact in zerotts.artifacts:
        if artifact.status in {"MATCH", "UNKNOWN"}:
            continue
        print(_format_artifact(artifact))
    for voice in zerotts.voices:
        if voice.status in {"MATCH", "UNKNOWN"}:
            continue
        print(f"  {voice.status:<7} {voice.name}")
        for artifact in voice.artifacts:
            print(_format_artifact(artifact))
    for encoder in zerotts.encoders:
        _print_hf_model(encoder)


def _print_hf_model(model: HfModelComparison) -> None:
    """Show the repository revision separately from each file's actual digest."""
    revision_status = "CHANGED" if model.revision_changed else "MATCH"
    print(f"  [{model.engine}] Repository: {model.repo}")
    print(
        f"  {revision_status:<7} revision local={model.local_revision} "
        f"remote={model.remote_revision}"
    )
    for artifact in model.artifacts:
        print(_format_artifact(artifact))


def _print_stt_report(stt: SttComparison) -> None:
    """Print the STT comparison results."""
    print("STT")
    for model in stt.models:
        _print_hf_model(model)


def _print_runtime(runtime: RuntimeComparison) -> None:
    """Show the native runtime pin and how to review a pending change."""
    status = "CHANGED" if runtime.needs_update else "MATCH"
    print(
        f"TinyASR runtime {status}: local={runtime.local_revision} remote={runtime.remote_revision}"
    )
    if runtime.needs_update:
        print("Review the C API and update tools/src/TINYASR_COMMIT manually.")


def _print_report(report: ComparisonReport) -> None:
    """Print a concise human-readable model comparison."""
    _print_tts_report(report.tts)
    _print_zerotts_report(report.zerotts)
    _print_stt_report(report.stt)
    if report.tinyasr_runtime is not None:
        _print_runtime(report.tinyasr_runtime)
    print("RESULT: UPDATE_REQUIRED" if report.needs_update else "RESULT: UP_TO_DATE")


def _artifact_to_dict(artifact: ArtifactComparison) -> dict[str, object]:
    """Serialize one artifact comparison for JSON output."""
    return {
        "remote_name": artifact.remote_name,
        "local_sha256": artifact.local_sha256,
        "remote_sha256": artifact.remote_sha256,
        "remote_present": artifact.remote_present,
        "status": artifact.status,
    }


def _hf_model_to_dict(model: HfModelComparison) -> dict[str, object]:
    """Serialize a Hugging Face model and its pinned artifacts."""
    return {
        "engine": model.engine,
        "repo": model.repo,
        "local_revision": model.local_revision,
        "remote_revision": model.remote_revision,
        "revision_changed": model.revision_changed,
        "needs_update": model.needs_update,
        "artifacts": [_artifact_to_dict(artifact) for artifact in model.artifacts],
    }


def _report_to_dict(report: ComparisonReport) -> dict[str, object]:
    """Serialize a comparison report for machine-readable output."""
    runtime = report.tinyasr_runtime
    return {
        "needs_update": report.needs_update,
        "tinyasr_runtime": {
            "local_revision": runtime.local_revision,
            "remote_revision": runtime.remote_revision,
            "needs_update": runtime.needs_update,
        }
        if runtime is not None
        else None,
        "tts": {
            "remote_names": report.tts.remote_names,
            "local_names": report.tts.local_names,
            "added_names": report.tts.added_names,
            "removed_names": report.tts.removed_names,
            "needs_update": report.tts.needs_update,
            "hashes_checked": report.tts.hashes_checked,
            "voices": [
                {
                    "name": voice.name,
                    "id": voice.voice_id,
                    "status": voice.status,
                    "artifacts": [_artifact_to_dict(artifact) for artifact in voice.artifacts],
                }
                for voice in report.tts.voices
            ],
        },
        "zerotts": {
            "repo": report.zerotts.repo,
            "local_revision": ZEROTTS_MODEL.revision,
            "remote_revision": report.zerotts.remote_revision,
            "revision_changed": report.zerotts.revision_changed,
            "remote_voice_ids": report.zerotts.remote_voice_ids,
            "local_voice_ids": report.zerotts.local_voice_ids,
            "added_voice_ids": report.zerotts.added_voice_ids,
            "removed_voice_ids": report.zerotts.removed_voice_ids,
            "needs_update": report.zerotts.needs_update,
            "hashes_checked": report.zerotts.hashes_checked,
            "encoders": [_hf_model_to_dict(model) for model in report.zerotts.encoders],
            "artifacts": [_artifact_to_dict(artifact) for artifact in report.zerotts.artifacts],
            "voices": [
                {
                    "name": voice.name,
                    "id": voice.voice_id,
                    "status": voice.status,
                    "artifacts": [_artifact_to_dict(artifact) for artifact in voice.artifacts],
                }
                for voice in report.zerotts.voices
            ],
        },
        "stt": {
            "repo": report.stt.repo,
            "local_revision": report.stt.local_revision,
            "remote_revision": report.stt.remote_revision,
            "revision_changed": report.stt.revision_changed,
            "needs_update": report.stt.needs_update,
            "models": [_hf_model_to_dict(model) for model in report.stt.models],
            "artifacts": [_artifact_to_dict(artifact) for artifact in report.stt.artifacts],
        },
    }


def _find_exact_match(
    candidates: Iterable[re.Match[str]],
    error_desc: str,
) -> re.Match[str] | None:
    """Reject ambiguous declarations before changing any source text."""
    matches = list(candidates)
    if len(matches) > 1:
        raise ModelCheckError(f"Ambiguous matches found while updating {error_desc}")
    return matches[0] if matches else None


def _replace_exact_match(
    candidates: Iterable[re.Match[str]],
    replacement: str,
    content: str,
    error_desc: str,
) -> tuple[str, int]:
    """Replace only the captured pin, preserving quotes and formatting."""
    match = _find_exact_match(candidates, error_desc)
    if match is None:
        return content, 0
    start, end = match.span("value")
    return content[:start] + replacement + content[end:], 1


def _update_hf_revisions_in_content(
    content: str,
    models: tuple[HfModelComparison, ...],
    changes: list[str],
    label: str,
) -> str:
    """Update repository revisions only when all required artifacts are resolved."""
    for model in models:
        if not (model.revision_changed and model.remote_revision):
            continue
        if unresolved := [
            art.remote_name for art in model.artifacts if art.status in {"UNKNOWN", "REMOVED"}
        ]:
            names = ", ".join(dict.fromkeys(unresolved))
            raise ModelCheckError(
                f"Cannot update revision for {label} model '{model.engine}' ({model.repo}): "
                f"unresolved artifacts: {names}"
            )
        new_content, count = _replace_exact_match(
            (m for m in _HF_REVISION_PIN.finditer(content) if m["repo"] == model.repo),
            model.remote_revision,
            content,
            f"revision pin for {label} model '{model.engine}' ({model.repo})",
        )
        if count == 0:
            raise ModelCheckError(
                f"Failed to find revision pin for {label} model '{model.engine}' ({model.repo})"
            )
        if new_content != content:
            content = new_content
            changes.append(
                f"{label} [{model.engine}] revision: "
                f"{model.local_revision} -> {model.remote_revision}"
            )
    return content


def _update_one_stt_artifact(
    content: str,
    model: SttModelComparison,
    art: ArtifactComparison,
    changes: list[str],
) -> str:
    """Update one STT artifact digest targeted by model repo and artifact name."""
    if model.engine == "tinyasr" and art.status == "CHANGED":
        raise ModelCheckError("Update TinyASR gzip and unpacked SHA-256 pins together manually")
    if not (
        art.status == "CHANGED"
        and art.local_sha256
        and art.remote_sha256
        and _SHA256_PATTERN.match(art.remote_sha256)
    ):
        return content

    repos = list(_REPO_PATTERN.finditer(content))
    pins = [
        pin
        for i, repo in enumerate(repos)
        if repo["repo"] == model.repo
        for pin in _STT_PIN.finditer(
            content, repo.end(), repos[i + 1].start() if i + 1 < len(repos) else len(content)
        )
        if pin["file"] == art.remote_name and pin["value"] == art.local_sha256
    ]
    new_content, count = _replace_exact_match(
        pins,
        art.remote_sha256,
        content,
        f"STT artifact '{art.remote_name}' in model '{model.engine}'",
    )
    if count == 0:
        raise ModelCheckError(
            f"Failed to update pin for STT artifact '{art.remote_name}' in model "
            f"'{model.engine}' ({model.repo})"
        )
    if new_content != content:
        changes.append(
            f"STT [{model.engine}] {art.remote_name}: {art.local_sha256} -> {art.remote_sha256}"
        )
        return new_content
    return content


def _update_stt_artifacts_in_content(
    content: str,
    models: tuple[SttModelComparison, ...],
    changes: list[str],
) -> str:
    """Update STT artifact digests in stt_model.py content."""
    for model in models:
        for art in model.artifacts:
            content = _update_one_stt_artifact(content, model, art, changes)
    return content


def _sync_dir(path: Path) -> None:
    """Flush directory changes to durable storage when supported."""
    try:
        dir_fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to target_path via a temporary file."""
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=target_path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        if target_path.is_file():
            shutil.copymode(target_path, temp_path)
        os.replace(temp_path, target_path)
        _sync_dir(target_path.parent)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def _has_changed_artifact(artifacts: Iterable[ArtifactComparison]) -> bool:
    """Return whether any artifact in the collection has a valid changed digest."""
    return any(
        art.status == "CHANGED"
        and bool(art.local_sha256)
        and bool(art.remote_sha256)
        and bool(_SHA256_PATTERN.match(art.remote_sha256))
        for art in artifacts
    )


def _stt_has_changes(stt: SttComparison) -> bool:
    """Return whether the STT comparison contains any revision or artifact updates."""
    return any(
        (model.revision_changed and bool(model.remote_revision))
        or _has_changed_artifact(model.artifacts)
        for model in stt.models
    )


def _plan_stt_model_updates(stt_path: Path, stt: SttComparison) -> tuple[str, str, list[str]]:
    """Compute updated content and change summary for stt_model.py.

    Returns:
        A tuple of (original_content, new_content, changes).

    Raises:
        ModelCheckError: If stt_model.py is missing when changes are required, or
            if any changed artifact or revision cannot be matched.
    """
    if not _stt_has_changes(stt):
        return "", "", []
    if not stt_path.is_file():
        raise ModelCheckError(f"Cannot update STT pins: '{stt_path}' does not exist")

    try:
        original = stt_path.read_text(encoding="utf-8")
    except OSError as err:
        raise ModelCheckError(f"Cannot read STT pins from '{stt_path}': {err}") from err
    changes: list[str] = []
    content = _update_hf_revisions_in_content(original, stt.models, changes, "STT")
    content = _update_stt_artifacts_in_content(content, stt.models, changes)
    return (original, content, changes) if changes else (original, original, [])


def _zerotts_artifact_name(expression: str) -> str:
    """Resolve a literal or a ZeroTtsFile reference without evaluating source code."""
    name = expression.removeprefix("f").strip("\"'")
    for member in ZeroTtsFile:
        if expression == f"ZeroTtsFile.{member.name}":
            return member.value
        if name.endswith(f"{{ZeroTtsFile.{member.name}}}"):
            return name.partition("{")[0] + member.value
    return name


def _update_one_zerotts_artifact(
    content: str,
    art: ArtifactComparison,
    changes: list[str],
) -> str:
    """Update one ZeroTTS artifact digest targeted by declaration or constant."""
    if not (
        art.status == "CHANGED"
        and art.local_sha256
        and art.remote_sha256
        and _SHA256_PATTERN.match(art.remote_sha256)
    ):
        return content

    if art.remote_name in _ZEROTTS_LOCAL_ARTIFACT_NAMES:
        new_content, count = _replace_exact_match(
            _CODEC_PIN.finditer(content),
            art.remote_sha256,
            content,
            f"ZeroTTS local codec pin '{art.remote_name}'",
        )
        if count == 0:
            raise ModelCheckError(
                f"Failed to update ZeroTTS local codec pin for '{art.remote_name}'"
            )
        if new_content != content:
            changes.append(
                f"ZeroTTS local codec {art.remote_name}: {art.local_sha256} -> {art.remote_sha256}"
            )
            return new_content
        return content

    new_content, count = _replace_exact_match(
        (
            pin
            for pin in _ZEROTTS_PIN.finditer(content)
            if pin["value"] == art.local_sha256
            and _zerotts_artifact_name(pin["file"]) == art.remote_name
        ),
        art.remote_sha256,
        content,
        f"ZeroTTS core artifact pin '{art.remote_name}'",
    )
    if count == 0:
        raise ModelCheckError(f"Failed to update ZeroTTS core artifact pin for '{art.remote_name}'")
    if new_content != content:
        changes.append(f"ZeroTTS core {art.remote_name}: {art.local_sha256} -> {art.remote_sha256}")
        return new_content
    return content


def _update_zerotts_artifacts_in_content(
    content: str,
    zerotts: ZeroTtsComparison,
    changes: list[str],
) -> str:
    """Update ZeroTTS core and local codec hashes in tts_model.py content."""
    for art in zerotts.artifacts:
        content = _update_one_zerotts_artifact(content, art, changes)
    return content


def _voice_pins(
    pattern: re.Pattern[str], content: str, voice: VoiceComparison, digest: str | None = None
) -> list[re.Match[str]]:
    """Prefer the voice identifier, falling back to the display name."""
    pins = [m for m in pattern.finditer(content) if digest is None or m["value"] == digest]
    keyed = [m for m in pins if m["key"] == (voice.voice_id or voice.name)]
    if keyed or not voice.name or (digest is not None and not voice.voice_id):
        return keyed
    return [m for m in pins if m["name"] == voice.name]


def _update_one_zerotts_voice(
    content: str,
    voice: VoiceComparison,
    changes: list[str],
) -> str:
    """Update artifact digests for one ZeroTTS voice targeted by voice declaration."""
    voice_key = voice.voice_id or voice.name
    for art in voice.artifacts:
        if not (
            art.status == "CHANGED"
            and art.local_sha256
            and art.remote_sha256
            and _SHA256_PATTERN.match(art.remote_sha256)
        ):
            continue
        new_content, count = _replace_exact_match(
            _voice_pins(_ZEROTTS_VOICE_PIN, content, voice, art.local_sha256),
            art.remote_sha256,
            content,
            f"ZeroTTS voice pin for '{voice.name}' ({voice_key})",
        )
        if count == 0:
            raise ModelCheckError(
                f"Failed to update ZeroTTS voice pin for '{voice.name}' ({voice_key})"
            )
        if new_content != content:
            content = new_content
            changes.append(
                f"ZeroTTS voice [{voice.name}] {art.remote_name}: "
                f"{art.local_sha256} -> {art.remote_sha256}"
            )
    return content


def _update_zerotts_voices_in_content(
    content: str,
    voices: Iterable[VoiceComparison],
    changes: list[str],
) -> str:
    """Update ZeroTTS voice artifact hashes in tts_model.py content."""
    for voice in voices:
        content = _update_one_zerotts_voice(content, voice, changes)
    return content


def _nghitts_voice_config_constant(
    content: str, voice: VoiceComparison, voice_key: str
) -> str | None:
    """Return the shared config constant referenced by one voice declaration."""
    matches = _voice_pins(_NGHITTS_VOICE_PIN, content, voice)
    if len(matches) > 1:
        raise ModelCheckError(
            f"Ambiguous matches found while resolving NghiTTS config constant for "
            f"'{voice.name}' ({voice_key})"
        )
    return _NGHITTS_CONFIG_CONSTANT_BY_DECLARATION[matches[0]["func"]] if matches else None


def _update_nghitts_config_pin(
    content: str,
    voice: VoiceComparison,
    voice_key: str,
    local_sha256: str,
    remote_sha256: str,
    changes: list[str],
    planned_config_digests: dict[str, str],
) -> tuple[str, bool]:
    """Update the shared NghiTTS config constant belonging to one voice."""
    const_name = _nghitts_voice_config_constant(content, voice, voice_key)
    if const_name is None:
        return content, False
    planned_remote = planned_config_digests.get(const_name)
    if planned_remote is not None and planned_remote != remote_sha256:
        raise ModelCheckError(
            f"Conflicting NghiTTS config updates for {const_name}: "
            f"'{voice.name}' ({voice_key}) requires {remote_sha256}, "
            f"already planned {planned_remote}"
        )
    pins = [
        pin
        for pin in _NGHITTS_CONFIG_PIN_PATTERN.finditer(content)
        if pin["const_name"] == const_name
    ]
    if len(pins) > 1:
        raise ModelCheckError(
            f"Ambiguous matches found while updating NghiTTS config pin for "
            f"'{voice.name}' ({voice_key})"
        )
    if not pins:
        return content, False
    pin = pins[0]
    current = pin["digest"]
    if current == remote_sha256:
        planned_config_digests[const_name] = remote_sha256
        return content, True
    if current != local_sha256:
        return content, False
    start, end = pin.span("digest")
    planned_config_digests[const_name] = remote_sha256
    changes.append(f"NghiTTS config [{const_name}]: {local_sha256} -> {remote_sha256}")
    return content[:start] + remote_sha256 + content[end:], True


def _update_one_nghitts_voice(
    content: str,
    voice: VoiceComparison,
    changes: list[str],
    planned_config_digests: dict[str, str],
) -> str:
    """Update artifact digests for one NghiTTS voice targeted by voice declaration."""
    voice_key = voice.voice_id or voice.name
    for art in voice.artifacts:
        if not (
            art.status == "CHANGED"
            and art.local_sha256
            and art.remote_sha256
            and _SHA256_PATTERN.match(art.remote_sha256)
        ):
            continue

        local_sha = art.local_sha256
        remote_sha = art.remote_sha256

        new_content, count = _replace_exact_match(
            _voice_pins(_NGHITTS_VOICE_PIN, content, voice, local_sha),
            remote_sha,
            content,
            f"NghiTTS voice pin for '{voice.name}' ({voice_key})",
        )
        if count == 0:
            content, success = _update_nghitts_config_pin(
                content,
                voice,
                voice_key,
                local_sha,
                remote_sha,
                changes,
                planned_config_digests,
            )
            if success:
                continue
            raise ModelCheckError(
                f"Failed to update NghiTTS voice pin for '{voice.name}' ({voice_key})"
            )
        if new_content != content:
            content = new_content
            changes.append(
                f"NghiTTS voice [{voice.name}] {art.remote_name}: {local_sha} -> {remote_sha}"
            )
    return content


def _update_nghitts_voices_in_content(
    content: str,
    voices: Iterable[VoiceComparison],
    changes: list[str],
) -> str:
    """Update NghiTTS voice artifact hashes in tts_model.py content."""
    planned_config_digests: dict[str, str] = {}
    for voice in voices:
        content = _update_one_nghitts_voice(content, voice, changes, planned_config_digests)
    return content


def _tts_has_changes(tts: TtsComparison, zerotts: ZeroTtsComparison) -> bool:
    """Return whether the TTS comparison contains any revision, artifact, or voice updates."""
    if any(model.needs_update for model in zerotts.encoders):
        return True
    if zerotts.revision_changed and bool(zerotts.remote_revision):
        return True
    if _has_changed_artifact(zerotts.artifacts):
        return True
    if any(_has_changed_artifact(voice.artifacts) for voice in zerotts.voices):
        return True
    return any(_has_changed_artifact(voice.artifacts) for voice in tts.voices)


def _update_encoder_pins(
    content: str, encoders: tuple[HfModelComparison, ...], changes: list[str]
) -> str:
    """Update ZeroTTS encoder revisions and require every pinned encoder file."""
    content = _update_hf_revisions_in_content(content, encoders, changes, "ZeroTTS")
    for encoder in encoders:
        for artifact in encoder.artifacts:
            if not artifact.remote_present:
                raise ModelCheckError(
                    f"Missing encoder file: {encoder.repo}/{artifact.remote_name}"
                )
            content = _update_one_zerotts_artifact(content, artifact, changes)
    return content


def _plan_tts_model_updates(
    tts_path: Path,
    tts: TtsComparison,
    zerotts: ZeroTtsComparison,
) -> tuple[str, str, list[str]]:
    """Compute updated content and change summary for tts_model.py.

    Returns:
        A tuple of (original_content, new_content, changes).

    Raises:
        ModelCheckError: If tts_model.py is missing when changes are required, or
            if any changed artifact, revision, or voice cannot be matched.
    """
    if not _tts_has_changes(tts, zerotts):
        return "", "", []
    if not tts_path.is_file():
        raise ModelCheckError(f"Cannot update TTS pins: '{tts_path}' does not exist")

    try:
        original = tts_path.read_text(encoding="utf-8")
    except OSError as err:
        raise ModelCheckError(f"Cannot read TTS pins from '{tts_path}': {err}") from err
    changes: list[str] = []
    content = original

    if zerotts.revision_changed and zerotts.remote_revision:
        unresolved = [
            art.remote_name
            for art in zerotts.artifacts
            if art.remote_name not in _ZEROTTS_LOCAL_ARTIFACT_NAMES
            and art.status in {"UNKNOWN", "REMOVED"}
        ]
        for voice in zerotts.voices:
            unresolved.extend(
                art.remote_name for art in voice.artifacts if art.status in {"UNKNOWN", "REMOVED"}
            )
        if unresolved:
            names = ", ".join(dict.fromkeys(unresolved))
            raise ModelCheckError(f"Cannot update ZeroTTS revision: unresolved artifacts: {names}")
        match = _find_exact_match(
            _ZEROTTS_REVISION_PIN.finditer(content), f"ZeroTTS revision pin in {tts_path.name}"
        )
        if match is None:
            raise ModelCheckError(
                f"Failed to update ZeroTTS revision pin to '{zerotts.remote_revision}' "
                f"in {tts_path.name}"
            )
        old_revision = match["value"]
        if old_revision != zerotts.remote_revision:
            start, end = match.span("value")
            content = content[:start] + zerotts.remote_revision + content[end:]
            changes.append(f"ZeroTTS revision: {old_revision} -> {zerotts.remote_revision}")

    content = _update_encoder_pins(content, zerotts.encoders, changes)
    content = _update_zerotts_artifacts_in_content(content, zerotts, changes)
    content = _update_zerotts_voices_in_content(content, zerotts.voices, changes)
    content = _update_nghitts_voices_in_content(content, tts.voices, changes)

    return (original, content, changes) if changes else (original, original, [])


@dataclass(frozen=True, slots=True)
class _FileBackup:
    """Snapshot of file existence, content, and metadata prior to writing."""

    path: Path
    existed: bool
    content: str
    stat_result: os.stat_result | None = None


def _snapshot_file(path: Path, original_content: str) -> _FileBackup:
    """Capture whether path exists, its content, and its metadata."""
    if not path.is_file():
        return _FileBackup(path=path, existed=False, content=original_content, stat_result=None)
    try:
        stat_result = path.stat()
    except OSError:
        stat_result = None
    return _FileBackup(path=path, existed=True, content=original_content, stat_result=stat_result)


def _restore_file_metadata(backup: _FileBackup) -> None:
    """Restore file permissions, timestamps, and flags from snapshot."""
    if backup.stat_result is None or not backup.path.is_file():
        return
    stat_res = backup.stat_result
    mode = stat.S_IMODE(stat_res.st_mode)
    os.chmod(backup.path, mode)
    os.utime(backup.path, ns=(stat_res.st_atime_ns, stat_res.st_mtime_ns))
    flags = getattr(stat_res, "st_flags", None)
    chflags_fn = getattr(os, "chflags", None)
    if flags is not None and callable(chflags_fn):
        with suppress(OSError):
            chflags_fn(backup.path, flags)


def _rollback_single_file(backup: _FileBackup) -> None:
    """Restore path to its pre-transaction state and metadata."""
    if not backup.existed:
        backup.path.unlink(missing_ok=True)
        return

    needs_content_write = True
    with suppress(Exception):
        if backup.path.is_file() and backup.path.read_text(encoding="utf-8") == backup.content:
            needs_content_write = False

    if needs_content_write:
        _atomic_write_text(backup.path, backup.content)

    _restore_file_metadata(backup)


def _apply_transactional_writes(updates: list[tuple[Path, str, str]]) -> None:
    """Apply planned file updates atomically with automatic rollback on error.

    Args:
        updates: List of (target_path, new_content, original_content) tuples.

    Raises:
        ModelCheckError: If applying updates fails, preserving the original cause
            and reporting any rollback failures.
    """
    attempted_writes: list[_FileBackup] = []
    try:
        for path, new_content, original_content in updates:
            backup = _snapshot_file(path, original_content)
            attempted_writes.append(backup)
            _atomic_write_text(path, new_content)
    except Exception as write_err:
        rollback_failures: list[str] = []
        for backup in reversed(attempted_writes):
            try:
                _rollback_single_file(backup)
            except Exception as rb_err:
                rollback_failures.append(f"{backup.path.name} ({rb_err})")
        if rollback_failures:
            error_details = ", ".join(rollback_failures)
            msg = (
                f"Failed to write model pin updates: {write_err}. "
                f"Additionally, rollback failed for: {error_details}"
            )
        else:
            msg = f"Failed to write model pin updates: {write_err}"
        raise ModelCheckError(msg) from write_err


def update_model_pins(
    report: ComparisonReport,
    models_dir: Path | None = None,
) -> list[str]:
    """Update pinned SHA-256 digests and revisions in local model definition files.

    Args:
        report: Model comparison report containing remote and local digest differences.
        models_dir: Directory containing tts_model.py and stt_model.py (defaults to
            package root).

    Returns:
        List of human-readable messages describing the applied changes.

    Raises:
        ModelCheckError: If a required model definition file is missing or if
            any pin update cannot be matched in the source files.
    """
    target_dir = models_dir or (Path(__file__).resolve().parent.parent / "wyoming_vietnamese")
    stt_path = target_dir / "stt_model.py"
    tts_path = target_dir / "tts_model.py"

    orig_stt, new_stt, stt_changes = _plan_stt_model_updates(stt_path, report.stt)
    orig_tts, new_tts, tts_changes = _plan_tts_model_updates(tts_path, report.tts, report.zerotts)

    updates_to_write: list[tuple[Path, str, str]] = []
    if stt_changes:
        updates_to_write.append((stt_path, new_stt, orig_stt))
    if tts_changes:
        updates_to_write.append((tts_path, new_tts, orig_tts))

    _apply_transactional_writes(updates_to_write)
    return [*stt_changes, *tts_changes]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-tts-hashes",
        action="store_true",
        help="do not stream remote TTS voice files; still check the STT metadata",
    )
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument(
        "--update",
        action="store_true",
        help="update pinned SHA-256 hashes and revisions in tts_model.py and stt_model.py",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=_DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP timeout in seconds (default: {_DEFAULT_TIMEOUT_SECONDS})",
    )
    return parser.parse_args(argv)


def _handle_update_result(report: ComparisonReport, json_output: bool) -> None:
    """Apply updates to model definition files and output summary."""
    changes = update_model_pins(report)
    has_voice_review = bool(
        report.tts.added_names
        or report.tts.removed_names
        or report.zerotts.added_voice_ids
        or report.zerotts.removed_voice_ids
    )
    if json_output:
        payload: dict[str, object] = {
            "updated": changes,
            "report": _report_to_dict(report),
        }
        if has_voice_review:
            payload["note"] = "Voice additions or removals require manual review."
        print(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if changes:
        print("UPDATED MODEL PINS:")
        for change in changes:
            print(f"  {change}")
    else:
        print("All model pins are already up to date.")
    if report.tinyasr_runtime is not None and report.tinyasr_runtime.needs_update:
        _print_runtime(report.tinyasr_runtime)
    if has_voice_review:
        print("NOTE: Voice additions or removals require manual review.")


def main(argv: list[str] | None = None) -> int:
    """Run the remote model comparison tool."""
    args = _parse_args(argv)
    if args.timeout <= 0:
        print("ERROR: --timeout must be greater than zero", file=sys.stderr)
        return 2
    try:
        report = compare_models(args.timeout, hash_tts=not args.skip_tts_hashes)
        if args.update:
            _handle_update_result(report, args.json)
            return 0
    except (ModelCheckError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2))
    else:
        _print_report(report)
    return 1 if report.needs_update else 0


if __name__ == "__main__":
    raise SystemExit(main())
