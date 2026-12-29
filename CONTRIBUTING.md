# Contributing to Wyoming Vietnamese

Thanks for contributing to Wyoming Vietnamese, a local Vietnamese speech-to-text (STT) and text-to-speech (TTS) service for the Wyoming protocol. Please search existing [issues](https://github.com/luuquangvu/wyoming-vietnamese/issues) before starting substantial work.

## Development setup

Use a POSIX environment; Linux, WSL, or macOS are recommended. The project requires Python 3.14 or newer, [uv](https://docs.astral.sh/uv/), and Node.js 26 LTS.

```bash
git clone https://github.com/luuquangvu/wyoming-vietnamese.git
cd wyoming-vietnamese
uv sync --locked --all-groups
npm ci
```

Use `uv run --locked` for Python commands. Keep `uv.lock` synchronized with `pyproject.toml`, and keep `package-lock.json` synchronized with `package.json`.

Manage Python dependencies exclusively with uv; do not edit `uv.lock` manually.

## Making changes

- Start from an up-to-date `main` branch and keep each pull request focused.
- Read the affected code and tests before editing.
- Add regression tests for behavior changes.
- Update the Docker Compose files, Dockerfile, README, and other documentation when applicable.
- Keep configuration examples and documented defaults aligned with the code when changing environment variables, engines, or voices.
- Do not change the version in `pyproject.toml` in ordinary pull requests.
- Review the complete diff before requesting review.

## Tests and validation

Run a focused test while developing, for example:

```bash
uv run --locked pytest tests/test_stt.py
```

Run the full local gate before submitting:

```bash
uv run --locked tools/validate.py
```

Validation checks dependency alignment, Ruff, Ty, Pyright, Interrogate, Tally, Prettier, and the full pytest suite. It passes only when the output contains `VALIDATION_SUCCESS`; Ruff, Tally, and Prettier may modify files, so review the diff afterward.

Run `uv run --locked tools/check_models.py --skip-tts-hashes` to check model pins and the TinyASR runtime. If the `TinyASR runtime` line reports different `local` and `remote` commits, compare `include/tinyasr.h`, `src/ffi.rs`, and the model format between those commits in [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr). After reviewing the changes, write the full reviewed commit SHA to `tools/src/TINYASR_COMMIT`. `--update` leaves native code pins for manual review.

Docker builds TinyASR with the Rust toolchain from the rolling `rust:slim-trixie` tag. Run `docker compose build --pull` to refresh base images before building. The TinyASR source commit stays pinned independently in `tools/src/TINYASR_COMMIT`.

To test TinyASR locally on Linux amd64 or arm64, use Git, the latest stable Rust toolchain and a `DOWNLOAD_DIR` prepared by the service with `tinyasr` and the default NghiTTS voice. The test runs offline after the library build:

```bash
sh tools/src/build_tinyasr.sh scratch/lib
LD_LIBRARY_PATH="$PWD/scratch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
DOWNLOAD_DIR="$PWD/scratch/models" WYOMING_VIETNAMESE_RUN_TINYASR_INTEGRATION=1 \
uv run --locked pytest tests/test_tinyasr.py -n0 --no-cov
```

`tools/check_models.py --update` stops before writing any pins if a TinyASR gzip digest changes. For each changed artifact in `wyoming_vietnamese/stt_model.py`, verify the new revision against the pinned runtime and update both digests together (`sha256sum file.gz` and `gzip -dc file.gz | sha256sum`). Run the native test with the refreshed files before merging.

Real ZeroTTS integration tests are opt-in because they load the actual GGUF model, voice pack, ONNX codec, and native library:

```bash
WYOMING_VIETNAMESE_RUN_ZEROTTS_INTEGRATION=1 \
uv run --locked pytest tests/test_zerotts_integration.py -q -n0 --no-cov
```

By default the test looks for `scratch/models` and `scratch/lib/**/libzerotts.so`. The model and library defaults are independent, so set `WYOMING_VIETNAMESE_ZEROTTS_LIB` when the native library is outside `scratch/lib`. Override the assets, library, and GGUF model with `WYOMING_VIETNAMESE_ZEROTTS_ASSETS`, `WYOMING_VIETNAMESE_ZEROTTS_LIB`, and `WYOMING_VIETNAMESE_ZEROTTS_GGUF`.

These tests are opt-in. The base run requires the model, Mai Chi pack, FP32 codec and native library. Without the optional INT8 decoder, only INT8 cases skip. Pipeline comparisons need at least two available CPUs.

The audio tests compare sequential and pipelined output byte for byte with the same seed and codec. To also check speaker identity, set `WYOMING_VIETNAMESE_ZEROTTS_CLONING_MODELS` to the parent of the populated `zerotts-cloning/` directory. Supply all voice packs from `ZEROTTS_VOICES` under `<assets>/voices/<id>/voice.npz`, both decoders (FP32 and INT8) and both cloning encoders offline. The test verifies each pack against the pinned SHA-256 before starting. Run separately with each GGUF of interest.

Speaker checks require both decoders and identify the GGUF by its pinned SHA-256. Run separately with Q4-Hybrid (INT8 at 16/14/12/10 codebooks, plus FP32 at 16) and Q8 (FP32 at 16, plus INT8 at 12/10). Q8 skips the two Q4-only 16/14 INT8 checks. Each voice has five fixed prompt/seed pairs, a measured per-voice miss limit and prompt duration bounds. Use `-s` to see misses (seed, requested voice, closest rival). Ties count as misses. For each of the 28 pairs, the summed cosine similarity for the requested voices must beat swapping them on a majority of prompts. Pronunciation and naturalness require separate assessment.

For example, with the server's model layout under `$DOWNLOAD_DIR` and the native library path in `$ZEROTTS_LIB_PATH`:

```bash
export WYOMING_VIETNAMESE_RUN_ZEROTTS_INTEGRATION=1
export WYOMING_VIETNAMESE_ZEROTTS_ASSETS="$DOWNLOAD_DIR/tts/zerotts"
export WYOMING_VIETNAMESE_ZEROTTS_LIB="$ZEROTTS_LIB_PATH"
export WYOMING_VIETNAMESE_ZEROTTS_CLONING_MODELS="$DOWNLOAD_DIR"
for gguf in zerotts-q4-hybrid.gguf zerotts-q8_0.gguf; do
  WYOMING_VIETNAMESE_ZEROTTS_GGUF="$WYOMING_VIETNAMESE_ZEROTTS_ASSETS/gguf/$gguf" \
    uv run --locked pytest tests/test_zerotts_integration.py -s -n0 --no-cov || exit 1
done
```

When changing the Dockerfile, Compose files, model download logic, or bundled runtime assets, also verify that the image builds and starts locally:

```bash
docker compose up --build -d
```

Changes that affect hardware-specific paths, such as AVX/AVX-512 or ARM DotProd optimizations, should be tested on representative hardware when possible.

## AI-assisted contributions

AI coding agents may be used. The author remains primarily responsible for every submitted change, including code produced with AI assistance. The author must understand the change, verify it against the existing code and tests, review the full diff, check for security and compatibility issues, and run the required validation. Do not submit generated code that has not been reviewed and tested.

## Pull requests

Describe what changed, why it changed, which engines and hardware are affected, and how it was tested. Include relevant security, model download or caching, performance, or compatibility considerations.

CI runs Ruff, Ty, Pyright, Interrogate, Tally, Prettier, and the pytest suite. It also builds the Docker image for `linux/amd64` and `linux/arm64` when Docker-related files change.

## Reporting issues

Use the [bug report](https://github.com/luuquangvu/wyoming-vietnamese/issues/new?template=bug_report.yaml), [feature request](https://github.com/luuquangvu/wyoming-vietnamese/issues/new?template=feature_request.yaml), or [other issue](https://github.com/luuquangvu/wyoming-vietnamese/issues/new?template=other.yaml) template. Include the Wyoming Vietnamese version or image tag, Home Assistant version, installation method, host OS and architecture, configured engines and voices, exact input, expected result, actual result, and relevant logs. Be sure to remove any private recordings, transcripts, or household details before posting.

## License

By contributing, you agree that your contributions are distributed under the project's [MIT License](LICENSE).
