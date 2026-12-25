"""ZeroTTS 0.2 adapter for the two fields consumed by MossStreamingDecoder."""

import json
from pathlib import Path

import onnxruntime as ort
from zerotts.codec import MossCodecDecoder


class StreamingCodec(MossCodecDecoder):
    """Keep only the selected streaming session and upstream's per-stream state handling."""

    def __init__(self, directory: Path, session: ort.InferenceSession) -> None:
        """Skip the parent constructor, which also allocates the unused full decoder."""
        self._meta = json.loads((directory / "codec_browser_onnx_meta.json").read_text("utf-8"))
        self._decode_step_sess = session
