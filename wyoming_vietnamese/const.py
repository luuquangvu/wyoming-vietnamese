"""Constants shared by the Wyoming Vietnamese services."""

from enum import Enum, IntEnum, StrEnum
from pathlib import Path

DEFAULT_PORT = 10300
PROGRAM_NAME = "wyoming_vietnamese"
NGHITTS_MODEL_BASE_URL = "https://nghitts.app/api/model"
HUGGINGFACE_BASE_URL = "https://huggingface.co"
HUGGINGFACE_API_MODELS_URL = f"{HUGGINGFACE_BASE_URL}/api/models"

SHERPA_ONNX_REPO_URL = "https://github.com/k2-fsa/sherpa-onnx"
TINYASR_REPO_URL = "https://github.com/dkaraush/tinyasr"
SHERPA_CPU_CONFIG = Path(__file__).resolve().parent / "assets" / "sherpa-cpu.conf"
NGHITTS_REPO_URL = "https://github.com/nghimestudio/nghitts"
ZEROTTS_REPO_URL = "https://github.com/zeroweight-ai/ZeroTTS"
ZEROTTS_SOURCE_COMMIT = "319c3e07c8575c1e38617f07c773ec76a780a1f1"

DEFAULT_CACHE_DIR = "/app/.cache"
DEFAULT_DOWNLOAD_DIR = "/app/models"
VIETNAMESE_LANGUAGE = "vi"

STT_DIR = "stt"
TTS_DIR = "tts"
TTS_CACHE_DIR = "tts-audio"


class TtsCacheFile(StrEnum):
    """File naming conventions for persistent TTS audio cache entries."""

    PCM_SUFFIX = ".pcm"
    PCM_GLOB = "*.pcm"
    TEMP_PREFIX = ".tts-"


class SttEngine(StrEnum):
    """Supported speech-to-text recognition engines."""

    ZIPFORMER = "zipformer"
    GIPFORMER = "gipformer"
    TINYASR = "tinyasr"


DEFAULT_STT_ENGINE = SttEngine.ZIPFORMER


class SttProvider(StrEnum):
    """Provider attribution labels for speech-to-text engines."""

    ZIPFORMER = "Zipformer"
    GIPFORMER = "Gipformer"
    TINYASR = "TinyASR"


class TtsEngine(StrEnum):
    """Supported text-to-speech synthesis engines."""

    NGHITTS = "nghitts"
    ZEROTTS = "zerotts"


DEFAULT_TTS_ENGINE = TtsEngine.NGHITTS


class TtsProvider(StrEnum):
    """Provider attribution labels for text-to-speech engines."""

    NGHITTS = "NghiTTS"
    ZEROTTS = "ZeroTTS"


class NghiTtsFile(StrEnum):
    """File names for NghiTTS ONNX model assets."""

    MODEL = "model.onnx"
    CONFIG = "model.onnx.json"
    TOKENS = "tokens.txt"


class ZeroTtsFile(StrEnum):
    """File names for ZeroTTS runtime and model assets."""

    CONFIG = "config.json"
    TOKENIZER = "tokenizer.json"
    NULL_VOICE_EMB = "null_voice_emb.npy"
    DEFAULT_GGUF_MODEL = "zerotts-q8_0.gguf"
    Q4_HYBRID_GGUF_MODEL = "zerotts-q4-hybrid.gguf"
    Q8_0_GGUF_MODEL = "zerotts-q8_0.gguf"
    LIBZEROTTS_SO = "libzerotts.so"
    DECODE_STEP_ONNX = "moss_audio_tokenizer_decode_step.onnx"
    DECODE_STEP_INT8_ONNX = "moss_audio_tokenizer_decode_step.int8.onnx"
    DECODE_SHARED_DATA = "moss_audio_tokenizer_decode_shared.data"


DEFAULT_ZEROTTS_AUTO = "auto"


class ZeroTtsEnv(StrEnum):
    """Environment variable names for ZeroTTS runtime and model configuration."""

    MODEL = "ZEROTTS_MODEL"
    MAX_CODEBOOKS = "ZEROTTS_MAX_CODEBOOKS"
    QUALITY = "ZEROTTS_QUALITY"
    ALLOW_UNPINNED_FALLBACK = "ALLOW_UNPINNED_MODEL_FALLBACK"


class ZeroTtsLimit(IntEnum):
    """Native ZeroTTS text and audio generation bounds."""

    MAX_TEXT_IDS = 512
    MAX_TEXT_TOKENS = MAX_TEXT_IDS - 2
    MAX_FRAMES = 1_500


class ZeroTtsQuality(StrEnum):
    """Quality tiers for ZeroTTS speech synthesis."""

    AUTO = "auto"
    ULTRA = "ultra"
    HIGH = "high"
    BALANCED = "balanced"
    MEDIUM = "medium"
    LOW = "low"


class ZeroTtsCodebook(IntEnum):
    """Codebook bounds and defaults for ZeroTTS speech synthesis."""

    DEFAULT = 16
    HIGH = 16
    BALANCED = 14
    MEDIUM = 12
    LOW = 10
    MIN = 4
    MAX = 16


class ZeroTtsDirectory(StrEnum):
    """Directory names for ZeroTTS runtime and model assets."""

    GGUF = "gguf"


class ZeroTtsVariant(StrEnum):
    """Supported CPU architecture optimization variants for ZeroTTS GGML runtime."""

    COMPAT = "compat"
    SSE4 = "sse4"
    AVX = "avx"
    AVX2 = "avx2"
    AVX512 = "avx512"
    ARM_DOTPROD = "arm_dotprod"
    NATIVE = "native"


ZEROTTS_EDGE_VARIANTS: frozenset[str] = frozenset(
    {
        ZeroTtsVariant.AVX,
        ZeroTtsVariant.SSE4,
        ZeroTtsVariant.COMPAT,
    }
)
ZEROTTS_REPO_ID = "zeroweight-ai/ZeroTTS-GGUF"


class EventLimit(IntEnum):
    """Byte bounds for Wyoming protocol frames."""

    MAX_DATA_BYTES = 64 * 1024
    MAX_HEADER_BYTES = 64 * 1024
    MAX_PAYLOAD_BYTES = 4 * 1024 * 1024


class Timeout(float, Enum):
    """Default operational timeouts in seconds."""

    INFERENCE_QUEUE = 30.0
    EVENT = 60.0
    WRITE = 5.0
    SHUTDOWN_DRAIN = 10.0
    ABORT = 6.0


class ConnectionLimit(IntEnum):
    """Connection limits and reserve bounds."""

    MAX_ACTIVE = 64
    LOCAL_RESERVE = 2


class RequestLimit(IntEnum):
    """Per-request event bounds that prevent zero-progress abuse."""

    MAX_EMPTY_EVENTS = 256


DEFAULT_MAX_STT_BUFFER_MB = 256
DEFAULT_MAX_STT_AUDIO_SECONDS = 120.0
DEFAULT_MAX_TTS_TEXT_CHARS = 2_000
DEFAULT_MAX_TTS_STREAM_SECONDS = 300.0


class TtsSilenceMs(IntEnum):
    """Synthesized speech boundary silence durations in milliseconds."""

    PARAGRAPH = 600
    SENTENCE = 400
    CLAUSE = 200
    MAX = 3_000


# Inference is serialized by the STT and TTS locks, so a small pool is enough: one STT
# recognition, one TTS chunk, and their iterator cleanup never exceed it.
INFERENCE_EXECUTOR_WORKERS = 4


class SttAudio(IntEnum):
    """Audio stream specifications for speech-to-text."""

    TARGET_SAMPLE_RATE = 16000
    SAMPLE_WIDTH = 2
    SAMPLE_CHANNELS = 1


class InputSampleRate(IntEnum):
    """Supported input audio sample rate bounds in Hz."""

    MIN = 8_000
    MAX = 192_000


SUPPORTED_INPUT_WIDTHS = frozenset({1, 2, 3, 4})
SUPPORTED_INPUT_CHANNELS = frozenset({1, 2})


class SttConversion(float, Enum):
    """Audio conversion timing thresholds in seconds."""

    INLINE_SECONDS = 0.1
    SLICE_SECONDS = 0.25


class TtsAudio(IntEnum):
    """Audio stream specifications for text-to-speech."""

    SAMPLE_WIDTH = 2
    SAMPLE_CHANNELS = 1
    CHUNK_SIZE = 4096
    # Bounds the audio a producer may run ahead of a draining client. Inference releases the
    # shared TTS lock only once the engine iterator is exhausted, so a capacity below one
    # utterance couples the lock to client read speed. 128 chunks is 512 KiB, about 11.9
    # seconds at 22.05 kHz, and the TTS lock keeps at most one producer filling a queue.
    OUTPUT_QUEUE_CHUNKS = 128


class NghiTtsAudio(IntEnum):
    """Audio stream specifications for NghiTTS."""

    SAMPLE_RATE = 22050


class ZeroTtsAudio(IntEnum):
    """Audio stream specifications for ZeroTTS."""

    SAMPLE_RATE = 48000
