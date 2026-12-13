"""Exact pinned specifications for the four mandatory Tamil Voice AI models.

No substitute or fallback models are permitted.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class ModelStatus(str, Enum):
    NOT_DOWNLOADED = "not_downloaded"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class ModelFileSpec:
    filename: str
    expected_size_bytes: int
    required: bool = True


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    role: str
    repo_id: str
    revision: str
    license: str
    runtime: str
    local_subdir: str
    files: List[ModelFileSpec]
    notes: str = ""

    @property
    def total_required_size_bytes(self) -> int:
        return sum(f.expected_size_bytes for f in self.files if f.required)

    @property
    def total_required_size_mb(self) -> float:
        return round(self.total_required_size_bytes / (1024 * 1024), 2)


MODEL_SPECS: Dict[str, ModelSpec] = {
    "silero_vad": ModelSpec(
        id="silero_vad",
        display_name="Silero VAD (v5 ONNX)",
        role="vad",
        repo_id="onnx-community/silero-vad",
        revision="e71cae966052b992a7eca6b17738916ce0eca4ec",
        license="MIT",
        runtime="ONNX Runtime Web (WASM / optional WebGPU)",
        local_subdir="silero-vad",
        files=[
            ModelFileSpec("onnx/model.onnx", 2_243_022, required=True),
            ModelFileSpec("LICENSE", 1_075, required=False),
        ],
        notes="Voice activity detection only (not noise cancellation). 16kHz 512-sample frames with persistent LSTM state.",
    ),
    "parakeet_tamil_stt": ModelSpec(
        id="parakeet_tamil_stt",
        display_name="Parakeet Tamil Kili (INT8 FastConformer-TDT ONNX)",
        role="stt",
        repo_id="shrirajh/parakeet-tamil-kili",
        revision="9601f5f6d330745ba308f77eb7021d65ae4a9ca9",
        license="CC-BY-SA-4.0",
        runtime="ONNX Runtime CPU (INT8 FastConformer Encoder + NumPy TDT Decoder)",
        local_subdir="parakeet-tamil-kili",
        files=[
            ModelFileSpec("onnx/encoder_int8.onnx", 3_495_327, required=True),
            ModelFileSpec("onnx/encoder_int8.onnx.data", 879_004_160, required=True),
            ModelFileSpec("onnx/dec.npz", 80_345_974, required=True),
            ModelFileSpec("onnx/frontend.npz", 133_686, required=True),
            ModelFileSpec("onnx/meta.json", 117_776, required=True),
            ModelFileSpec("README.md", 25_463, required=False),
        ],
        notes="0.6B FastConformer-TDT fine-tuned for verbatim conversational Tamil & Tamil-English code-switching (Tanglish) with word timestamps. Expects 16 kHz mono PCM audio.",
    ),
    "gemma_llm": ModelSpec(
        id="gemma_llm",
        display_name="Gemma 4 E2B (gemma4:e2b via llama.cpp)",
        role="llm",
        repo_id="ggml-org/gemma-4-E2B-it-GGUF",
        revision="2a8538c2e2d4687953a86c422c7c623cfd022880",
        license="Apache-2.0",
        runtime="llama.cpp local HTTP server (127.0.0.1:8080)",
        local_subdir="gemma-4-E2B-it-GGUF",
        files=[
            ModelFileSpec("gemma-4-E2B-it-Q4_0.gguf", 2_841_481_184, required=True),
        ],
        notes="Runs locally via llama-server. Use Q4_0 for 8GB RAM or Q3_K_S for 4GB RAM systems.",
    ),
    "indic_tiny_tts": ModelSpec(
        id="indic_tiny_tts",
        display_name="Indic Tiny TTS Tamil (24 kHz Matcha-TTS + Vocos ONNX)",
        role="tts",
        repo_id="sulabhkatiyar/indic-tiny-tts-tamil",
        revision="17681b67fe591d4594a9d2da2efe116ce49575fd",
        license="CC-BY-4.0 / MIT",
        runtime="ONNX Runtime CPU (24 kHz Matcha Flow-Matching + Vocos)",
        local_subdir="indic-tiny-tts-tamil",
        files=[
            ModelFileSpec("config.json", 3_087, required=True),
            ModelFileSpec("onnx/onnx_manifest.json", 3_114, required=True),
            ModelFileSpec("onnx/text_encoder.onnx", 17_687_134, required=True),
            ModelFileSpec("onnx/flow_decoder.onnx", 19_169_253, required=True),
            ModelFileSpec("onnx/vocoder.onnx", 54_150_036, required=True),
            ModelFileSpec("indic_tiny_tts/__init__.py", 654, required=True),
            ModelFileSpec("indic_tiny_tts/export/onnx_infer.py", 12_833, required=True),
            ModelFileSpec("indic_tiny_tts/frontend/textproc.py", 15_905, required=True),
            ModelFileSpec("indic_tiny_tts/frontend/tokenizer.py", 5_464, required=True),
            ModelFileSpec("README.md", 23_701, required=False),
        ],
        notes="Indic Tiny TTS Tamil (~22.5M params) 24 kHz Matcha flow-matching + Vocos ONNX TTS with Female (ta_F) and Male (ta_M) voices, built-in Latin/English transliteration, and English number pronunciation.",
    ),
}
