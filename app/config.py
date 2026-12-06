"""
Application configuration using Pydantic Settings.

Loads configuration from config/settings.yaml, environment variables (MNEMOS_ prefix),
and .env files. Designed for RTX 3050 4GB VRAM with sequential model loading.
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Resolve project root and config paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_SETTINGS_PATH = CONFIG_DIR / "settings.yaml"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DeviceType(str, Enum):
    """Compute device selection."""
    AUTO = "auto"
    CUDA = "cuda"
    CPU = "cpu"


class OCREngine(str, Enum):
    """Supported OCR engines."""
    EASYOCR = "easyocr"
    PADDLEOCR = "paddleocr"


class ChunkStrategy(str, Enum):
    """Chunking strategies for event segmentation."""
    TIME = "time"
    SCENE = "scene"
    EVENT = "event"
    HYBRID = "hybrid"


class LogFormat(str, Enum):
    """Log output format."""
    JSON = "json"
    CONSOLE = "console"


# ---------------------------------------------------------------------------
# Sub-configuration models
# ---------------------------------------------------------------------------

class AppConfig(BaseModel):
    """Application server settings."""
    name: str = "MNEMOS - Live Multimodal RAG"
    version: str = "0.1.0"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    workers: int = 1


class DeviceConfig(BaseModel):
    """Hardware / device settings."""
    type: DeviceType = DeviceType.AUTO
    gpu_memory_limit_mb: int = 3500
    model_loading_strategy: str = "sequential"
    cpu_threads: int = 4

    @property
    def resolved_device(self) -> str:
        """Resolve 'auto' to the best available device."""
        if self.type == DeviceType.AUTO:
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.type.value

    @property
    def is_gpu(self) -> bool:
        """Whether the resolved device is a GPU."""
        return self.resolved_device == "cuda"


class VideoConfig(BaseModel):
    """Video ingestion settings."""
    fps_sample_rate: float = 1.0
    max_resolution: list[int] = Field(default_factory=lambda: [1280, 720])
    supported_formats: list[str] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"]
    )
    youtube_format: str = "bestvideo[height<=720]+bestaudio/best[height<=720]"


class AudioConfig(BaseModel):
    """Audio extraction settings."""
    sample_rate: int = 16000
    channels: int = 1
    format: str = "wav"
    chunk_duration_seconds: int = 30


class WhisperConfig(BaseModel):
    """faster-whisper settings."""
    model_size: str = "base.en"
    device: DeviceType = DeviceType.AUTO
    compute_type: str = "float16"
    beam_size: int = 5
    vad_filter: bool = True
    vad_parameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "min_silence_duration_ms": 500,
            "speech_pad_ms": 200,
        }
    )


class YOLOConfig(BaseModel):
    """YOLO object detection settings."""
    model: str = "yolo11n.pt"
    confidence_threshold: float = 0.4
    iou_threshold: float = 0.5
    device: DeviceType = DeviceType.AUTO
    max_detections: int = 50
    classes: list[int] | None = None


class EasyOCRSettings(BaseModel):
    """EasyOCR-specific settings."""
    detail: int = 1
    paragraph: bool = True


class PaddleOCRSettings(BaseModel):
    """PaddleOCR-specific settings."""
    use_angle_cls: bool = True
    lang: str = "en"


class OCRConfig(BaseModel):
    """OCR engine settings."""
    engine: OCREngine = OCREngine.EASYOCR
    languages: list[str] = Field(default_factory=lambda: ["en"])
    confidence_threshold: float = 0.3
    gpu: bool = False
    easyocr: EasyOCRSettings = Field(default_factory=EasyOCRSettings)
    paddleocr: PaddleOCRSettings = Field(default_factory=PaddleOCRSettings)


class CaptioningConfig(BaseModel):
    """Florence-2 captioning settings."""
    model: str = "microsoft/Florence-2-base"
    device: DeviceType = DeviceType.AUTO
    torch_dtype: str = "float16"
    max_new_tokens: int = 256
    task_prompt: str = "<MORE_DETAILED_CAPTION>"
    num_beams: int = 3


class CLIPConfig(BaseModel):
    """CLIP image embedding settings."""
    model: str = "ViT-B-32"
    pretrained: str = "openai"
    device: str = "cpu"
    batch_size: int = 16


class EmbeddingConfig(BaseModel):
    """Text embedding (BGE) settings."""
    model: str = "BAAI/bge-small-en-v1.5"
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True


class FrameConfig(BaseModel):
    """Frame processing settings."""
    dedup_enabled: bool = True
    similarity_threshold: float = 0.95
    scene_change_threshold: float = 0.4
    keyframe_interval: int = 5


class ChunkingConfig(BaseModel):
    """Chunk building settings."""
    strategy: ChunkStrategy = ChunkStrategy.TIME
    time_duration_seconds: int = 30
    min_chunk_duration: int = 5
    max_chunk_duration: int = 120
    overlap_seconds: int = 2


class RAGConfig(BaseModel):
    """Retrieval-Augmented Generation settings."""
    top_k: int = 5
    similarity_threshold: float = 0.3
    use_reranking: bool = False
    hybrid_alpha: float = 0.7


class SummaryInterval(BaseModel):
    """A single memory summary interval."""
    duration_minutes: int
    label: str


class MemoryConfig(BaseModel):
    """Hierarchical memory settings."""
    summary_intervals: list[SummaryInterval] = Field(
        default_factory=lambda: [
            SummaryInterval(duration_minutes=5, label="5min"),
            SummaryInterval(duration_minutes=15, label="15min"),
            SummaryInterval(duration_minutes=60, label="60min"),
        ]
    )
    enabled: bool = True


class LLMConfig(BaseModel):
    """Ollama LLM settings."""
    base_url: str = "http://localhost:11434"
    model: str = "llama3.2:3b"
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout_seconds: int = 300
    fallback_models: list[str] = Field(
        default_factory=lambda: ["qwen2.5:3b", "gemma3:4b"]
    )


class ChromaConfig(BaseModel):
    """ChromaDB settings."""
    persist_directory: str = "./data/chroma"
    collection_prefix: str = "mnemos"
    distance_function: str = "cosine"


class SQLiteConfig(BaseModel):
    """SQLite settings."""
    database_path: str = "./data/sqlite/mnemos.db"
    echo: bool = False


class StorageConfig(BaseModel):
    """File storage settings."""
    upload_dir: str = "./data/uploads"
    models_dir: str = "./data/models"
    max_upload_size_mb: int = 5000


class LoggingConfig(BaseModel):
    """Logging settings."""
    level: str = "INFO"
    format: LogFormat = LogFormat.CONSOLE
    file: str = "./data/logs/mnemos.log"
    rotation: str = "10 MB"
    retention: int = 7


# ---------------------------------------------------------------------------
# Main Settings
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Root application settings.

    Priority (highest to lowest):
      1. Environment variables with MNEMOS_ prefix
      2. .env file
      3. config/settings.yaml
      4. Defaults defined here
    """

    app: AppConfig = Field(default_factory=AppConfig)
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    yolo: YOLOConfig = Field(default_factory=YOLOConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    captioning: CaptioningConfig = Field(default_factory=CaptioningConfig)
    clip: CLIPConfig = Field(default_factory=CLIPConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    frame: FrameConfig = Field(default_factory=FrameConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    chroma: ChromaConfig = Field(default_factory=ChromaConfig)
    sqlite: SQLiteConfig = Field(default_factory=SQLiteConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = {
        "env_prefix": "MNEMOS_",
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "env_nested_delimiter": "__",
        "extra": "ignore",
    }

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> "Settings":
        """Load settings from a YAML file, merging with env vars and defaults."""
        yaml_path = path or DEFAULT_SETTINGS_PATH
        yaml_data: dict[str, Any] = {}

        if yaml_path.exists():
            with open(yaml_path, "r", encoding="utf-8") as f:
                yaml_data = yaml.safe_load(f) or {}

        return cls(**yaml_data)

    def ensure_directories(self) -> None:
        """Create all required data directories."""
        dirs = [
            Path(self.chroma.persist_directory),
            Path(self.sqlite.database_path).parent,
            Path(self.storage.upload_dir),
            Path(self.storage.models_dir),
            Path(self.logging.file).parent,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def get_gpu_info(self) -> dict[str, Any]:
        """Get GPU information for diagnostics."""
        info: dict[str, Any] = {
            "cuda_available": torch.cuda.is_available(),
            "resolved_device": self.device.resolved_device,
            "loading_strategy": self.device.model_loading_strategy,
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_total_mb"] = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            info["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated(0) // (1024 * 1024)
        return info


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached application settings singleton."""
    settings = Settings.from_yaml()
    settings.ensure_directories()
    return settings
