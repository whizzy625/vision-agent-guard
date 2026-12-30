from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Prevent macOS Apple Silicon OpenMP abort when PyTorch, FAISS, and ONNXRuntime coexist
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Centralized runtime configuration loaded from environment variables."""

    # OpenAI-compatible API (defaults configured for Alibaba Bailian / DashScope)
    api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    )
    vlm_model: str = field(default_factory=lambda: os.getenv("VLM_MODEL", "qwen3-vl-plus"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "qwen3.6-flash"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding-flash"))
    use_remote_embeddings: bool = field(
        default_factory=lambda: os.getenv("USE_REMOTE_EMBEDDINGS", "false").lower() in {"1", "true", "yes"}
    )

    # Dual-threshold routing (ArcFace cosine similarity via FAISS IndexFlatIP)
    whitelist_pass_threshold: float = field(
        default_factory=lambda: float(os.getenv("WHITELIST_PASS_THRESHOLD", "0.70"))
    )
    gray_zone_low_threshold: float = field(
        default_factory=lambda: float(os.getenv("GRAY_ZONE_LOW_THRESHOLD", "0.40"))
    )
    # Per-zone risk-tiered thresholds: (low_threshold, pass_threshold)
    # Open low-risk areas favor cost savings; high-security areas stay stricter.
    zone_thresholds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "exhibition_hall": (0.35, 0.65),
            "north_gate": (0.40, 0.70),
            "warehouse_dock": (0.40, 0.72),
            "server_corridor": (0.45, 0.80),
        }
    )
    # Restricted indoor zones where an unregistered person already got past the door (triggers P1).
    # Open/entrance zones simply deny access & log during working hours (P2 only after hours).
    restricted_zones: frozenset[str] = field(
        default_factory=lambda: frozenset({"warehouse_dock", "server_corridor"})
    )

    def get_zone_thresholds(self, zone_id: str) -> tuple[float, float]:
        return self.zone_thresholds.get(
            zone_id, (self.gray_zone_low_threshold, self.whitelist_pass_threshold)
        )

    def is_restricted_zone(self, zone_id: str) -> bool:
        return zone_id in self.restricted_zones

    # Detection & Soft-NMS settings
    yolo_model_path: str = field(default_factory=lambda: os.getenv("YOLO_MODEL_PATH", "yolov8n.pt"))
    yolo_conf_threshold: float = field(default_factory=lambda: float(os.getenv("YOLO_CONF_THRESHOLD", "0.35")))
    soft_nms_iou_threshold: float = field(default_factory=lambda: float(os.getenv("SOFT_NMS_IOU_THRESHOLD", "0.50")))
    soft_nms_sigma: float = field(default_factory=lambda: float(os.getenv("SOFT_NMS_SIGMA", "0.50")))
    soft_nms_score_threshold: float = field(default_factory=lambda: float(os.getenv("SOFT_NMS_SCORE_THRESHOLD", "0.40")))

    # Paths
    gallery_dir: Path = field(default_factory=lambda: Path(os.getenv("GALLERY_DIR", str(PROJECT_ROOT / "data" / "gallery"))))
    sop_path: Path = field(
        default_factory=lambda: Path(os.getenv("SOP_PATH", str(PROJECT_ROOT / "data" / "sop_docs" / "security_sop.md")))
    )
    hard_cases_dir: Path = field(
        default_factory=lambda: Path(os.getenv("HARD_CASES_DIR", str(PROJECT_ROOT / "data" / "hard_cases")))
    )
    db_path: Path = field(default_factory=lambda: Path(os.getenv("GUARD_DB_PATH", str(PROJECT_ROOT / "data" / "guard.db"))))
    logs_dir: Path = field(default_factory=lambda: Path(os.getenv("LOGS_DIR", str(PROJECT_ROOT / "logs"))))
    enable_run_logs: bool = field(
        default_factory=lambda: os.getenv("ENABLE_RUN_LOGS", "true").lower() in {"1", "true", "yes"}
    )

    # Mode flags
    mock_mode: bool = field(default_factory=lambda: os.getenv("MOCK_MODE", "false").lower() in {"1", "true", "yes"})
    non_working_hours: bool = field(
        default_factory=lambda: os.getenv("NON_WORKING_HOURS", "false").lower() in {"1", "true", "yes"}
    )
    alert_dedup_window_minutes: int = field(
        default_factory=lambda: int(os.getenv("ALERT_DEDUP_WINDOW_MINUTES", "30"))
    )

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key.strip())


def load_settings() -> Settings:
    return Settings()
