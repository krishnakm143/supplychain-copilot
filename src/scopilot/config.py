"""Central settings. Everything is overridable through environment variables (prefix SCOPILOT_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("SCOPILOT_DATA_DIR", PROJECT_ROOT / "data"))
    artifacts_dir: Path = field(
        default_factory=lambda: _env_path("SCOPILOT_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")
    )
    seed: int = int(os.getenv("SCOPILOT_SEED", "7"))
    # Gradient boosting capacity; lower it for quick experiments.
    gbm_max_iter: int = int(os.getenv("SCOPILOT_GBM_MAX_ITER", "250"))
    gbm_learning_rate: float = float(os.getenv("SCOPILOT_GBM_LR", "0.06"))
    default_horizon: int = 14
    max_horizon: int = 56
    default_service_level: float = 0.95


def get_settings() -> Settings:
    return Settings()
