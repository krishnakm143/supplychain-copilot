"""Process-wide service container: dataset + fitted forecast engine + analyst agent."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from .agent import AnalystAgent
from .config import Settings, get_settings
from .data import Dataset, load_dataset
from .forecast import ForecastEngine
from .llm import LLMClient

log = logging.getLogger(__name__)
_lock = threading.Lock()
_instance: Copilot | None = None


@dataclass
class Copilot:
    ds: Dataset
    engine: ForecastEngine
    agent: AnalystAgent

    @classmethod
    def build(cls, settings: Settings | None = None, llm: LLMClient | None = None) -> Copilot:
        settings = settings or get_settings()
        ds = load_dataset(settings)
        engine = ForecastEngine(ds, settings).fit()
        return cls(ds=ds, engine=engine, agent=AnalystAgent(engine, llm))


def get_copilot() -> Copilot:
    global _instance
    with _lock:
        if _instance is None:
            log.info("building copilot (loading data, fitting models)")
            _instance = Copilot.build()
        return _instance
