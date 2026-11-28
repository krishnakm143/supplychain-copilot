import os

# Fully offline + fast: heuristic LLM fallback and a lighter GBM for the test session.
os.environ.setdefault("LLM_OFFLINE", "1")
os.environ.setdefault("SCOPILOT_GBM_MAX_ITER", "80")
os.environ.pop("ANTHROPIC_API_KEY", None)

import pytest  # noqa: E402

from scopilot.data import load_dataset  # noqa: E402
from scopilot.service import get_copilot  # noqa: E402


@pytest.fixture(scope="session")
def ds():
    return load_dataset()


@pytest.fixture(scope="session")
def copilot():
    return get_copilot()


@pytest.fixture(scope="session")
def engine(copilot):
    return copilot.engine
