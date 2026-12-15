"""OpenAI inference for a simulation."""

from config import load_env
from openai import AsyncClient
from simulator.inference.openai.run_simulation import run_simulation_with_openai

__all__ = ["get_openai_client", "run_simulation_with_openai"]

_client: AsyncClient | None = None


def get_openai_client() -> AsyncClient:
    """Return the shared async OpenAI client, creating it the first time it is needed."""
    global _client
    if _client is None:
        load_env()
        _client = AsyncClient()
    return _client
