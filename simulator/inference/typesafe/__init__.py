"""TypeSafe inference for a simulation."""

from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

from config import load_env, setting

__all__ = ["get_typesafe_client", "run_simulation_with_typesafe"]

_client: AsyncTypeSafeClient | None = None


def get_typesafe_client() -> AsyncTypeSafeClient:
    """Return the shared async TypeSafe client, creating it the first time it is needed.

    The client retries rate-limit and server errors with the configured count and delay.
    """
    global _client
    if _client is None:
        load_env()
        # Delay starts at the configured base and doubles on each retry.
        max_retries = int(setting("TYPESAFE_MAX_RETRIES"))
        backoff_initial = float(setting("TYPESAFE_RETRY_BASE_SECONDS"))
        _client = AsyncTypeSafeClient(
            retry=RetryPolicy(
                max_retries=max_retries,
                backoff_initial=backoff_initial,
                backoff_max=backoff_initial * 2 ** max(max_retries - 1, 0),
                backoff_jitter=0,
                http_statuses={429, *range(500, 600)},
                api_connection_error=True,
                api_timeout_error=True,
                timeout=None,
            )
        )
    return _client


# Imported after the client exists so this module can finish loading.
from simulator.inference.typesafe.run_simulation import run_simulation_with_typesafe
