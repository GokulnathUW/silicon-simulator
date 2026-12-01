"""Tests for prompt-cache summary math."""

import math

from eval.prompt_cache import (
    cache_hit_rate,
    cache_reuse_rate,
    cost_savings,
    input_cost,
    latency_improvement,
)


def test_cache_hit_rate_is_reads_over_input_tokens() -> None:
    """Hit rate is the share of input tokens read from the cache."""
    assert cache_hit_rate(25, 100) == 0.25


def test_cache_hit_rate_is_none_without_input_tokens() -> None:
    """A run with no input tokens has no hit rate."""
    assert cache_hit_rate(0, 0) is None


def test_latency_improvement_is_the_drop_from_the_previous_mode() -> None:
    """Improvement is how much faster this mode is than the previous one."""
    assert latency_improvement(1.0, 2.0) == 0.5


def test_latency_improvement_is_none_without_a_previous_mode() -> None:
    """The first mode has no previous latency to compare with."""
    assert latency_improvement(1.0, None) is None
    assert latency_improvement(None, 2.0) is None
    assert latency_improvement(1.0, 0.0) is None


def test_cache_reuse_rate_is_reads_over_writes() -> None:
    """Reuse rate is how many cached tokens were read per token written."""
    assert cache_reuse_rate(50, 25) == 2.0


def test_cache_reuse_rate_is_none_without_writes() -> None:
    """A run that wrote nothing has no reuse rate."""
    assert cache_reuse_rate(0, 0) is None


def test_input_cost_prices_uncached_reads_and_writes() -> None:
    """gpt-6.1-terra bills each input bucket at its own short-context rate."""
    assert input_cost(1_000_000, 0, 0) == 1.00
    assert input_cost(1_000_000, 1_000_000, 0) == 0.05
    assert input_cost(1_000_000, 0, 1_000_000) == 1.25
    assert math.isclose(input_cost(1_000_000, 200_000, 300_000), 0.885)


def test_cost_savings_is_the_drop_from_the_previous_mode() -> None:
    """Savings is how much cheaper this mode is than the previous one."""
    assert cost_savings(0.5, 1.0) == 0.5


def test_cost_savings_is_none_without_a_previous_mode() -> None:
    """The first mode has no previous cost to compare with."""
    assert cost_savings(0.5, None) is None
    assert cost_savings(0.5, 0.0) is None
