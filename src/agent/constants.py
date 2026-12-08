"""Shared agent limits that do not depend on LangGraph being installed."""


MAX_ITERATIONS = 5


def clamp_max_iterations(value: object) -> int:
    """Keep the configured limit between one and the hard ceiling of five."""
    if isinstance(value, bool):
        configured = MAX_ITERATIONS
    else:
        try:
            configured = int(value)
        except (TypeError, ValueError):
            configured = MAX_ITERATIONS
    return max(1, min(configured, MAX_ITERATIONS))
