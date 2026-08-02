"""Pure result aggregation helpers, kept independent of Genesis and torch."""
from __future__ import annotations

import statistics
from collections.abc import Sequence

SEED_METRICS = (
    "wall_seconds",
    "env_steps_per_second",
    "seconds_per_iteration",
    "mean_episode_return",
)


def aggregate_seed_summaries(summaries: Sequence[dict]) -> dict:
    """Aggregate independent training runs without hiding the individual runs."""
    if not summaries:
        raise ValueError("at least one seed summary is required")
    seeds = [int(summary["seed"]) for summary in summaries]
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed summaries must have unique seeds")

    metrics = {}
    for name in SEED_METRICS:
        values = [float(summary[name]) for summary in summaries]
        metrics[name] = {
            "mean": round(statistics.fmean(values), 4),
            "sample_std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "min": round(min(values), 4),
            "max": round(max(values), 4),
        }

    return {
        "protocol": "chaal-training-multiseed-v1",
        "seed_count": len(summaries),
        "seeds": seeds,
        "metrics": metrics,
        "runs": list(summaries),
    }
