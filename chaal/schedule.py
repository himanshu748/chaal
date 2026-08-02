"""Deterministic evaluation schedules that do not depend on GPU RNG state."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence

Command = tuple[float, float, float]
CommandSchedule = tuple[tuple[Command, ...], ...]
PushSchedule = tuple[tuple[float, ...], ...]


def _positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def build_command_schedule(
    num_envs: int,
    seconds: float,
    resample_s: float,
    ranges: Sequence[tuple[float, float]],
    seed: int,
) -> CommandSchedule:
    """Precompute the commands shared by every robustness condition."""
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    _positive("seconds", seconds)
    _positive("resample_s", resample_s)
    if len(ranges) != 3 or any(lo > hi for lo, hi in ranges):
        raise ValueError("ranges must contain three ordered (low, high) pairs")

    segments = max(1, math.ceil(seconds / resample_s))
    rng = random.Random(seed)
    return tuple(
        tuple(
            tuple(rng.uniform(lo, hi) for lo, hi in ranges)  # type: ignore[misc]
            for _ in range(num_envs)
        )
        for _ in range(segments)
    )


def build_push_schedule(
    num_envs: int,
    seconds: float,
    push_every_s: float,
    seed: int,
) -> PushSchedule:
    """Precompute paired left/right push directions for every magnitude."""
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    _positive("seconds", seconds)
    _positive("push_every_s", push_every_s)

    event_count = 0
    event_time = push_every_s
    while event_time < seconds - 1e-12:
        event_count += 1
        event_time += push_every_s

    rng = random.Random(seed)
    return tuple(
        tuple(-1.0 if rng.random() < 0.5 else 1.0 for _ in range(num_envs))
        for _ in range(event_count)
    )


def schedule_sha256(schedule: Sequence) -> str:
    """Stable fingerprint written beside results so pairing is auditable."""
    payload = json.dumps(schedule, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
