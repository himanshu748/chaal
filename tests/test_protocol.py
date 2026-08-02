import pytest

from chaal.results import aggregate_seed_summaries
from chaal.schedule import (
    build_command_schedule,
    build_push_schedule,
    schedule_sha256,
)


RANGES = ((-1.0, 1.0), (-0.5, 0.5), (-2.0, 2.0))


def test_command_schedule_is_deterministic_and_full_episode_length():
    first = build_command_schedule(4, 20.0, 4.0, RANGES, seed=2026)
    again = build_command_schedule(4, 20.0, 4.0, RANGES, seed=2026)
    other = build_command_schedule(4, 20.0, 4.0, RANGES, seed=2027)

    assert first == again
    assert first != other
    assert len(first) == 5
    assert all(len(segment) == 4 for segment in first)
    assert schedule_sha256(first) == schedule_sha256(again)
    assert schedule_sha256(first) != schedule_sha256(other)
    assert schedule_sha256(first) == "e536c1e968055f9a132239ec675511caf0349e6a4cbb6361136f5eea33e38ab4"


def test_every_command_stays_inside_its_declared_range():
    schedule = build_command_schedule(8, 20.0, 4.0, RANGES, seed=9)
    for segment in schedule:
        for command in segment:
            assert all(lo <= value <= hi for value, (lo, hi) in zip(command, RANGES))


def test_push_schedule_has_one_paired_direction_set_per_event():
    pushes = build_push_schedule(6, 20.0, 2.0, seed=2027)
    assert len(pushes) == 9
    assert all(len(event) == 6 for event in pushes)
    assert {value for event in pushes for value in event} <= {-1.0, 1.0}
    assert pushes == build_push_schedule(6, 20.0, 2.0, seed=2027)
    assert schedule_sha256(pushes) == "42b8ea57efddfe9aadab29dd1b760559e9d8c5f00601ac54e54bbc5421015d24"


def test_multiseed_aggregate_keeps_runs_and_reports_sample_spread():
    rows = [
        {
            "seed": 1,
            "wall_seconds": 10.0,
            "env_steps_per_second": 100.0,
            "seconds_per_iteration": 1.0,
            "mean_episode_return": 20.0,
        },
        {
            "seed": 2,
            "wall_seconds": 12.0,
            "env_steps_per_second": 80.0,
            "seconds_per_iteration": 1.2,
            "mean_episode_return": 24.0,
        },
        {
            "seed": 3,
            "wall_seconds": 11.0,
            "env_steps_per_second": 90.0,
            "seconds_per_iteration": 1.1,
            "mean_episode_return": 22.0,
        },
    ]
    result = aggregate_seed_summaries(rows)
    assert result["seed_count"] == 3
    assert result["seeds"] == [1, 2, 3]
    assert result["metrics"]["mean_episode_return"] == {
        "mean": 22.0,
        "sample_std": 2.0,
        "min": 20.0,
        "max": 24.0,
    }
    assert result["runs"] == rows


def test_protocol_inputs_fail_loudly_instead_of_silently_changing_shape():
    with pytest.raises(ValueError, match="num_envs"):
        build_command_schedule(0, 20.0, 4.0, RANGES, seed=1)
    with pytest.raises(ValueError, match="ranges"):
        build_command_schedule(2, 20.0, 4.0, ((-1.0, 1.0),), seed=1)
    with pytest.raises(ValueError, match="unique"):
        aggregate_seed_summaries(
            [
                {
                    "seed": 1,
                    "wall_seconds": 1,
                    "env_steps_per_second": 1,
                    "seconds_per_iteration": 1,
                    "mean_episode_return": 1,
                },
                {
                    "seed": 1,
                    "wall_seconds": 2,
                    "env_steps_per_second": 2,
                    "seconds_per_iteration": 2,
                    "mean_episode_return": 2,
                },
            ]
        )
