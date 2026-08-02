"""Does the policy survive things it was never trained on?

Training randomises the command, nothing else. So every condition here except
`baseline` is off-distribution, which is the point: a locomotion policy that
only works on the surface it was trained on is not a useful one.

Protocol v2 precomputes one command schedule outside Genesis and replays it in
every condition for a full 20-second episode. Push magnitudes also share the
same precomputed left/right directions. The schedule hashes are stored with the
results, making the pairing auditable rather than merely asserted.

One scene is built and reused across conditions, with each perturbation undone
afterwards. Rebuilding per condition would cost a minute of kernel compilation
each time and would risk the conditions not being otherwise identical.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .env import Go2LocomotionEnv
from .schedule import (
    CommandSchedule,
    PushSchedule,
    build_command_schedule,
    build_push_schedule,
    schedule_sha256,
)

CONDITIONS: dict[str, dict] = {
    "baseline": {},
    "payload_3kg": {"payload": 3.0},
    "payload_6kg": {"payload": 6.0},
    "friction_0.5": {"friction": 0.5},
    "friction_0.3": {"friction": 0.3},
    "friction_0.2": {"friction": 0.2},
    "push_0.5mps": {"push": 0.5},
    "push_1.0mps": {"push": 1.0},
}

#: Genesis resolves a contact pair by taking the LARGER of the two geoms'
#: friction values. Measured directly: robot 0.2 against plane 1.0 is
#: indistinguishable from baseline (survival 1.000, error 0.097 m/s), and so is
#: plane 0.2 against robot 1.0, while setting both to 0.2 drops survival to
#: 0.898 and triples tracking error. So a friction condition MUST set both
#: surfaces. Setting only the robot, which is the obvious thing to write, is a
#: silent no-op that quietly measures the baseline a second time.
FRICTION_NEEDS_BOTH_SURFACES = True


def _push(env: Go2LocomotionEnv, speed: float, signs: torch.Tensor) -> None:
    """Shove the base sideways by overwriting its linear velocity DOFs."""
    n = env.num_envs
    if tuple(signs.shape) != (n,):
        raise ValueError(f"push signs must have shape {(n,)}, got {tuple(signs.shape)}")
    vel = torch.zeros((n, 6), device=env.device)
    vel[:, 1] = signs.to(device=env.device, dtype=vel.dtype) * speed
    env.robot.set_dofs_velocity(vel, [0, 1, 2, 3, 4, 5])


@torch.no_grad()
def evaluate(
    env: Go2LocomotionEnv,
    policy,
    seconds: float = 20.0,
    push: float = 0.0,
    push_every_s: float = 2.0,
    commands: CommandSchedule | None = None,
    push_signs: PushSchedule | None = None,
    eval_seed: int = 2026,
) -> dict:
    ranges = (env.task.lin_vel_x, env.task.lin_vel_y, env.task.ang_vel_z)
    if commands is None:
        commands = build_command_schedule(
            env.num_envs, seconds, env.task.resample_s, ranges, eval_seed
        )
    if push_signs is None:
        push_signs = build_push_schedule(
            env.num_envs, seconds, push_every_s, eval_seed + 1
        )

    steps = int(seconds / env.task.dt)
    resample_every = int(env.task.resample_s / env.task.dt)
    push_every = int(push_every_s / env.task.dt)
    if steps < 1:
        raise ValueError("seconds must cover at least one simulation step")
    if resample_every < 1 or push_every < 1:
        raise ValueError("resample and push intervals must cover at least one step")
    expected_segments = 1 + max(steps - 1, 0) // resample_every
    expected_pushes = len(range(push_every, steps, push_every))
    if len(commands) != expected_segments:
        raise ValueError(
            f"command schedule has {len(commands)} segments, expected {expected_segments}"
        )
    if push and len(push_signs) != expected_pushes:
        raise ValueError(
            f"push schedule has {len(push_signs)} events, expected {expected_pushes}"
        )

    command_tensor = torch.as_tensor(commands, dtype=torch.float32, device=env.device)
    expected_shape = (expected_segments, env.num_envs, 3)
    if tuple(command_tensor.shape) != expected_shape:
        raise ValueError(
            f"command schedule must have shape {expected_shape}, got {tuple(command_tensor.shape)}"
        )
    push_tensor = torch.as_tensor(push_signs, dtype=torch.float32, device=env.device)

    previous_auto_resample = env.auto_resample_commands
    env.auto_resample_commands = False
    try:
        obs, _ = env.reset()
        env.set_commands(command_tensor[0])
        obs = env.get_observations()

        alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        tracking_err = torch.zeros(env.num_envs, device=env.device)
        counted = torch.zeros(env.num_envs, device=env.device)
        returns = torch.zeros(env.num_envs, device=env.device)
        push_index = 0

        for i in range(steps):
            if i > 0 and i % resample_every == 0:
                env.set_commands(command_tensor[i // resample_every])
                obs = env.get_observations()
            if push and i > 0 and i % push_every == 0:
                _push(env, push, push_tensor[push_index])
                push_index += 1
            obs, rew, done, extras = env.step(policy(obs))

            # A robot that has already fallen must not keep accruing credit, so
            # every metric below is masked by whether this env is still standing.
            fell = done & ~extras["time_outs"]
            alive &= ~fell
            err = torch.norm(env.commands[:, :2] - env.base_lin_vel[:, :2], dim=1)
            zero = torch.zeros_like(err)
            tracking_err += torch.where(alive, err, zero)
            counted += alive.float()
            returns += torch.where(alive, rew, zero)
    finally:
        env.auto_resample_commands = previous_auto_resample

    mean_tracking = float(tracking_err.sum() / counted.sum().clamp(min=1.0))

    return {
        "survival_rate": round(float(alive.float().mean()), 4),
        "mean_tracking_error_mps": round(mean_tracking, 4),
        "mean_return": round(float(returns.mean()), 3),
        "num_envs": env.num_envs,
        "seconds": seconds,
        "alive_robot_steps": int(counted.sum()),
        "command_schedule_sha256": schedule_sha256(commands),
        "push_schedule_sha256": schedule_sha256(push_signs) if push else None,
    }


def load_policy(checkpoint: str, env: Go2LocomotionEnv):
    """Load an rsl_rl checkpoint against an existing env, returning obs -> action.

    Takes the env rather than building one, because a Genesis scene costs about
    a minute of kernel compilation and both callers already have one.
    """
    from rsl_rl.runners import OnPolicyRunner

    from .train import train_config

    runner = OnPolicyRunner(env, train_config(1), log_dir=None, device=str(env.device))
    runner.load(checkpoint)
    return runner.get_inference_policy(device=env.device)


def run_all(
    checkpoint: str,
    num_envs: int = 512,
    out: str = "bench-results/robustness.json",
    seconds: float = 20.0,
    eval_seed: int = 2026,
) -> dict:
    import genesis as gs

    gs.init(backend=gs.amdgpu, logging_level="warning")
    env = Go2LocomotionEnv(num_envs=num_envs)
    policy = load_policy(checkpoint, env)

    trunk = env.robot.links[0]
    base_mass = float(trunk.get_mass())
    plane = env.scene.entities[0]
    rows = {}
    command_schedule = build_command_schedule(
        num_envs,
        seconds,
        env.task.resample_s,
        (env.task.lin_vel_x, env.task.lin_vel_y, env.task.ang_vel_z),
        eval_seed,
    )
    push_every_s = 2.0
    push_schedule = build_push_schedule(
        num_envs, seconds, push_every_s, eval_seed + 1
    )

    for name, kwargs in CONDITIONS.items():
        notes = []
        payload = kwargs.get("payload", 0.0)
        friction = kwargs.get("friction")
        if payload:
            trunk.set_mass(base_mass + payload)
            notes.append(f"trunk mass {base_mass:.2f} -> {float(trunk.get_mass()):.2f} kg")
        if friction is not None:
            env.robot.set_friction(friction)
            plane.set_friction(friction)
            notes.append(f"friction {friction} on both robot and ground")
        if kwargs.get("push"):
            notes.append(f"push {kwargs['push']} m/s every 2.0 s")

        try:
            t0 = time.time()
            row = evaluate(
                env,
                policy,
                seconds=seconds,
                push=kwargs.get("push", 0.0),
                push_every_s=push_every_s,
                commands=command_schedule,
                push_signs=push_schedule,
                eval_seed=eval_seed,
            )
            row["notes"] = notes
            row["eval_seconds"] = round(time.time() - t0, 1)
            rows[name] = row
            print(
                f"{name:<14} survival={row['survival_rate']:.3f}  "
                f"tracking_err={row['mean_tracking_error_mps']:.3f} m/s  "
                f"return={row['mean_return']:.1f}",
                flush=True,
            )
        finally:
            # Undo even if evaluation fails, so a diagnostic rerun starts from
            # the physical condition it requested.
            if payload:
                trunk.set_mass(base_mass)
            if friction is not None:
                env.robot.set_friction(1.0)
                plane.set_friction(1.0)

    result = {
        "protocol": "chaal-robustness-paired-v2",
        "checkpoint": checkpoint,
        "base_trunk_mass_kg": round(base_mass, 3),
        "device": torch.cuda.get_device_properties(0).gcnArchName,
        "eval_seed": eval_seed,
        "seconds": seconds,
        "command_resample_s": env.task.resample_s,
        "command_schedule_sha256": schedule_sha256(command_schedule),
        "push_every_s": push_every_s,
        "push_schedule_sha256": schedule_sha256(push_schedule),
        "pairing": (
            "All conditions replay the same command schedule. Push conditions "
            "also replay the same direction schedule."
        ),
        "conditions": rows,
    }
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {p}")
    print("CHAAL_DONE")
    return result
