# Chaal

**Technical Report**
AMD DevMaster Hackathon, Track 3: Physical AI Challenge

| | |
|---|---|
| Application | Chaal |
| Team | himanshu748 (solo) |
| Embodiment | Unitree Go2 quadruped, 12 actuated joints |
| Task | Velocity-command tracking (legged locomotion) |
| Hardware | AMD Radeon PRO, `gfx1100` (RDNA 3, Navi 31), 48 GB VRAM, 48 CUs |
| Stack | ROCm 7.2.4, PyTorch 2.10.0+rocm7.2.4, Genesis 1.3.0 (`gs.amdgpu`), rsl_rl 5.4.2 |
| Licence | Apache-2.0 |

---

## 1. Target application

A quadruped robot is given a velocity command in its own body frame, meaning a
forward speed, a sideways speed and a turn rate, and has to produce a gait that
follows it without falling over. This is the control problem underneath every
practical use of a legged robot: inspection rounds in a plant, carrying a
payload over ground a wheeled robot cannot cross, or reaching somewhere a person
should not have to go.

It is chosen here for three reasons.

**It cannot be faked.** A manipulation demo can be staged with scripted
waypoints. A quadruped either walks or it lies on the floor, and the failure is
visible in one frame of video.

**It has a metric that resists gaming.** The obvious measure, how long the robot
stays upright, is satisfied perfectly by a policy that stands still and never
moves. So every result in this report reports velocity tracking error beside
survival, and a policy that freezes scores badly on the first even while scoring
perfectly on the second.

**It needs the GPU for the reason the GPU is interesting.** Locomotion is
learned from scratch, from tens of millions of environment steps. That is not a
workload you can do on a laptop, and it makes the Radeon load-bearing rather
than decorative.

## 2. System architecture

```
                         one AMD Radeon gfx1100
   ......................................................................
   .                                                                    .
   .   Genesis rigid-body solver, gs.amdgpu backend                      .
   .     4096 Go2 robots stepped together, dt = 0.02 s, 2 substeps       .
   .              |                                     ^               .
   .              v  observations (45)                  |  joint targets .
   .   observation assembly, rewards, resets            |               .
   .     all whole-tensor ops, nothing per robot        |               .
   .              |                                     |               .
   .              v                                     |               .
   .   PPO (rsl_rl): actor 45-512-256-128-12            |               .
   .                 critic 45-512-256-128-1  ----------+               .
   .                                                                    .
   ......................................................................
                                |
                                v
                    checkpoint, then rendering
                    (the only stage that needs a GL context)
```

The important property is what is *absent*: there is no host round trip in the
loop. Genesis writes state into GPU tensors, the observation and reward code is
whole-tensor arithmetic over those same tensors, and rsl_rl reads them directly.
The only thing that crosses back to the CPU during training is one log line per
iteration.

**Observation, 45 values.** Base angular velocity (3), projected gravity (3),
the command (3), joint positions relative to the standing pose (12), joint
velocities (12), previous action (12). Base linear velocity is deliberately
excluded, since it is not cleanly measurable on a real Go2.

**Action, 12 values.** An offset per joint, scaled by 0.25 and added to the
standing pose, tracked by a PD controller at kp 20, kd 0.5.

**Episode.** 20 simulated seconds, so 1000 steps. Terminated early if the body
rolls or pitches past 10 degrees. Commands are resampled every 4 seconds within
an episode, so a policy cannot memorise one gait and coast.

**Reward.** The standard velocity-tracking formulation: two exponential tracking
terms for linear and angular velocity, plus shaping penalties on vertical
velocity, action rate, deviation from the standing pose and body height. The
reward design is not claimed as a contribution; it is the well-established set
for this task, and it is used unchanged so that the measurements are about the
platform rather than about reward engineering.

### 2.1 A note on what runs where

Rendering is kept strictly out of the training path. Training is state-based and
touches no pixels; video is produced afterwards from a saved checkpoint by
`scripts/render.py`. This matters more than it sounds, for the reason in section
6.1.

## 3. Data

**There is no dataset, and that is a property of the approach rather than an
omission.** No demonstrations are collected, no teleoperation is recorded, and
no pretrained policy is fine-tuned. The policy is trained from random
initialisation on experience the simulator generates: **49,152,000 environment
steps** for the headline run, all produced on the Radeon during the 8 minutes 41
seconds of training.

The only external asset is the Unitree Go2 URDF, which ships inside the Genesis
wheel, so the project has no download step at all. This turned out to matter:
the Radeon Cloud instance sits in mainland China, where `github.com` refuses
connections and `huggingface.co` times out, so any project depending on fetching
assets at runtime would not have run there without a mirror.

Evaluation uses no dataset either. Protocol v2 precomputes one command schedule
outside Genesis, replays it under every physical perturbation, and stores the
schedule fingerprint with the results.

## 4. How the Radeon is used

| stage | on the Radeon | evidence |
|---|---|---|
| Physics simulation | yes, `gs.amdgpu` backend | `bench-results/scaling.json` |
| Observation, reward, reset logic | yes, GPU tensors throughout | `chaal/env.py` |
| Policy inference during rollout | yes | same process, same device |
| PPO gradient updates | yes | `runs/go2-4096/summary.json` |
| Rendering for the demo video | yes, offscreen via EGL | `scripts/render.py` |

Every stage of the pipeline runs on the single GPU. There is no second device
and no CPU fallback anywhere in the training loop.

### 4.1 Seed-1 reference training run

| | |
|---|---|
| Environments | 4096 in parallel |
| Iterations | 500 |
| Wall clock | 520.9 s (8 m 41 s) |
| Experience | 49,152,000 environment steps |
| Throughput | 94,363 env-steps/s including PPO updates |
| Time per iteration | 1.042 s |
| Final mean reward | 811.94 |
| Mean episode length | 999.78 of 1000 |

This is one seed, so it establishes a reference run rather than uncertainty.
`chaal train-seeds` launches independent seeds in fresh processes and writes
every run plus mean, sample standard deviation, minimum and maximum.

The learning curve climbs strongly overall but is not monotonic: -11.0, 21.6,
190.2, 549.3, 636.8, 689.2, 734.6, 725.8, 762.2, 778.6, ending at 811.9.

As section 1 warned, a mean episode length of 999.78 out of 1000 is exactly what
a robot that has learned to stand still would produce. The reward decomposition
rules that out: the linear velocity tracking term contributes 45.85, which
inverts to an average tracking error near 0.14 m/s against commands drawn
uniformly from -1 to +1 m/s.

### 4.2 Scaling, and where the bottleneck actually is

`chaal bench` measures two things separately at each environment count: physics
stepping alone, and a full PPO iteration including rollout, advantage estimation
and gradient steps.

| environments | physics only | full training | s/iteration | peak VRAM | ratio |
|---|---|---|---|---|---|
| 256 | 41,518/s | 10,287/s | 0.60 | 0.18 GB | 4.0x |
| 512 | 81,591/s | 23,764/s | 0.52 | 0.21 GB | 3.4x |
| 1024 | 152,303/s | 42,282/s | 0.58 | 0.26 GB | 3.6x |
| 2048 | 270,530/s | 67,977/s | 0.72 | 0.36 GB | 4.0x |
| 4096 | 460,756/s | 93,546/s | 1.05 | 0.57 GB | 4.9x |
| 8192 | 849,217/s | 121,949/s | 1.61 | 0.98 GB | 7.0x |
| 16384 | 1,337,088/s | 138,330/s | 2.84 | 1.77 GB | 9.7x |
| 32768 | 1,700,322/s | 146,272/s | 5.38 | 3.42 GB | 11.6x |

**The two columns diverge, and that is the result.** Physics throughput rises
close to linearly with environment count, from 41.5k to 1.70M, a factor of 41.
Training throughput does not: it climbs steeply to about 8192 environments and
then flattens, gaining **13.4% from 8192 to 16384 and 5.7% from 16384 to 32768**
while the simulation work required to feed it doubles at each step. The ratio
between the columns widens from 3.4x to 11.6x.

The practical reading is that **past roughly 8192 environments the simulator
stops being the bottleneck and the learning update becomes it**, so additional
parallelism buys simulation throughput that the learner cannot consume. This is
worth knowing before choosing a configuration, and it is invisible if you
benchmark only the simulator, which is the usual thing to publish.

The repository now includes `chaal bench-update`, which screens PPO mini-batch
counts at the 8192-environment crossover while holding rollout data and five
learning epochs fixed. This directly tests the learner bottleneck. Throughput
alone does not select a new default; any faster profile must also pass the
multi-seed convergence protocol.

The second reading is that **memory is not the constraint anyone should be
planning around here**. The largest configuration, 32768 robots stepping in
parallel, peaks at 3.42 GB on a 48 GB card. The limit is arithmetic in the
update, not capacity, so a card with less VRAM and the same compute would reach
the same ceiling.

Reporting only the physics column would have made this project look between 3
and 12 times better than it is, depending on where the number was taken. Both
columns are measured, both are in `bench-results/scaling.json`, and the headline
throughput quoted anywhere in this report is always the training one.

## 5. Generalisation and robustness

Training randomises the velocity command and nothing else. Mass, friction and
external disturbances are never varied during training, so every perturbation
is off-distribution.

The original table used 512 environments for 10 simulated seconds. Its commands
were resampled by the environment after each reset, so conditions did not replay
the same commands despite the documentation saying they did. Those values are
retained in `bench-results/robustness.json` with protocol
`legacy-unpaired-v1`, but they are superseded and are not quoted as current
results here.

Protocol `chaal-robustness-paired-v2` fixes the comparison in four ways:

- evaluates the full 20-second episode;
- generates one deterministic command schedule outside the simulator and
  injects it into every condition;
- uses one paired push-direction schedule for both push magnitudes;
- stores the evaluation seed and SHA-256 fingerprints of both schedules.

Metrics remain masked after a fall, and tracking error is pooled across alive
robot-steps rather than averaging short and long survivors equally. Run `chaal
evaluate checkpoints/go2-4096-model_499.pt --seconds 20 --eval-seed 2026` on
Radeon to replace the superseded file. No v2 numerical claim is made before that
rerun.

## 6. Contributions

### 6.1 A silent no-op that produced a false robustness result

The first version of the robustness experiment showed a "low friction" condition
scoring **identically to baseline**, 0.095 m/s tracking error against 0.095, and
478.0 return against 478.6. That is not what a slippery floor does.

The cause: `robot.set_friction(0.2)` does change the robot's own geometry from
1.0 to 0.2, and changes contact friction not at all, because **Genesis resolves
a contact pair by taking the larger of the two surfaces' values** and the ground
plane was still at its default of 1.0.

The historical exploratory sweep produced the following values. It established
the silent max-combination failure, but it also predates the paired v2 command
protocol, so the corrected `scripts/friction_probe.py` must be rerun before the
quantitative differences are treated as current:

| robot mu | plane mu | survival | tracking error |
|---|---|---|---|
| 1.0 | 1.0 | 1.000 | 0.0972 m/s |
| 0.2 | 1.0 | 1.000 | 0.0973 m/s |
| 1.0 | 0.2 | 1.000 | 0.0960 m/s |
| 0.2 | 0.2 | 0.898 | 0.2977 m/s |

In that exploratory run, either surface alone reproduced the baseline to three
decimals while changing both surfaces produced a large response. The qualitative
max-combination defect is the contribution; v2 will provide the paired numbers.

This is worth reporting because of how it fails. It does not raise, it does not
warn, and it returns a plausible number. Any domain-randomisation sweep that
randomises friction on the robot only has this bug and nothing in its output
reveals it. Had it not been caught, this report would have contained a robustness
claim that was the baseline measured a second time.

### 6.2 Genesis cannot build a scene without an OpenGL context

`scene.build()` constructs an offscreen renderer whether or not anything is
rendered. `Visualizer.__init__` assigns its rasterizer context unconditionally,
`Visualizer.build()` calls into it unconditionally, and neither `Scene` nor
`VisOptions` exposes a flag to prevent it. `show_viewer=False` disables only the
interactive viewer.

On a ROCm container, which has no reason to ship OpenGL libraries, this fails
with `AttributeError: 'NoneType' object has no attribute 'eglQueryString'` from
inside PyOpenGL, which never mentions the real cause. Reported upstream as
[genesis-world#3129](https://github.com/Genesis-Embodied-AI/genesis-world/issues/3129)
and closed as intended: OpenGL support is not optional even with nothing to
render, so Genesis detects it early and raises when it is absent.

That answer is about the rendering being mandatory, and it leaves the error
message where it was, because what the early check raises is the PyOpenGL
`AttributeError` above. So the second half went upstream as a patch instead of
an argument:
[genesis-world#3145](https://github.com/Genesis-Embodied-AI/genesis-world/pull/3145)
probes the EGL library where the platform plugin is already validated, and
reports the cause with the packages that fix it and the OSMesa alternative,
keeping the original error as `__cause__`. The patch has since been merged.

This is why Chaal keeps rendering out of the training path entirely, and why
`chaal doctor` checks for a GL platform before any GPU time is spent.

### 6.3 Upstream contributions

| what | where |
|---|---|
| An actionable error when the EGL library cannot be loaded | [genesis-world#3145](https://github.com/Genesis-Embodied-AI/genesis-world/pull/3145) (merged pull request) |
| Unactionable GL error on ROCm containers, with reproduction | [genesis-world#3129](https://github.com/Genesis-Embodied-AI/genesis-world/issues/3129) (issue, closed as intended) |
| Measured evidence for the friction max-combination problem | [genesis-world#2718](https://github.com/Genesis-Embodied-AI/genesis-world/issues/2718#issuecomment-5121670728) (comment) |

The EGL contribution is a patch rather than a request because the issue behind it
came back with a design answer: rendering is mandatory on purpose. The half of the
report that survived that answer, an early check whose exception names its cause,
was small enough to write, so it was written and tested against both shapes a
failed library load takes.

The friction finding was independently derived here, but an existing open issue
already identified the `max()` behaviour and proposed MuJoCo's `geom_priority` as
the fix. Rather than file a duplicate on a 29,000-star repository, the
measurements were contributed to that issue, which had no comments and argued the
case qualitatively. It now carries an external empirical confirmation and the
observation that the failure is silent.

### 6.4 The measurement discipline itself

Three of the numbers in this report exist because a plausible result was checked
rather than accepted: the friction no-op, the difference between physics and
training throughput, and the possibility that a near-perfect episode length meant
a robot standing still. Each would have made the project look better if left
alone.

## 7. Deliverables

| deliverable | where |
|---|---|
| Technical report | `docs/report.md`, this document, and its PDF |
| Source code | `chaal/`, with a Dockerfile |
| Reproducibility README | `README.md` |
| Demo video | `demo-video.mp4` |
| Supplementary | `docs/upstream.md`, `bench-results/*.json` |

Every current number quoted here has committed raw evidence. Superseded v1 files
remain clearly labelled for provenance, and the README gives the exact commands
that replace them with paired v2 and multi-seed results.

## 8. Team

Solo entry by **himanshu748**. All design, implementation, measurement, and
the upstream reports are my own work. Genesis, rsl_rl and the Go2 URDF are
third-party open source, used as described above and credited in the README.
