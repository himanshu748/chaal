# Chaal

A Unitree Go2 quadruped learns to walk on a command, and every part of that
happens on one AMD Radeon GPU: the physics of 4096 robots stepping in parallel,
the policy that controls them, and the PPO updates that train it. Nothing is
offloaded, and no pretrained policy is used. The committed seed-1 reference run
trains from scratch in **8 minutes 41 seconds** over 49.2 million environment
steps. Multi-seed training and a paired full-episode robustness protocol are now
first-class commands, so a single run is no longer presented as uncertainty.

Built for the AMD AI DevMaster Hackathon, Track 3: Physical AI. Simulation is
Genesis on its `gs.amdgpu` backend, learning is PPO via rsl_rl, both on ROCm.

## Watch it walk

**[youtu.be/MQitVuttx-w](https://youtu.be/MQitVuttx-w)**, 3 m 37 s. The gait
footage is from the trained checkpoint. Its result cards show the original v1
robustness run, which is now marked superseded; regenerate the video after the
paired v2 rerun. The same historical file is committed as `demo-video.mp4`.

## Run it

Genesis needs an OpenGL platform to build a scene even when nothing is rendered,
and a ROCm container has no reason to ship one. This is the step that is missing
from every other set of instructions, so it comes first:

```bash
apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6
```

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/chaal doctor
```

`doctor` on the box this was built on:

```
arch:            gfx1100
vram_gb:         48.0
compute_units:   48
torch:           2.10.0+rocm7.2.4.git3d3aa833
genesis:         1.3.0
gl_platform:     libEGL.so.1
ready
```

Train three independent seeds, evaluate with paired commands for a full episode,
benchmark, and run the CPU-only protocol tests:

```bash
.venv/bin/chaal train-seeds --seeds 1,2,3 --num-envs 4096 --iterations 500
.venv/bin/chaal evaluate checkpoints/go2-4096-model_499.pt --num-envs 512 --seconds 20 --eval-seed 2026
.venv/bin/chaal bench --envs 256,512,1024,2048,4096,8192
.venv/bin/chaal bench-update --num-envs 8192 --mini-batches 1,2,4,8
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

The Dockerfile pins the ROCm, Ubuntu, Python, PyTorch, Genesis and rsl_rl
versions and includes the checkpoint, benchmark evidence and protocol tests.

## What the GPU actually does

Every number below was measured on one Radeon PRO (`gfx1100`, RDNA 3, 48 GB)
through ROCm 7.2.4. The raw JSON is in `bench-results/`.

### Training, seed-1 reference run

| | |
|---|---|
| Environments | 4096 in parallel |
| Iterations | 500 |
| Wall clock | 520.9 s |
| Experience | 49,152,000 environment steps |
| Throughput | 94,363 env-steps/s, simulation and PPO updates together |
| Per iteration | 1.042 s |
| Final mean reward | 811.94 |
| Mean episode length | 999.78 of a 1000-step cap |

This is one seed, so it is a reference measurement rather than a variance
estimate. `chaal train-seeds` writes every run plus mean, sample standard
deviation, minimum and maximum to `bench-results/training-multiseed.json`.

Mean episode length that close to the cap would also be what standing still
looks like, so it is not evidence on its own. The velocity tracking term
contributes 45.85 of the reward, which works out to an average tracking error
around 0.14 m/s against commands drawn from -1 to +1 m/s. The robot is following
orders, not freezing.

### Where the time goes as you add environments

| environments | physics only | full training | s/iteration | peak VRAM |
|---|---|---|---|---|
| 256 | 41,518/s | 10,287/s | 0.60 | 0.18 GB |
| 512 | 81,591/s | 23,764/s | 0.52 | 0.21 GB |
| 1024 | 152,303/s | 42,282/s | 0.58 | 0.26 GB |
| 2048 | 270,530/s | 67,977/s | 0.72 | 0.36 GB |
| 4096 | 460,756/s | 93,546/s | 1.05 | 0.57 GB |
| 8192 | 849,217/s | 121,949/s | 1.61 | 0.98 GB |
| 16384 | 1,337,088/s | 138,330/s | 2.84 | 1.77 GB |
| 32768 | 1,700,322/s | 146,272/s | 5.38 | 3.42 GB |

Physics throughput rises almost linearly with environment count, 41 times over
that range. Training throughput does not. It climbs steeply to about 8192
environments and then flattens: **+13% from 8192 to 16384, and +6% from 16384 to
32768**, while the simulation work needed to feed it doubles each time. The gap
between the columns widens from 3.4x to 11.6x.

That is the finding. **Past roughly 8192 environments the simulator stops being
the bottleneck and the PPO update becomes it**, so more parallelism buys
simulation you cannot use. Anyone sizing a run on this hardware wants to know
that, and benchmarking only the simulator hides it completely.

`chaal bench-update` now screens PPO mini-batch counts at that crossover while
holding rollout data and five learning epochs fixed. It reports throughput only;
a faster profile does not become the default until `train-seeds` also validates
learning quality.

Memory never enters into it. The largest configuration peaks at 3.42 GB on a
48 GB card. The limit is arithmetic in the update, not capacity.

Quoting the physics column alone would make this look 3 to 12 times better than
it is, depending where you took the number. Both are measured and both are in
the JSON.

## Paired full-episode robustness protocol

Training randomises the velocity command and nothing else. Mass, friction and
disturbances are never varied, so every perturbation is off-distribution. The v2
evaluator precomputes one command schedule, replays it for all conditions over
the full 20-second episode, and pairs push directions across magnitudes. It
writes both schedule SHA-256 fingerprints beside the results.

The committed `bench-results/robustness.json` is explicitly marked
`legacy-unpaired-v1`. Its old 10-second values are retained for provenance but
are not repeated here as current claims. Run the command above on Radeon to
replace it with `chaal-robustness-paired-v2`. Survival and tracking error will
again be reported together after that rerun.

## Two things that cost time, written down so they cost you less

Both are in [docs/upstream.md](docs/upstream.md) with reproductions.

**Genesis cannot build a scene without an OpenGL context**, even with
`show_viewer=False` and no cameras, and on a ROCm container the failure is a
PyOpenGL `AttributeError` that never mentions the real cause. Reported as
[genesis-world#3129](https://github.com/Genesis-Embodied-AI/genesis-world/issues/3129)
and closed as intended, the rendering being mandatory by design. The error
message was the part left standing, so it went upstream as a patch:
[genesis-world#3145](https://github.com/Genesis-Embodied-AI/genesis-world/pull/3145).
The patch was merged upstream.

**`set_friction()` on one entity does nothing.** Genesis resolves a contact pair
by taking the larger of the two surfaces' friction, so changing only the robot
while the ground sits at its default of 1.0 is a silent no-op. The historical
exploratory sweep below exposed it, but predates the paired command protocol:

| robot mu | plane mu | survival | tracking error |
|---|---|---|---|
| 1.0 | 1.0 | 1.000 | 0.0972 m/s |
| 0.2 | 1.0 | 1.000 | 0.0973 m/s |
| 1.0 | 0.2 | 1.000 | 0.0960 m/s |
| 0.2 | 0.2 | 0.898 | 0.2977 m/s |

The first version of the robustness table above had a "low friction" row that
was really the baseline measured a second time. It does not raise, it does not
warn, and the number looks reasonable. Contributed as measurements to the
existing
[genesis-world#2718](https://github.com/Genesis-Embodied-AI/genesis-world/issues/2718).
The corrected `scripts/friction_probe.py` writes paired full-episode v2 results;
the exact differences above remain provenance until that Radeon rerun.

Set both:

```python
robot.set_friction(mu)
plane.set_friction(mu)
```

## Layout

| file | what it is |
|---|---|
| `chaal/env.py` | the Go2 velocity-tracking environment, fully vectorised |
| `chaal/train.py` | PPO configuration and the training entry point |
| `chaal/schedule.py` | deterministic paired command and push schedules |
| `chaal/results.py` | transparent multi-seed aggregation |
| `chaal/bench.py` | the environment-count sweep, physics and training separately |
| `chaal/eval.py` | robustness conditions and their metrics |
| `chaal/cli.py` | `doctor`, `train`, `train-seeds`, `bench`, `evaluate` |
| `scripts/render.py` | renders a checkpoint to video, kept out of the training path |
| `tests/` | CPU-only checks for pairing, fingerprints and aggregation |
| `bench-results/` | the raw JSON behind every number above |

## Licence

Apache-2.0. The Go2 URDF ships with Genesis. The reward formulation is the
standard velocity-tracking set used across legged locomotion work; the
contribution here is the pipeline on ROCm and the measurements, not the reward
design.
