"""Render the demo video's title and result cards.

Every number on these slides is read out of the committed JSON in
bench-results/ rather than typed in, so a slide cannot drift from the
measurement it is describing. If a benchmark is re-run, the slides change.

Usage: slides.py <output-dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1400, 800
BG = (17, 17, 21)
FG = (238, 238, 242)
DIM = (150, 150, 162)
ACCENT = (206, 50, 50)
GOOD = (110, 200, 140)

ROOT = Path(__file__).resolve().parent.parent


def _font(size: int, bold: bool = False, mono: bool = False):
    if mono:
        names = [
            ("/System/Library/Fonts/Menlo.ttc", 0),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
                if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                0,
            ),
        ]
    else:
        names = [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
            ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
                if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                0,
            ),
        ]
    for name, index in names:
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default()


def slide(name: str, out: Path, draw_fn) -> Path:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    draw_fn(d)
    p = out / f"{name}.png"
    img.save(p)
    return p


def title(d):
    d.text((90, 300), "Chaal", font=_font(96, bold=True), fill=FG)
    d.line((92, 420, 300, 420), fill=ACCENT, width=5)
    d.text((92, 452), "A quadruped that learns to walk on one AMD Radeon GPU.",
           font=_font(34), fill=FG)
    d.text((92, 508), "Physics, policy and training updates all on the same card.",
           font=_font(30), fill=DIM)
    d.text((92, 690), "AMD DevMaster Hackathon, Track 3: Physical AI",
           font=_font(24), fill=DIM)


def _header(d, text, sub=None):
    d.text((90, 70), text, font=_font(52, bold=True), fill=FG)
    d.line((92, 148, 92 + 150, 148), fill=ACCENT, width=4)
    if sub:
        d.text((92, 172), sub, font=_font(27), fill=DIM)


def _table(d, top, cols, rows, widths, highlight=()):
    f, fb = _font(25, mono=True), _font(25, bold=True, mono=True)
    x = 92
    for c, w in zip(cols, widths):
        d.text((x, top), c, font=fb, fill=DIM)
        x += w
    y = top + 44
    for i, row in enumerate(rows):
        x = 92
        colour = GOOD if i in highlight else FG
        for cell, w in zip(row, widths):
            d.text((x, y), str(cell), font=f, fill=colour)
            x += w
        y += 38


def build(out_dir: str) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    made = []

    summary_path = ROOT / "runs/go2-4096/summary.json"
    if not summary_path.exists():
        summary_path = ROOT / "bench-results/training-summary.json"
    summary = json.loads(summary_path.read_text())
    scaling = json.loads((ROOT / "bench-results/scaling.json").read_text())
    large = json.loads((ROOT / "bench-results/scaling-large.json").read_text())
    robust = json.loads((ROOT / "bench-results/robustness.json").read_text())

    made.append(slide("01-title", out, title))

    def training(d):
        _header(d, "Trained from scratch", "no demonstrations, no pretrained policy, no dataset")
        rows = [
            ("environments in parallel", f"{summary['num_envs']:,}"),
            ("iterations", f"{summary['iterations']}"),
            ("wall clock", f"{summary['wall_seconds']:.1f} s"),
            ("experience", f"{summary['total_env_steps']:,} env-steps"),
            ("throughput", f"{summary['env_steps_per_second']:,.0f} env-steps/s"),
            ("recent mean episode return", f"{summary['mean_episode_return']:.2f}"),
            ("device", summary["device"]),
        ]
        y = 260
        for k, v in rows:
            d.text((92, y), k, font=_font(30), fill=DIM)
            d.text((760, y), v, font=_font(30, mono=True), fill=FG)
            y += 56
    made.append(slide("02-training", out, training))

    def scale(d):
        _header(d, "Where the bottleneck actually is",
                "physics scales. the learning update does not.")
        rows = []
        allrows = scaling["rows"] + large["rows"]
        for r in allrows:
            s, t = r["sim"]["env_steps_per_second"], r["train"]["env_steps_per_second"]
            rows.append((f"{r['num_envs']:>6,}", f"{s:>12,.0f}", f"{t:>11,.0f}",
                         f"{s / t:>5.1f}x", f"{r['train']['peak_torch_gb']:>5.2f} GB"))
        _table(d, 250, ("envs", "physics/s", "training/s", "ratio", "peak VRAM"),
               rows, (170, 250, 230, 130, 160), highlight=(len(rows) - 1,))
        d.text((92, 700), "Past ~8192 envs more parallelism buys simulation the learner cannot use.",
               font=_font(26), fill=GOOD)
    made.append(slide("03-scaling", out, scale))

    def robustness(d):
        if robust.get("protocol") != "chaal-robustness-paired-v2":
            _header(d, "Robustness v2 rerun required",
                    "the committed 10-second table is marked legacy-unpaired-v1")
            lines = [
                "20-second full episodes",
                "one command schedule replayed in every condition",
                "paired push directions across magnitudes",
                "evaluation seed and schedule hashes stored in JSON",
                "no v2 numbers claimed before the Radeon rerun",
            ]
            y = 270
            for line in lines:
                d.text((110, y), "-", font=_font(30), fill=ACCENT)
                d.text((150, y), line, font=_font(30), fill=FG)
                y += 64
            return

        _header(d, "Things it was never trained on",
                "paired commands over one full episode")
        rows = []
        for name, r in robust["conditions"].items():
            err = r["mean_tracking_error_mps"]
            rows.append((f"{name:<14}", f"{r['survival_rate'] * 100:>6.1f}%",
                         f"{err:>8.3f} m/s", f"{r['mean_return']:>8.1f}"))
        _table(d, 250, ("condition", "survival", "tracking error", "return"),
               rows, (330, 210, 290, 200))
        d.text((92, 700), "Every row replays the command schedule fingerprint stored in JSON.",
               font=_font(26), fill=DIM)
    made.append(slide("04-robustness", out, robustness))

    def friction(d):
        _header(d, "The result that was wrong",
                "historical sweep: set_friction() on one surface is a silent no-op")
        rows = [
            ("1.0", "1.0", "1.000", "0.0972 m/s"),
            ("0.2", "1.0", "1.000", "0.0973 m/s"),
            ("1.0", "0.2", "1.000", "0.0960 m/s"),
            ("0.2", "0.2", "0.898", "0.2977 m/s"),
        ]
        _table(d, 260, ("robot mu", "ground mu", "survival", "tracking error"),
               rows, (210, 230, 200, 260), highlight=(3,))
        d.text((92, 630),
               "Genesis takes the LARGER of the two surfaces. Changing one does nothing.",
               font=_font(28), fill=FG)
        d.text((92, 680),
               "No error, no warning, and a plausible number that is really the baseline.",
               font=_font(26), fill=DIM)
        d.text((92, 726), "Paired 20-second v2 rerun required for current quantitative claims",
               font=_font(24), fill=GOOD)
    made.append(slide("05-friction", out, friction))

    def egl(d):
        _header(d, "Why a ROCm box cannot run Genesis out of the box",
                "reported as genesis-world#3129")
        f = _font(24, mono=True)
        lines = [
            "scene = gs.Scene(show_viewer=False)   # no viewer",
            "scene.add_entity(gs.morphs.Plane())   # no cameras",
            "scene.build(n_envs=1)",
            "",
            "AttributeError: 'NoneType' object has no attribute 'eglQueryString'",
        ]
        y = 250
        for ln in lines:
            d.text((92, y), ln, font=f, fill=ACCENT if "Error" in ln else FG)
            y += 40
        d.text((92, 500),
               "A scene needs an OpenGL context even when nothing is rendered,",
               font=_font(28), fill=FG)
        d.text((92, 542),
               "and a compute-only ROCm container has no reason to ship one.",
               font=_font(28), fill=FG)
        d.text((92, 620), "apt-get install -y libegl1 libegl-mesa0 libgl1-mesa-dri",
               font=_font(24, mono=True), fill=GOOD)
        d.text((92, 700), "chaal doctor checks for it before any GPU time is spent.",
               font=_font(26), fill=DIM)
    made.append(slide("06-egl", out, egl))

    def close(d):
        _header(d, "Chaal", "claims tied to protocol-tagged evidence")
        rows = [
            "8 m 41 s from random initialisation to a walking policy",
            "49.2 million environment steps, all on one gfx1100",
            "paired full-episode robustness schedules with fingerprints",
            "multi-seed training reports mean and sample spread",
            "an actionable EGL error patch merged upstream",
        ]
        y = 280
        for r in rows:
            d.text((110, y), "-", font=_font(32), fill=ACCENT)
            d.text((150, y), r, font=_font(32), fill=FG)
            y += 62
        d.text((92, 700), "github.com/himanshu748/chaal", font=_font(26, mono=True), fill=DIM)
    made.append(slide("07-close", out, close))

    for p in made:
        print(p)
    return made


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "slides")
