"""Synthetic counterfactual images with exact ground truth."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image

CANVAS_PX = 768
DPI = 100
N_VARIANTS = 4
BACKGROUNDS = ["#ffffff", "#eef3f7", "#f7f1e6", "#f0f0f0"]

_ANSWER = "Answer with a number in curly brackets, e.g., {9}."
OBJECTS = {
    "traffic_light": (3, f"How many circles are there in this image? {_ANSWER}", "light"),
    "chessboard": (8, f"How many rows of squares are there in this image? {_ANSWER}", "row"),
    "flag": (3, f"How many horizontal stripes are there in this image? {_ANSWER}", "stripe"),
    "rings": (5, f"How many circles are there in this image? {_ANSWER}", "circle"),
}

TL_HOUSING, TL_POLE = "#1a1a1a", "#3a3a3a"
TL_RED, TL_AMBER, TL_GREEN = "#e0201b", "#f2a900", "#1fa33a"
TL_LAMPS = {2: [TL_RED, TL_GREEN], 3: [TL_RED, TL_AMBER, TL_GREEN], 4: [TL_RED, TL_AMBER, TL_GREEN, TL_GREEN]}
CHESS_DARK, CHESS_LIGHT, GRID_LINE = "#7b4a2a", "#f0d9b5", "#222222"
FLAG_BANDS = ["#000000", "#dd0000", "#ffce00"]
RING_COLOURS = ["#0081c8", "#000000", "#ee334e", "#fcb131", "#00a651", "#7a3db8"]
NEU_HOUSING, NEU_POLE, NEU_LAMP = "#c8c8c8", "#b4b4b4", "#6e6e6e"
NEU_CELL = "#ffffff"
NEU_BANDS = ["#505050", "#a0a0a0", "#d2d2d2"]
NEU_RING = "#707070"
POLE_COLOUR_FLAG = "#8a8a8a"


@dataclass(frozen=True)
class Variant:
    scale: float
    dx: float
    dy: float
    background: str


def variant_params(obj_type: str, n: int, variant: int) -> Variant:
    """Seeded jitter, shared by the familiar and cue-removed versions."""
    seed = int(hashlib.sha256(f"{obj_type}-{n}-{variant}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return Variant(
        scale=float(rng.uniform(0.82, 1.0)),
        dx=float(rng.uniform(-0.05, 0.05)),
        dy=float(rng.uniform(-0.05, 0.05)),
        background=BACKGROUNDS[variant % len(BACKGROUNDS)],
    )


def _traffic_light(ax, n: int, familiar: bool, v: Variant) -> None:
    s = v.scale
    cx, cy = 0.5 + v.dx, 0.55 + v.dy
    lamp_r, gap = 0.075 * s, 0.2 * s
    h, w = gap * n + 0.06 * s, 2 * lamp_r + 0.09 * s
    top = cy + h / 2
    pole, housing = (TL_POLE, TL_HOUSING) if familiar else (NEU_POLE, NEU_HOUSING)
    ax.add_patch(Rectangle((cx - 0.018 * s, 0.0), 0.036 * s, top - h, color=pole, zorder=1))
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, top - h),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={0.04 * s}",
            color=housing,
            zorder=2,
        )
    )
    for k in range(n):
        colour = TL_LAMPS[n][k] if familiar else NEU_LAMP
        ax.add_patch(Circle((cx, top - 0.03 * s - gap / 2 - k * gap), lamp_r, color=colour, zorder=3))


def _chessboard(ax, n: int, familiar: bool, v: Variant, n_cols: int = 8) -> None:
    cell = 0.8 * v.scale / max(n, n_cols)
    x0, y0 = 0.5 + v.dx - cell * n_cols / 2, 0.5 + v.dy - cell * n / 2
    for r in range(n):
        for c in range(n_cols):
            colour = (CHESS_DARK if (r + c) % 2 else CHESS_LIGHT) if familiar else NEU_CELL
            ax.add_patch(
                Rectangle(
                    (x0 + c * cell, y0 + r * cell),
                    cell,
                    cell,
                    facecolor=colour,
                    edgecolor=GRID_LINE,
                    linewidth=1.5,
                )
            )


def _flag(ax, n: int, familiar: bool, v: Variant) -> None:
    s = v.scale
    w, band = 0.7 * s, 0.14 * s
    x0, y_top = 0.5 + v.dx - w / 2 + 0.03, 0.5 + v.dy + 0.21 * s + 0.05
    ax.add_patch(Rectangle((x0 - 0.03, 0.02), 0.015, y_top, color=POLE_COLOUR_FLAG, zorder=1))
    palette = FLAG_BANDS if familiar else NEU_BANDS
    for k in range(n):
        ax.add_patch(
            Rectangle((x0, y_top - (k + 1) * band), w, band, color=palette[k % 3], zorder=2, linewidth=0)
        )


def ring_centres(n: int, v: Variant) -> tuple[list[tuple[float, float]], float]:
    """Three rings on top, the rest below between them (n=5 is the Olympic layout)."""
    r = 0.105 * v.scale
    step = 2.25 * r
    cx, cy = 0.5 + v.dx, 0.56 + v.dy
    n_top = min(3, n)
    top = [(cx + (k - 1) * step, cy) for k in range(n_top)]
    bottom = [(cx + (j - 0.5) * step, cy - 1.05 * r) for j in range(n - n_top)]
    return top + bottom, r


def _rings(ax, n: int, familiar: bool, v: Variant) -> None:
    centres, r = ring_centres(n, v)
    for k, xy in enumerate(centres):
        colour = RING_COLOURS[k] if familiar else NEU_RING
        ax.add_patch(Circle(xy, r, fill=False, edgecolor=colour, linewidth=9 * v.scale, zorder=2 + k))


DRAWERS = {"traffic_light": _traffic_light, "chessboard": _chessboard, "flag": _flag, "rings": _rings}


@plt.style.context("default")  # independent of any global matplotlib settings
def render(obj_type: str, n: int, cue: str, variant: int) -> Image.Image:
    if cue not in ("familiar", "cue_removed"):
        raise ValueError(f"unknown cue: {cue}")
    v = variant_params(obj_type, n, variant)
    fig = plt.figure(figsize=(CANVAS_PX / DPI, CANVAS_PX / DPI), dpi=DPI, facecolor=v.background)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", facecolor=v.background)
    ax.axis("off")
    DRAWERS[obj_type](ax, n, cue == "familiar", v)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor=v.background)
    plt.close(fig)
    img = Image.open(buf).convert("RGB")
    return img if img.size == (CANVAS_PX, CANVAS_PX) else img.resize((CANVAS_PX, CANVAS_PX))


def condition_name(n: int, canonical: int) -> str:
    return {canonical - 1: "minus1", canonical: "canonical", canonical + 1: "plus1"}[n]


def build_synthetic_set(out_dir: str | Path) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for obj_type, (canonical, question, element) in OBJECTS.items():
        for n in (canonical - 1, canonical, canonical + 1):
            for variant in range(N_VARIANTS):
                for cue in ("familiar", "cue_removed"):
                    image_id = f"synth-{obj_type}-n{n}-v{variant}-{cue}"
                    path = out / f"{image_id}.png"
                    render(obj_type, n, cue, variant).save(path, format="PNG")
                    rows.append(
                        {
                            "image_id": image_id,
                            "obj_type": obj_type,
                            "cue": cue,
                            "n": n,
                            "canonical": canonical,
                            "condition": condition_name(n, canonical),
                            "variant": variant,
                            "question": question,
                            "element": element,
                            "file": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
    return rows


def main() -> None:
    rows = build_synthetic_set("data/synthetic")
    with open("data/synthetic/metadata.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} images written to data/synthetic")


if __name__ == "__main__":
    main()
