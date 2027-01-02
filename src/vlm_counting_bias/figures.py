"""Report figures from ``results/summary.json`` and ``results/summary_lens.json`` (PNG)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from . import config as C

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = {
    "qwen3vl-2b": ("#257de0", "o", "Qwen3-VL-2B"),
    "qwen3vl-4b": ("#f47230", "s", "Qwen3-VL-4B"),
}
WIDTH_IN = 6.3
LINE, MARKER, RING, REF_LINE = 1.4, 4.8, 0.7, 1.1  # points
REF_DASH = (2.6, 1.6)
NAN = math.nan

STYLE: dict[Any, Any] = {  # applied only while drawing: synth.py also uses matplotlib
    "font.family": "sans-serif",
    "font.size": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "xtick.color": INK_2,
    "ytick.color": INK,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}

Interval = tuple[float, float, float]
Getter = Callable[[dict], Interval]
Row = tuple[str, Getter, float | None]  # label, value with 95% interval, pre-registered threshold


def _ci(d: dict, prefix: str) -> Interval:
    return d[f"{prefix}est"], d[f"{prefix}lo"], d[f"{prefix}hi"]


def _diff(d: dict) -> Interval:
    return d["diff"], d["diff_lo"], d["diff_hi"]


def _point_only(value: float) -> Interval:
    return value, NAN, NAN


RATES: list[Row] = [
    (
        "H1  prior vs symmetric count, among errors",
        lambda r: (r["h1"]["share"], r["h1"]["share_lo"], r["h1"]["share_hi"]),
        C.H1_SUPPORT_SHARE,
    ),
    (
        "H2  edit reported, failed images",
        lambda r: _ci(r["h2"], "det_"),
        C.H2_MIN_DETECTION,
    ),
    ("H2  false alarm, unmodified images", lambda r: _ci(r["h2"], "fa_"), C.H2_MAX_FALSE_ALARM),
    (
        "Leading question (Q3) correct, failed images",
        lambda r: _point_only(r["h2"]["q3_says_no_failed"]),
        None,
    ),
    (
        "Subject recognised, failed images",
        lambda r: _point_only(r["h2"]["recognised_failed"]),
        None,
    ),
]

DIFFS: list[Row] = [
    ("H3  subject name written in the image", lambda r: _diff(r["h3"]), None),
    ("H4  background removed", lambda r: _diff(r["h4"]["gain_bg"]), None),
    ("H4  debiasing instruction", lambda r: _diff(r["h4"]["gain_instr"]), None),
    ("H4  resolution 384 \u2192 1152 px", lambda r: _diff(r["h4"]["gain_res"]), None),
    ("H4a  background removed \u2212 instruction", lambda r: _diff(r["h4"]["h4a_bg_vs_instr"]), None),
    ("H4b  1152 px \u2212 instruction", lambda r: _diff(r["h4"]["h4b_res_vs_instr"]), None),
]


def _safe(get: Getter, r: dict) -> Interval:
    try:
        return get(r)
    except KeyError:
        return NAN, NAN, NAN


def _style(ax, xlabel: str, grid: str = "x") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)


def _ref_line(ax, x: float, y0: float, y1: float) -> None:
    ax.plot([x, x], [y0, y1], color=INK_2, linewidth=REF_LINE, dashes=REF_DASH, zorder=1)


def _point(ax, value: Interval, y: float, model: str) -> None:
    colour, marker, _ = SERIES[model]
    est, lo, hi = (100 * v for v in value)
    if math.isnan(est):
        return
    if not math.isnan(lo):
        ax.plot([lo, hi], [y, y], color=colour, linewidth=LINE, solid_capstyle="round", zorder=2)
    ax.plot(
        est,
        y,
        marker=marker,
        markersize=MARKER,
        markerfacecolor=colour,
        markeredgecolor=SURFACE,
        markeredgewidth=RING,
        zorder=3,
    )


def _forest(ax, rows: list[Row], summary: dict) -> None:
    offsets = dict(zip(summary["models"], (0.21, -0.21), strict=False))
    n = len(rows)
    for i, (_, get, threshold) in enumerate(rows):
        y = n - 1 - i
        for model, r in summary["models"].items():
            _point(ax, _safe(get, r), y + offsets[model], model)
        if threshold is not None:
            _ref_line(ax, 100 * threshold, y - 0.42, y + 0.42)
    ax.set_yticks(range(n))
    ax.set_yticklabels([label for label, _, _ in reversed(rows)])
    ax.set_ylim(-0.6, n - 0.4)


def _series_handles() -> list[Line2D]:
    style = {"markersize": MARKER, "linewidth": LINE, "markeredgecolor": SURFACE}
    return [Line2D([], [], color=c, marker=m, label=lab, **style) for c, m, lab in SERIES.values()]


def _rates_panel(ax, summary: dict, rows: list[Row] = RATES) -> None:
    _forest(ax, rows, summary)
    _style(ax, "Rate (%)")
    ax.set_xlim(-2.5, 102.5)


def _diffs_panel(ax, summary: dict, rows: list[Row] = DIFFS) -> None:
    _forest(ax, rows, summary)
    _style(ax, "Change in counting accuracy (percentage points)")
    values = [100 * v for _, get, _ in rows for r in summary["models"].values() for v in _safe(get, r)]
    span = 1.15 * max([10.0] + [abs(v) for v in values if not math.isnan(v)])
    ax.set_xlim(-span, span)
    _ref_line(ax, 0, -0.6, len(rows) - 0.4)
    size = plt.rcParams["font.size"] - 0.5
    ax.text(0, len(rows) - 0.45, " no change (0)", color=INK_2, va="bottom", fontsize=size)


def _legend_handles(threshold: bool) -> list[Line2D]:
    ref = {"color": INK_2, "linewidth": REF_LINE, "dashes": REF_DASH}
    extra = [Line2D([], [], label="pre-registered threshold", **ref)] if threshold else []
    return [*_series_handles(), *extra]


def effects_figure(summary: dict, out: Path) -> Path:
    """Every hypothesis estimate with its 95% cluster-bootstrap interval."""
    with plt.rc_context(STYLE):
        ratios = {"height_ratios": [len(RATES), len(DIFFS)], "hspace": 0.5}
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(WIDTH_IN, 3.1), gridspec_kw=ratios)
        _rates_panel(top, summary)
        _diffs_panel(bottom, summary)
        legend = {"loc": "upper left", "bbox_to_anchor": (0.0, 1.0), "ncol": 3, "frameon": False}
        fig.legend(handles=_legend_handles(threshold=True), labelcolor=INK_2, **legend)
        fig.subplots_adjust(top=0.91)
        return _save(fig, out / "fig_effects.png")


def lens_figure(curves: dict[str, pd.DataFrame], out: Path) -> Path:
    """Trace of the true count after each decoder layer (logit lens), with its 95% band."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH_IN * 0.5, 1.75))
        for model, c in curves.items():
            colour, _, label = SERIES[model]
            dash = (0, ()) if model.endswith("2b") else (0, (4, 1.5))
            ax.fill_between(
                c["depth"], 100 * c["trace_lo"], 100 * c["trace_hi"], color=colour, alpha=0.16, lw=0
            )
            ax.plot(c["depth"], 100 * c["trace"], color=colour, linewidth=LINE, linestyle=dash, label=label)
        ax.axhline(0, color=INK_2, linewidth=REF_LINE, dashes=REF_DASH, zorder=1)
        _style(ax, "Relative depth (layer / number of layers)", grid="y")
        ax.set_xlim(0, 1.0)
        ax.set_ylabel("Trace (points)")
        legend = {"ncol": 2, "frameon": False, "labelcolor": INK_2, "handlelength": 2.6}
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), **legend)
        return _save(fig, out / "fig_lens.png")


def lens_curves(tables: Path) -> dict[str, pd.DataFrame]:
    paths = sorted(tables.glob("lens_curve_*.csv"))
    return {p.stem.removeprefix("lens_curve_"): pd.read_csv(p) for p in paths}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(summary_path: str | Path, out_dir: str | Path) -> list[Path]:
    summary = json.loads(Path(summary_path).read_text())
    out = Path(out_dir)
    made = [effects_figure(summary, out)]
    curves = lens_curves(Path(summary_path).parent / "tables")
    if curves:
        made.append(lens_figure(curves, out))
    return made


def main() -> None:
    for p in make_all("results/summary.json", "results/figures"):
        print("written", p)


if __name__ == "__main__":
    main()
