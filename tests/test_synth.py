"""Synthetic labels checked on the rendered pixels, independently of the drawing code."""

import csv
import hashlib
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy import ndimage

from vlm_counting_bias import synth as S

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (o, n, cue, v)
    for o, (c, _, _) in S.OBJECTS.items()
    for n in (c - 1, c, c + 1)
    for cue in ("familiar", "cue_removed")
    for v in range(S.N_VARIANTS)
]


def _cases(obj: str) -> list[tuple]:
    return [c for c in CASES if c[0] == obj]


def _near(arr: np.ndarray, hex_colour: str, tol: int = 30) -> np.ndarray:
    rgb = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)])
    return np.all(np.abs(arr.astype(int) - rgb) <= tol, axis=-1)


def _components(mask: np.ndarray, min_area: int = 150) -> int:
    lab, k = cast("tuple[np.ndarray, int]", ndimage.label(mask))
    sizes = ndimage.sum(mask, lab, range(1, k + 1))
    return int(np.sum(sizes >= min_area))


def _runs(line: np.ndarray) -> int:
    b = np.r_[False, line, False].astype(int)
    return int(np.sum(np.diff(b) == 1))


def _background(a: np.ndarray, obj: str, n: int, v: int, tol: int = 6) -> np.ndarray:
    return _near(a, S.variant_params(obj, n, v).background, tol=tol)


@pytest.mark.parametrize("obj, n, cue, v", _cases("traffic_light"))
def test_traffic_light_lamps(obj, n, cue, v):
    a = np.asarray(S.render(obj, n, cue, v))
    if cue == "familiar":
        mask = _near(a, S.TL_RED) | _near(a, S.TL_AMBER) | _near(a, S.TL_GREEN)
    else:
        mask = _near(a, S.NEU_LAMP, tol=12)
    assert _components(mask) == n


@pytest.mark.parametrize("obj, n, cue, v", _cases("chessboard"))
def test_chessboard_rows(obj, n, cue, v):
    a = np.asarray(S.render(obj, n, cue, v))
    _, xs = np.where(~_background(a, obj, n, v))
    x = int(xs.min() + (xs.max() - xs.min()) / 16)  # middle of the first of 8 columns
    assert _runs(_near(a[:, x], S.GRID_LINE, tol=60)) - 1 == n  # n rows, n+1 lines


@pytest.mark.parametrize("obj, n, cue, v", _cases("flag"))
def test_flag_bands(obj, n, cue, v):
    a = np.asarray(S.render(obj, n, cue, v))
    palette = S.FLAG_BANDS if cue == "familiar" else S.NEU_BANDS
    _, xs = np.where(~_background(a, obj, n, v) & ~_near(a, S.POLE_COLOUR_FLAG, tol=6))
    col = a[:, int(np.median(xs))]
    labels = np.full(len(col), -1)
    for k, c in enumerate(palette):
        labels[_near(col, c, tol=20)] = k
    seq = labels[labels >= 0]
    assert 1 + int(np.sum(seq[1:] != seq[:-1])) == n


@pytest.mark.parametrize("obj, n, v", [(o, n, v) for o, n, cue, v in _cases("rings") if cue == "familiar"])
def test_rings_colours_and_identical_geometry(obj, n, v):
    fam = np.asarray(S.render(obj, n, "familiar", v))
    assert sum(int(_near(fam, c, tol=25).sum() > 300) for c in S.RING_COLOURS) == n
    neu = np.asarray(S.render(obj, n, "cue_removed", v))
    m_f, m_n = ~_background(fam, obj, n, v, tol=40), ~_background(neu, obj, n, v, tol=40)
    assert (m_f & m_n).sum() / (m_f | m_n).sum() > 0.95  # same shapes, only colours differ


def test_rendering_is_deterministic():
    a, b = S.render("rings", 5, "familiar", 2), S.render("rings", 5, "familiar", 2)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_metadata_file_matches_images():
    root = ROOT / "data" / "synthetic"
    with open(root / "metadata.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 96
    assert sum(r["cue"] == "familiar" for r in rows) == 48
    for r in rows:
        assert hashlib.sha256((root / r["file"]).read_bytes()).hexdigest() == r["sha256"]
        assert int(r["n"]) - int(r["canonical"]) in (-1, 0, 1)
