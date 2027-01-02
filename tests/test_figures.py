"""Figures render from a full (simulated) summary."""

import numpy as np
import pandas as pd

from vlm_counting_bias.figures import effects_figure, lens_figure


def test_figures_render(sim_run, tmp_path):
    image = effects_figure(sim_run["summary"], tmp_path)
    assert image.name == "fig_effects.png"
    assert image.stat().st_size > 5_000


def test_figures_tolerate_missing_parts(sim_run, tmp_path):
    summary = {"models": {m: dict(r, h4={}) for m, r in sim_run["summary"]["models"].items()}}
    assert effects_figure(summary, tmp_path).exists()


def test_lens_figure_renders(tmp_path):
    def curve(n_layers: int) -> pd.DataFrame:
        depth = np.arange(1, n_layers + 1) / n_layers
        trace = 0.1 * np.sin(3 * depth)
        band = {"trace_lo": trace - 0.08, "trace_hi": trace + 0.08}
        return pd.DataFrame({"depth": depth, "trace": trace, **band})

    image = lens_figure({"qwen3vl-2b": curve(28), "qwen3vl-4b": curve(36)}, tmp_path)
    assert image.stat().st_size > 5_000
