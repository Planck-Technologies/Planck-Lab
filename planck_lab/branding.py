"""Planck brand export helpers for the Lab notebooks.

Every notebook's FINAL summary figure goes through here so all exports share
the same visual identity: Planck palette (#FFFAEC background, #578E7E primary,
#3D3D3D ink) and serif type. Measured/synthetic provenance labels are part of
the footer — a branded figure must never look more authoritative than the
numbers behind it.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PLANCK_BG = "#FFFAEC"
PLANCK_PRIMARY = "#578E7E"
PLANCK_INK = "#3D3D3D"

_BRAND_RC = {
    "figure.facecolor": PLANCK_BG,
    "axes.facecolor": PLANCK_BG,
    "axes.edgecolor": PLANCK_INK,
    "axes.labelcolor": PLANCK_INK,
    "text.color": PLANCK_INK,
    "xtick.color": PLANCK_INK,
    "ytick.color": PLANCK_INK,
    "font.family": "serif",
    "savefig.facecolor": PLANCK_BG,
}


def apply_planck_branding() -> None:
    """Set the matplotlib style to the Planck identity (idempotent)."""
    plt.rcParams.update(_BRAND_RC)


def save_branded(fig: plt.Figure, path: Path, footer: str, dpi: int = 140) -> Path:
    """Stamp the branded footer (provenance label included) and save."""
    fig.text(
        0.99, 0.01, footer,
        ha="right", va="bottom", fontsize=7, style="italic", color=PLANCK_INK, alpha=0.75,
    )
    fig.savefig(path, dpi=dpi, facecolor=PLANCK_BG)
    return path


def one_row_summary(baseline_name: str, baseline: float, planck: float,
                    delta: float, delta_unit: str) -> pd.DataFrame:
    """The standard one-row "baseline -> Planck -> delta" table — mirrors the
    platform's comparison-block contract ({baseline_name, baseline_result,
    planck_result, delta, delta_unit}) so every vertical reports identically.
    """
    return pd.DataFrame([{
        "baseline_name": baseline_name,
        "baseline_result": round(float(baseline), 4),
        "planck_result": round(float(planck), 4),
        "delta": round(float(delta), 4),
        "delta_unit": delta_unit,
    }])
