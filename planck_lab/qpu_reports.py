"""Notebook-facing QPU emulation reports with explicit synthetic evidence labels."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd

from .feeds import add_sandbox_footer
from .qpu_emulation import QPU_EMULATION_DISCLAIMER, QPU_EMULATION_LABEL, emulate_finance_decision


def _row(vertical: str, scale: str, emulated: Dict[str, Any], elapsed_ms: float) -> Dict[str, Any]:
    return {
        "vertical": vertical,
        "scale": scale,
        "decisionHashSha256": emulated["decisionHashSha256"],
        "targetStateCount": emulated["targetStateCount"],
        "targetStateFrequency": emulated["targetStateFrequency"],
        "shots": emulated["shots"],
        "seed": emulated["seed"],
        "depolarizingProbability": emulated["noiseModel"]["depolarizingProbability"],
        "readoutErrorProbability": emulated["noiseModel"]["readoutErrorProbability"],
        "emulationMs": elapsed_ms,
        "executionMethod": emulated["executionMethod"],
        "qpuExecuted": emulated["qpuExecuted"],
        "isSynthetic": emulated["isSynthetic"],
        "hardwareProvider": emulated["hardwareProvider"],
        "idealDecisionSource": emulated["idealDecisionSource"],
        "evidenceLabel": emulated["evidenceLabel"],
    }


def run_finance_qpu_report(runs_by_vertical: Dict[str, Dict[str, Any]], results_dir: Path) -> pd.DataFrame:
    rows = []
    for vertical, runs in runs_by_vertical.items():
        started = time.perf_counter()
        emulated = emulate_finance_decision(vertical, runs["L"].result, seed=42, shots=4096)
        elapsed_ms = (time.perf_counter() - started) * 1000
        rows.append(_row(vertical, "L", emulated, elapsed_ms))
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "qpu_emulation_finance.csv", index=False)
    print(QPU_EMULATION_LABEL)
    print(QPU_EMULATION_DISCLAIMER)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(frame["vertical"], frame["targetStateFrequency"], color="#578E7E")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Target-state measurement frequency")
    ax.set_title("QPU emulation — synthetic measurement, not hardware execution")
    ax.grid(alpha=0.3, axis="y")
    add_sandbox_footer(fig)
    fig.tight_layout()
    fig.savefig(results_dir / "qpu_emulation_finance.png", dpi=140)
    plt.show()
    return frame


def run_scaling_qpu_report(scale_frame: pd.DataFrame, results_dir: Path, seed: int) -> pd.DataFrame:
    rows = []
    for index, row in scale_frame.iterrows():
        started = time.perf_counter()
        emulated = emulate_finance_decision(
            row["twin"], {"optimizedValue": float(row["optimized_quality"])}, seed=seed + index, shots=2048,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        rows.append(_row(row["twin"], row["scale"], emulated, elapsed_ms))
    frame = pd.DataFrame(rows).rename(columns={"vertical": "twin"})
    frame.to_csv(results_dir / "scaling_qpu_emulation.csv", index=False)
    print(QPU_EMULATION_LABEL)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, twin in zip(axes, ("risk-scenario", "collateral-liquidity", "execution-rfq")):
        subset = frame[frame.twin == twin]
        ax.bar(subset["scale"], subset["targetStateFrequency"], color="#578E7E")
        ax.set_ylim(0, 1)
        ax.set_title(twin, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("QPU emulation — target-state frequency by scale (synthetic, qpuExecuted=false)")
    add_sandbox_footer(fig)
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(results_dir / "scaling_qpu_emulation.png", dpi=140)
    plt.show()
    return frame
