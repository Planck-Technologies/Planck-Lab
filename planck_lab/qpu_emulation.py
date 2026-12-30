"""Deterministic, explicitly synthetic QPU-style measurement emulation.

This is a hardware-shaped demonstration of sampling, depolarizing noise and
readout error over a target decision produced by the classical finance solver.
It does not optimize with a QPU and must never be presented as IBM/QPU hardware
execution or as measured quantum performance.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import numpy as np

QPU_EMULATION_LABEL = "QPU EMULATION — synthetic hardware-style measurement; no physical QPU or provider"
QPU_EMULATION_DISCLAIMER = (
    "Target decisions come from Planck's classical solver. The local QPU emulator only samples "
    "their hashed bitstrings with declared depolarizing and readout noise. qpuExecuted=false; "
    "this is not quantum-inspired annealing and not hardware evidence."
)


def _decision_bitstring(module_id: str, ideal_result: Dict[str, Any]) -> tuple[str, str]:
    canonical = json.dumps({"moduleId": module_id, "result": ideal_result}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, f"{int(digest[:16], 16):064b}"


def emulate_finance_decision(
    module_id: str,
    ideal_result: Dict[str, Any],
    seed: int = 42,
    shots: int = 4096,
    depolarizing_probability: float = 0.01,
    readout_error_probability: float = 0.02,
) -> Dict[str, Any]:
    """Sample one 64-bit decision fingerprint with declared synthetic noise."""
    if module_id not in {"risk-scenario", "collateral-liquidity", "execution-rfq"}:
        raise ValueError(f"Unsupported finance module for QPU emulation: {module_id}")
    if not isinstance(ideal_result, dict):
        raise ValueError("ideal_result must be the classical result dictionary used as emulation target.")
    if not 100 <= shots <= 1_000_000:
        raise ValueError("shots must be between 100 and 1,000,000.")
    for name, probability in [("depolarizing_probability", depolarizing_probability), ("readout_error_probability", readout_error_probability)]:
        if not 0 <= probability <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
    decision_hash, target_bitstring = _decision_bitstring(module_id, ideal_result)
    target = np.array([int(bit) for bit in target_bitstring], dtype=np.int8)
    rng = np.random.default_rng(seed)
    ideal = np.repeat(target[None, :], shots, axis=0)
    depolarized = rng.random(ideal.shape) < depolarizing_probability
    readout_errors = rng.random(ideal.shape) < readout_error_probability
    measured = np.logical_xor(np.logical_xor(ideal, depolarized), readout_errors).astype(np.int8)
    packed = np.packbits(measured, axis=1)
    distribution: Dict[str, int] = {}
    for row in packed:
        bitstring = "".join(str(int(bit)) for byte in row for bit in np.unpackbits(np.uint8(byte)))
        distribution[bitstring] = distribution.get(bitstring, 0) + 1
    target_count = distribution.get(target_bitstring, 0)
    top = sorted(distribution.items(), key=lambda item: (-item[1], item[0]))[:8]
    return {
        "moduleId": module_id,
        "decisionHashSha256": decision_hash,
        "targetBitstring": target_bitstring,
        "targetStateCount": target_count,
        "targetStateFrequency": target_count / shots,
        "topOutcomes": [{"bitstring": bits, "count": count, "frequency": count / shots} for bits, count in top],
        "shots": shots,
        "seed": seed,
        "noiseModel": {
            "depolarizingProbability": depolarizing_probability,
            "readoutErrorProbability": readout_error_probability,
        },
        "idealDecisionSource": "Planck classical result used only as the target for synthetic QPU-style measurement",
        "executionMethod": "qpu-emulation",
        "qpuExecuted": False,
        "isSynthetic": True,
        "hardwareProvider": None,
        "evidenceLabel": QPU_EMULATION_LABEL,
        "disclaimer": QPU_EMULATION_DISCLAIMER,
    }
