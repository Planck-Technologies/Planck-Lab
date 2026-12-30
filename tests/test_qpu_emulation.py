import math

import pytest

from planck_lab.qpu_emulation import emulate_finance_decision


def test_qpu_emulation_is_deterministic_normalized_and_explicitly_synthetic():
    ideal = {"filled": 1000, "netCost": 10000.0, "allocations": [{"venue": "A", "size": 1000}]}
    first = emulate_finance_decision("execution-rfq", ideal, seed=42, shots=1000)
    second = emulate_finance_decision("execution-rfq", ideal, seed=42, shots=1000)
    assert first == second
    assert first["targetStateCount"] == round(first["targetStateFrequency"] * 1000)
    assert sum(item["count"] for item in first["topOutcomes"]) <= 1000
    assert math.isclose(sum(item["frequency"] for item in first["topOutcomes"]), sum(item["count"] for item in first["topOutcomes"]) / 1000)
    assert first["executionMethod"] == "qpu-emulation"
    assert first["qpuExecuted"] is False
    assert first["isSynthetic"] is True
    assert first["hardwareProvider"] is None
    assert "no physical QPU" in first["evidenceLabel"]
    assert first["noiseModel"] == {"depolarizingProbability": 0.01, "readoutErrorProbability": 0.02}


def test_qpu_emulation_zero_noise_reproduces_target_and_validates_inputs():
    result = emulate_finance_decision(
        "risk-scenario", {"var": 123.0}, shots=100,
        depolarizing_probability=0, readout_error_probability=0,
    )
    assert result["targetStateFrequency"] == 1.0
    with pytest.raises(ValueError, match="shots"):
        emulate_finance_decision("risk-scenario", {"var": 1.0}, shots=1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        emulate_finance_decision("risk-scenario", {"var": 1.0}, shots=100, readout_error_probability=2)
    with pytest.raises(ValueError, match="Unsupported"):
        emulate_finance_decision("logistics", {"var": 1.0})
