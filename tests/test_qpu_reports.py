from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from planck_lab.qpu_reports import run_finance_qpu_report, run_scaling_qpu_report


def test_finance_qpu_report_writes_labeled_csv_and_chart(tmp_path):
    runs = {
        "execution-rfq": {"L": SimpleNamespace(result={"filled": 1000, "netCost": 10000})},
        "collateral-liquidity": {"L": SimpleNamespace(result={"totalFunded": 1500, "totalCost": 1.0})},
        "risk-scenario": {"L": SimpleNamespace(result={"var": 100.0, "cvar": 120.0})},
    }
    with patch("planck_lab.qpu_reports.plt.show"), patch("planck_lab.qpu_reports.add_sandbox_footer"):
        frame = run_finance_qpu_report(runs, tmp_path)
    assert set(frame["vertical"]) == set(runs)
    assert frame["qpuExecuted"].eq(False).all()
    assert frame["isSynthetic"].eq(True).all()
    assert frame["hardwareProvider"].isna().all()
    assert (tmp_path / "qpu_emulation_finance.csv").exists()
    assert (tmp_path / "qpu_emulation_finance.png").exists()


def test_scaling_qpu_report_preserves_scale_and_execution_labels(tmp_path):
    scale = pd.DataFrame([
        {"twin": "execution-rfq", "scale": "XS", "optimized_quality": 100.0},
        {"twin": "execution-rfq", "scale": "XL", "optimized_quality": 110.0},
    ])
    with patch("planck_lab.qpu_reports.plt.show"), patch("planck_lab.qpu_reports.add_sandbox_footer"):
        frame = run_scaling_qpu_report(scale, tmp_path, seed=7)
    assert frame["scale"].tolist() == ["XS", "XL"]
    assert frame["executionMethod"].eq("qpu-emulation").all()
    assert frame["qpuExecuted"].eq(False).all()
    assert frame["seed"].tolist() == [7, 8]
    assert (tmp_path / "scaling_qpu_emulation.csv").exists()
    assert (tmp_path / "scaling_qpu_emulation.png").exists()
