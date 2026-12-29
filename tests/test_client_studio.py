"""Tests for planck_lab.client_studio — file payload helpers, baseline builders
and the PoC orchestration contract (never runs on non-ready data, never
replaces the client's baseline)."""
from pathlib import Path

import pytest

from planck_lab.client_studio import (
    csv_file_upload,
    csv_text_upload,
    xlsx_file_upload,
    local_sha256,
    rfq_venue_split_baseline,
    rfq_fixed_venue_baseline,
    collateral_priority_baseline,
    risk_model_baseline,
    run_client_poc_flow,
)


def test_csv_and_xlsx_file_helpers(tmp_path: Path):
    p = tmp_path / "quotes.csv"
    p.write_text("venue,price\nA,10\n", encoding="utf-8")
    up = csv_file_upload(p)
    assert up["fileName"] == "quotes.csv" and up["format"] == "csv"
    assert len(local_sha256(p)) == 64

    xp = tmp_path / "book.xlsx"
    xp.write_bytes(b"PK\x03\x04content")
    xup = xlsx_file_upload(xp, sheet_name="S1")
    assert xup["format"] == "xlsx" and xup["sheetName"] == "S1"


def test_baseline_builders_shapes():
    assert rfq_venue_split_baseline({"A": 0.7, "B": 0.3}) == {
        "moduleId": "execution-rfq", "type": "venue-split", "weights": {"A": 0.7, "B": 0.3},
    }
    assert rfq_fixed_venue_baseline("USUAL")["venue"] == "USUAL"
    assert collateral_priority_baseline(["A2", "A1"])["accountPriority"] == ["A2", "A1"]
    rb = risk_model_baseline("Internal VaR v2", 1_000_000, 1_200_000)
    assert rb["type"] == "client-model" and rb["cvar"] == 1_200_000


class FakeClient:
    def __init__(self, ready: bool):
        self.ready = ready
        self.calls = []

    def ingest_finance_data(self, **kwargs):
        self.calls.append("ingest")
        return {
            "id": "ds-1", "version": 1, "snapshotHash": "hash123",
            "provenance": {"files": [{"fileName": "a.csv", "sha256": "f1"}]},
            "readiness": {"readyToRun": self.ready, "errors": [] if self.ready else [{"code": "MISSING_VALUE", "message": "missing price"}]},
        }

    def run_finance_base_case(self, dataset_id, scale=None):
        self.calls.append("base")
        return {"run": {"runId": "r1", "status": "completed", "isSynthetic": False}, "clientBaseline": {"available": False}, "recommendations": [{"id": "rec1"}]}

    def run_finance_what_if(self, dataset_id, scenarios):
        self.calls.append("what-if")
        return {"whatIfs": [{"id": "w1", "analysisType": "hypothetical-simulation"}], "scenarioErrors": [{"name": "bad", "error": "invalid"}], "recommendations": [{"id": "rec1"}, {"id": "rec2"}]}

    def download_finance_report(self, dataset_id, branding=None, output_path=None, scale=None):
        self.calls.append("report")
        pdf = b"%PDF-1.4 fake report"
        if output_path:
            Path(output_path).write_bytes(pdf)
        return pdf

    def get_finance_dataset(self, dataset_id):
        self.calls.append("detail")
        return {"dataset": {"id": dataset_id}}


def test_poc_flow_stops_on_not_ready_without_running_or_reporting(tmp_path: Path):
    client = FakeClient(ready=False)
    out = run_client_poc_flow(client, "execution-rfq", {}, {}, "Book", report_path=tmp_path / "r.pdf")
    assert out["readyToRun"] is False
    assert out["reportGenerated"] is False and out["reportPath"] is None
    assert out["stoppedReason"]
    assert client.calls == ["ingest"]  # never ran solvers or report on unready data
    assert not (tmp_path / "r.pdf").exists()


def test_poc_flow_end_to_end_with_what_if_and_report(tmp_path: Path):
    client = FakeClient(ready=True)
    report = tmp_path / "business-case.pdf"
    out = run_client_poc_flow(
        client, "execution-rfq", {"quotes": csv_text_upload("venue\nA\n")}, {"scenario": {"decisionTime": "2026-09-19T12:00:30Z"}},
        "Book", what_if_scenarios=[{"name": "s1", "params": {"module": "execution-rfq"}}],
        branding={"companyName": "Prospect Bank"}, report_path=report,
    )
    assert client.calls == ["ingest", "base", "what-if", "report", "detail"]
    assert out["readyToRun"] and out["reportGenerated"] and report.read_bytes().startswith(b"%PDF")
    assert out["scenarioErrors"][0]["name"] == "bad"
    assert out["sourceFiles"][0]["sha256"] == "f1"
    assert out["reportSha256"] and out["detail"]["dataset"]["id"] == "ds-1"
