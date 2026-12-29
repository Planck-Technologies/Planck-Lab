"""
Client PoC orchestration helpers for Planck's P1 Decision Studio API.

Bridges local CSV / .xlsx client files and `planck_sdk.PlanckUser` methods:
  ingest (versioned, validated) -> classical base run + client baseline
  -> hypothetical what-if scenarios -> branded commercial PDF report.

Evidence contract: never substitutes synthetic or imputed data. If a dataset
is not `readyToRun`, this helper stops after ingestion and returns the
readiness issues without running solvers or generating a business-case PDF.
"""
from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from planck_sdk.studio import csv_table as _csv_table, xlsx_table as _xlsx_table
from planck_lab.client_config import call_with_retry as _retry


def csv_text_upload(text: str, file_name: str = "upload.csv") -> Dict[str, Any]:
    return _csv_table(text, file_name)


def csv_file_upload(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    # utf-8-sig strips UTF-8 BOM when present so header names never carry BOM chars.
    return _csv_table(p.read_text(encoding="utf-8-sig"), p.name)


def xlsx_file_upload(path: str | Path, sheet_name: Optional[str] = None) -> Dict[str, Any]:
    return _xlsx_table(Path(path), sheet_name=sheet_name)


def local_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── Client baseline config builders (match server ClientBaselineConfig union) ──

def rfq_venue_split_baseline(weights: Dict[str, float], label: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"moduleId": "execution-rfq", "type": "venue-split", "weights": dict(weights)}
    if label:
        out["label"] = label
    return out


def rfq_fixed_venue_baseline(venue: str, label: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"moduleId": "execution-rfq", "type": "fixed-venue", "venue": venue}
    if label:
        out["label"] = label
    return out


def collateral_priority_baseline(account_priority: List[str], label: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"moduleId": "collateral-liquidity", "type": "priority-order", "accountPriority": list(account_priority)}
    if label:
        out["label"] = label
    return out


def risk_model_baseline(model_name: str, var: float, cvar: Optional[float] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"moduleId": "risk-scenario", "type": "client-model", "modelName": model_name, "var": var}
    if cvar is not None:
        out["cvar"] = cvar
    return out


def run_client_poc_flow(
    client: Any,
    module_id: str,
    uploads: Dict[str, Dict[str, Any]],
    mapping_input: Dict[str, Any],
    name: str,
    what_if_scenarios: Optional[List[Dict[str, Any]]] = None,
    branding: Optional[Dict[str, Any]] = None,
    report_path: Optional[str | Path] = None,
    parent_dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the end-to-end client PoC flow against a Planck QSaaS server.

    Returns a summary dict with explicit evidence labels:
      - readyToRun False -> stops before base run / report; returns readiness errors.
      - what-if results are only returned from the platform's `whatIfs` payloads
        (each labeled `hypothetical-simulation` by the server); any rejected
        scenario inputs are surfaced in `scenarioErrors`.
    """
    dataset = _retry(client.ingest_finance_data,
        module_id=module_id,
        uploads=uploads,
        input=mapping_input,
        name=name,
        parent_dataset_id=parent_dataset_id,
    )
    readiness = dataset.get("readiness", {})
    prov = dataset.get("provenance", {})
    summary: Dict[str, Any] = {
        "moduleId": module_id,
        "datasetId": dataset.get("id"),
        "version": dataset.get("version"),
        "readyToRun": bool(readiness.get("readyToRun")),
        "snapshotHash": dataset.get("snapshotHash"),
        "sourceFiles": prov.get("files", []),
        "readinessErrors": readiness.get("errors", []),
        "reportGenerated": False,
        "reportPath": None,
        "whatIfs": [],
        "scenarioErrors": [],
    }
    if not summary["readyToRun"]:
        summary["stoppedReason"] = "Dataset not ready to run — solvers not executed and no synthetic/imputed fallback generated."
        return summary

    base = _retry(client.run_finance_base_case, dataset["id"], scale=mapping_input.get("scale"))
    summary["baseRun"] = base.get("run")
    summary["clientBaseline"] = base.get("clientBaseline")
    summary["recommendations"] = base.get("recommendations", [])

    if what_if_scenarios:
        wf = _retry(client.run_finance_what_if, dataset["id"], what_if_scenarios)
        summary["whatIfs"] = wf.get("whatIfs", [])
        summary["scenarioErrors"] = wf.get("scenarioErrors", [])
        summary["recommendations"] = wf.get("recommendations", summary["recommendations"])

    if report_path is not None:
        pdf_bytes = _retry(client.download_finance_report,
            dataset["id"],
            branding=branding,
            output_path=str(report_path),
            scale=mapping_input.get("scale"),
        )
        summary["reportGenerated"] = True
        summary["reportPath"] = str(report_path)
        summary["reportBytes"] = len(pdf_bytes)
        summary["reportSha256"] = hashlib.sha256(pdf_bytes).hexdigest()

    summary["detail"] = _retry(client.get_finance_dataset, dataset["id"])
    return summary
