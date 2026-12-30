"""P2 Shadow Mode orchestration using real client-supplied operational inputs.

The caller owns delivery of each real input and actual decision. This helper
never creates fallback inputs, executes an OMS/treasury/risk operation, or
labels estimated impact as realized savings.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional


def validate_shadow_decision(decision: Dict[str, Any]) -> None:
    """Fail if the API response loses Shadow Mode's evidence guarantees."""
    if decision.get("mode") != "shadow":
        raise ValueError("Shadow evaluation returned a non-shadow decision.")
    execution = decision.get("execution", {})
    evidence = decision.get("evidence", {})
    if execution.get("qpuExecuted") is not False or execution.get("isSynthetic") is not False:
        raise ValueError("Shadow decision lacks explicit classical, non-synthetic execution labels.")
    if "not executed" not in evidence.get("recommendationLabel", ""):
        raise ValueError("Shadow recommendation is not labeled as non-executing.")
    if "ESTIMATED IMPACT" not in evidence.get("impactLabel", ""):
        raise ValueError("Estimated impact label is missing.")
    if evidence.get("realizedOutcomes") and not decision.get("actualDecision"):
        raise ValueError("Realized outcomes must be attached to a client actual decision.")


def run_shadow_evaluation(
    client: Any,
    module_id: str,
    stream_name: str,
    inputs: Iterable[Dict[str, Any]],
    dataset_id: Optional[str] = None,
    schedule: Optional[Dict[str, Any]] = None,
    evaluation_period: Optional[Dict[str, str]] = None,
    close_stream: bool = False,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a sequence of real inputs through Shadow Mode and collect evidence.

    Each input may contain `snapshot`, `scenario`, `externalDecisionId`,
    `actualDecision` and `realizedOutcomes`. `datasetId` can replace snapshots
    for large/versioned client datasets. No input records are generated here.
    """
    stream = client.production.create_shadow_stream(
        module_id=module_id,
        name=stream_name,
        dataset_id=dataset_id,
        schedule=schedule or {"kind": "manual"},
        evaluation_period=evaluation_period,
        tenant_id=tenant_id,
    )
    decisions: List[Dict[str, Any]] = []
    for index, item in enumerate(inputs):
        external_id = item.get("externalDecisionId")
        if not external_id:
            raise ValueError(f"Shadow input {index} requires an externalDecisionId for traceability and deduplication.")
        if not dataset_id and item.get("snapshot") is None:
            raise ValueError(f"Shadow input {index} has no real snapshot or datasetId.")
        submitted = client.production.submit_shadow_input(
            stream_id=stream["id"],
            dataset_id=dataset_id,
            snapshot=item.get("snapshot"),
            scenario=item.get("scenario"),
            external_decision_id=external_id,
            actual_decision=item.get("actualDecision"),
            realized_outcomes=item.get("realizedOutcomes"),
            async_job=True,
            idempotency_key=f"lab-{stream['id']}-{external_id}",
            tenant_id=tenant_id,
        )
        if submitted.get("job"):
            completed = client.production.wait_for_job(submitted["job"]["id"], tenant_id=tenant_id)
            matches = [d for d in completed.get("decisions", []) if d["id"] == submitted["decision"]["id"]]
            decision = matches[0] if matches else client.production.get_decision(submitted["decision"]["id"], tenant_id=tenant_id)
        else:
            decision = submitted["decision"]
        validate_shadow_decision(decision)
        decisions.append(decision)

    result = {
        "stream": stream,
        "decisions": decisions,
        "evaluation": client.production.get_shadow_results(stream["id"], tenant_id=tenant_id),
        "validation": {
            "realClientInputsSubmitted": len(decisions),
            "shadowLabelsVerified": True,
            "clientOperationsExecutedByPlanck": False,
            "realizedOutcomesSupplied": sum(bool(d.get("evidence", {}).get("realizedOutcomes")) for d in decisions),
            "estimatedImpactIsRealizedSavings": False,
        },
    }
    if close_stream:
        result["stream"] = client.production.close_shadow_stream(stream["id"], tenant_id=tenant_id)
    return result
