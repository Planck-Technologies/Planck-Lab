from unittest.mock import MagicMock

import pytest

from planck_lab.shadow_mode import run_shadow_evaluation, validate_shadow_decision


def shadow_decision(decision_id="d1", realized=False):
    return {
        "id": decision_id,
        "mode": "shadow",
        "actualDecision": {"type": "fixed-venue"} if realized else None,
        "execution": {"qpuExecuted": False, "isSynthetic": False},
        "evidence": {
            "recommendationLabel": "SHADOW RECOMMENDATION — not executed or sent to client operations",
            "impactLabel": "ESTIMATED IMPACT — model-based comparison, not realized savings",
            "realizedOutcomes": [{"metric": "cost", "value": 10}] if realized else [],
        },
    }


def test_shadow_decision_requires_explicit_evidence_labels():
    validate_shadow_decision(shadow_decision())
    with pytest.raises(ValueError, match="non-shadow"):
        validate_shadow_decision({"mode": "recommendation"})
    bad = shadow_decision()
    bad["execution"]["qpuExecuted"] = True
    with pytest.raises(ValueError, match="classical"):
        validate_shadow_decision(bad)
    bad = shadow_decision(realized=True)
    bad["actualDecision"] = None
    with pytest.raises(ValueError, match="actual decision"):
        validate_shadow_decision(bad)


def test_shadow_orchestration_preserves_actual_and_realized_outcomes():
    client = MagicMock()
    client.production.create_shadow_stream.return_value = {"id": "stream-1", "status": "active"}
    client.production.submit_shadow_input.return_value = {
        "decision": shadow_decision(realized=True),
        "job": None,
    }
    client.production.get_shadow_results.return_value = {"decisions": [], "evaluation": {}}
    result = run_shadow_evaluation(
        client,
        module_id="execution-rfq",
        stream_name="Client OMS shadow",
        inputs=[{
            "snapshot": {"quotes": [{"venue": "real-client-venue"}]},
            "externalDecisionId": "client-order-1",
            "actualDecision": {"moduleId": "execution-rfq", "type": "fixed-venue", "venue": "real-client-venue"},
            "realizedOutcomes": [{"metric": "cost", "value": 10, "unit": "USD", "source": "OMS", "observedAt": "2026-01-01T00:00:00Z"}],
        }],
    )
    assert result["validation"]["realClientInputsSubmitted"] == 1
    assert result["validation"]["clientOperationsExecutedByPlanck"] is False
    assert result["validation"]["realizedOutcomesSupplied"] == 1
    kwargs = client.production.submit_shadow_input.call_args.kwargs
    assert kwargs["external_decision_id"] == "client-order-1"
    assert kwargs["snapshot"]["quotes"][0]["venue"] == "real-client-venue"


def test_shadow_orchestration_rejects_missing_traceability_or_fallback_input():
    client = MagicMock()
    client.production.create_shadow_stream.return_value = {"id": "stream-1"}
    with pytest.raises(ValueError, match="externalDecisionId"):
        run_shadow_evaluation(client, "execution-rfq", "s", inputs=[{"snapshot": {}}])
    with pytest.raises(ValueError, match="no real snapshot"):
        run_shadow_evaluation(client, "execution-rfq", "s", inputs=[{"externalDecisionId": "order-1"}])
    client.production.submit_shadow_input.assert_not_called()
