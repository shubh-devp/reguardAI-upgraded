"""Orchestrator safety behaviour, with every model and database call faked.

The two things being locked down here are: an audit never runs on made-up
evidence, and remediation is blocked unless the verifier is both positive and
confident.
"""

import pytest
from types import SimpleNamespace

from src.agents import orchestrator as orchestrator_module
from src.agents.orchestrator import ReguardOrchestrator
from src.agents.retest import ReTestAgent
from src.retrieval.health import RetrieverUnavailable


def attack():
    return {
        "surface": "disclosure",
        "title": "Disclosure",
        "severity": "High",
        "attack_scenario": "scenario",
    }


class FakeClassifier:
    def predict_risk(self, clause_text):
        return {"risk_score": 0.9, "requires_red_teaming": True}


class LowRiskClassifier:
    """Scores a clause as safe, to prove the pipeline still runs."""

    def predict_risk(self, clause_text):
        return {"risk_score": 0.02, "requires_red_teaming": False}


class FakeAuditor:
    def __init__(self, retriever, result):
        self.retriever = retriever
        self.result = result

    def audit_clause(self, clause_text, attack):
        return self.result


class FakeRetest:
    def evaluate_patch(self, original_clause, patched_clause, attacks):
        return {
            "asr_before": 0.5,
            "asr_after": 0.0,
            "retest_passed": True,
            "verdict": "fully_mitigated",
        }


def build_orchestrator(monkeypatch, auditor, verification=None, classifier=None):
    calls = {"attacks": 0, "verify": 0, "remediate": 0}

    orchestrator = object.__new__(ReguardOrchestrator)
    orchestrator.classifier = classifier or FakeClassifier()
    orchestrator.auditor = auditor
    orchestrator.retest_agent = FakeRetest()

    monkeypatch.setattr(orchestrator_module, "insert_policy", lambda name, text: 11)
    monkeypatch.setattr(orchestrator_module, "insert_clause", lambda **kwargs: 22)
    monkeypatch.setattr(orchestrator_module, "insert_audit_finding", lambda **kwargs: 33)
    monkeypatch.setattr(orchestrator_module, "insert_remediation_result", lambda **kwargs: 44)

    def fake_attacks(clause_text):
        calls["attacks"] += 1
        return [attack()], {"consensus": "unanimous_vulnerable"}

    monkeypatch.setattr(orchestrator_module, "generate_adversarial_attacks", fake_attacks)
    monkeypatch.setattr(orchestrator_module, "select_primary", lambda attacks: attacks[0])

    def fake_verify(clause, audit, passage):
        calls["verify"] += 1
        if verification is not None:
            return verification
        return {"is_supported": True, "confidence_score": 0.9, "verification_rationale": "ok"}

    monkeypatch.setattr(orchestrator_module, "verify_evidence", fake_verify)

    def fake_remediate(clause, audit):
        calls["remediate"] += 1
        return {"patched_clause_text": "patched", "status": "patched_ok"}

    monkeypatch.setattr(orchestrator_module, "remediate_clause", fake_remediate)

    return orchestrator, calls


def found_audit(**overrides):
    result = {
        "violation_confirmed": True,
        "severity": "High",
        "explanation": "the clause breaches the directions",
        "cited": "P1",
        "citation_valid": True,
        "matched_rbi_passage_id": "RBI-DL-0004",
        "retrieved_passage": "some RBI passage",
        "evidence": {"currency": {"superseded": False, "status_inactive": False}},
        "error": False,
    }
    result.update(overrides)
    return result


def test_retest_reuses_the_auditor_it_is_given():
    """Two auditors would load the retrieval index twice."""
    auditor = SimpleNamespace()
    assert ReTestAgent(auditor).auditor is auditor


def test_a_missing_retriever_stops_the_audit_before_any_attack(monkeypatch):
    auditor = FakeAuditor(retriever=None, result=found_audit())
    orchestrator, calls = build_orchestrator(monkeypatch, auditor)

    with pytest.raises(RetrieverUnavailable):
        orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert calls["attacks"] == 0


def test_no_evidence_skips_the_verifier_and_the_remediator(monkeypatch):
    no_evidence = {
        "status": "no_evidence",
        "violation_confirmed": False,
        "evidence": {"status": "no_evidence", "passage_text": None},
        "error": False,
    }
    auditor = FakeAuditor(retriever=object(), result=no_evidence)
    orchestrator, calls = build_orchestrator(monkeypatch, auditor)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "no_evidence"
    assert calls["verify"] == 0
    assert calls["remediate"] == 0


def test_a_supported_finding_with_high_confidence_is_remediated(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    orchestrator, calls = build_orchestrator(monkeypatch, auditor)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "remediated"
    assert calls["remediate"] == 1


def test_a_violation_with_an_invalid_citation_skips_the_verifier(monkeypatch):
    """No usable citation means no verifier call and no remediation."""
    auditor = FakeAuditor(retriever=object(), result=found_audit(citation_valid=False, cited="P7"))
    orchestrator, calls = build_orchestrator(monkeypatch, auditor)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "flagged_unverified"
    assert calls["verify"] == 0
    assert calls["remediate"] == 0


def test_a_violation_with_a_missing_citation_valid_key_is_unverified(monkeypatch):
    """A missing key must fail closed, not be read as 'no problem here'."""
    audit = found_audit()
    del audit["citation_valid"]
    auditor = FakeAuditor(retriever=object(), result=audit)
    orchestrator, calls = build_orchestrator(monkeypatch, auditor)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "flagged_unverified"
    assert calls["verify"] == 0


def test_low_confidence_blocks_remediation(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    verification = {"is_supported": True, "confidence_score": 0.49, "verification_rationale": "unclear"}
    orchestrator, calls = build_orchestrator(monkeypatch, auditor, verification=verification)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "low_confidence"
    assert calls["remediate"] == 0
    assert result["remediation"]["remediation_rationale"] == (
        "Remediation skipped: verifier confidence below 0.5."
    )


def test_a_missing_confidence_is_treated_as_low(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    verification = {"is_supported": True, "verification_rationale": "no score given"}
    orchestrator, calls = build_orchestrator(monkeypatch, auditor, verification=verification)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "low_confidence"
    assert calls["remediate"] == 0


def test_an_unsupported_finding_is_flagged_not_remediated(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    verification = {"is_supported": False, "confidence_score": 0.9, "verification_rationale": "no"}
    orchestrator, calls = build_orchestrator(monkeypatch, auditor, verification=verification)

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "flagged_unverified"
    assert calls["remediate"] == 0


def test_a_low_risk_clause_is_still_fully_audited(monkeypatch):
    """The triage score is advisory, so a low score must not skip the pipeline."""
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    orchestrator, calls = build_orchestrator(monkeypatch, auditor, classifier=LowRiskClassifier())

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["status"] == "remediated"
    assert calls["attacks"] == 1
    assert calls["verify"] == 1
    assert calls["remediate"] == 1


def test_every_result_marks_the_score_as_advisory(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    orchestrator, _ = build_orchestrator(monkeypatch, auditor, classifier=LowRiskClassifier())

    result = orchestrator.run("policy.txt", "full text", "a clause long enough to audit")

    assert result["advisory"] is True
    assert result["note"] == "experimental triage score; does not skip any clause"


def build_detect_orchestrator(monkeypatch, auditor, attacks=None, verification=None):
    calls = {"insert": 0, "verify": 0}

    orchestrator = object.__new__(ReguardOrchestrator)
    orchestrator.classifier = FakeClassifier()
    orchestrator.auditor = auditor
    orchestrator.retest_agent = FakeRetest()

    def fail_insert(*args, **kwargs):
        calls["insert"] += 1
        raise AssertionError("detect must not write to the database")

    monkeypatch.setattr(orchestrator_module, "insert_policy", fail_insert)
    monkeypatch.setattr(orchestrator_module, "insert_clause", fail_insert)
    monkeypatch.setattr(orchestrator_module, "insert_audit_finding", fail_insert)
    monkeypatch.setattr(orchestrator_module, "insert_remediation_result", fail_insert)

    generated = [attack()] if attacks is None else attacks
    monkeypatch.setattr(
        orchestrator_module, "generate_adversarial_attacks",
        lambda clause_text: (generated, {"consensus": "unanimous_vulnerable"}),
    )
    monkeypatch.setattr(orchestrator_module, "select_primary", lambda a: a[0] if a else None)

    def fake_verify(clause, audit, passage):
        calls["verify"] += 1
        if verification is not None:
            return verification
        return {"is_supported": True, "confidence_score": 0.9, "verification_rationale": "ok"}

    monkeypatch.setattr(orchestrator_module, "verify_evidence", fake_verify)
    return orchestrator, calls


def test_detect_is_positive_for_a_confirmed_supported_finding(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "positive"
    assert result["llm_calls"] == 6
    assert calls["insert"] == 0


def test_detect_is_negative_when_no_surface_flags_a_vulnerability(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor, attacks=[])

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "negative"
    assert result["audit"] is None
    assert result["llm_calls"] == 4
    assert calls["insert"] == 0


def test_detect_is_negative_when_the_auditor_confirms_no_violation(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit(violation_confirmed=False))
    orchestrator, _ = build_detect_orchestrator(monkeypatch, auditor)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "negative"
    assert result["llm_calls"] == 5


def test_detect_abstains_when_no_evidence_was_retrieved(monkeypatch):
    no_evidence = {
        "status": "no_evidence",
        "violation_confirmed": False,
        "evidence": {"status": "no_evidence"},
        "error": False,
    }
    auditor = FakeAuditor(retriever=object(), result=no_evidence)
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "abstain"
    assert result["llm_calls"] == 5
    assert calls["verify"] == 0


def test_detect_abstains_on_an_invalid_citation(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit(citation_valid=False, cited="P7"))
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "abstain"
    assert calls["verify"] == 0


def test_detect_abstains_when_the_verifier_rejects_the_claim(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    verification = {"is_supported": False, "confidence_score": 0.9, "verification_rationale": "no"}
    orchestrator, _ = build_detect_orchestrator(monkeypatch, auditor, verification=verification)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "abstain"
    assert result["llm_calls"] == 6


def test_detect_abstains_on_low_confidence(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit())
    verification = {"is_supported": True, "confidence_score": 0.2, "verification_rationale": "unsure"}
    orchestrator, _ = build_detect_orchestrator(monkeypatch, auditor, verification=verification)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "abstain"


def test_detect_abstains_on_an_auditor_error(monkeypatch):
    auditor = FakeAuditor(retriever=object(), result=found_audit(violation_confirmed=False, error=True))
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor)

    result = orchestrator.detect("a clause long enough to audit")

    assert result["outcome"] == "abstain"
    assert calls["insert"] == 0


def test_detect_raises_when_the_retriever_is_missing(monkeypatch):
    auditor = FakeAuditor(retriever=None, result=found_audit())
    orchestrator, calls = build_detect_orchestrator(monkeypatch, auditor)

    with pytest.raises(RetrieverUnavailable):
        orchestrator.detect("a clause long enough to audit")

    assert calls["insert"] == 0
