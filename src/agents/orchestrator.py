import logging

from src.models.risk_classifier import PolicyRiskClassifier
from src.agents.challenger import SURFACES, generate_adversarial_attacks, select_primary
from src.agents.auditor import RegulatoryAuditor
from src.agents.verifier import verify_evidence
from src.agents.remediator import remediate_clause
from src.agents.retest import ReTestAgent
from src.agents.llm import as_bool
from src.retrieval import temporal
from src.retrieval.health import RetrieverUnavailable
from src.database.sql_manager import (
    init_db,
    insert_policy,
    insert_clause,
    insert_audit_finding,
    insert_remediation_result
)

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.5


def _asr_value(value):
    """ASR is stored as a number, or NULL when it was never measured."""
    return None if value is None else float(value)


def _confidence_is_low(value):
    """A missing or non-numeric confidence counts as low, so it is not trusted."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return True
    return value < CONFIDENCE_THRESHOLD


def _detect_result(outcome, attack, attacks, red_team, audit, verification, llm_calls):
    """The shape detect() returns; the evaluation only reads these keys."""
    return {
        "outcome": outcome,
        "attack": attack,
        "attacks": attacks,
        "red_team": red_team,
        "audit": audit,
        "verification": verification,
        "llm_calls": llm_calls,
    }


class ReguardOrchestrator:
    def __init__(self):
        init_db()
        self.classifier = PolicyRiskClassifier()
        self.auditor = RegulatoryAuditor()
        self.retest_agent = ReTestAgent(self.auditor)

    def run(self, policy_name: str, full_text: str, clause_text: str) -> dict:
        if self.auditor.retriever is None:
            raise RetrieverUnavailable("The retrieval index is not available.")

        policy_id = insert_policy(policy_name, full_text)
        
        # ML / NLP Risk Triage
        risk = self.classifier.predict_risk(clause_text)
        clause_id = insert_clause(
            policy_id=policy_id,
            clause_text=clause_text,
            actor=None,
            action=None,
            limit_val=None,
            condition=None,
            risk_score=risk["risk_score"]
        )

        # The triage score is advisory now: every clause goes through the pipeline.

        # Red team: one adversarial agent per compliance surface, run in parallel
        attacks, red_team = generate_adversarial_attacks(clause_text)
        attack = select_primary(attacks)

        if attack is None:
            logger.info("No surface flagged a vulnerability for clause %r", clause_text[:60])
            return {
                "status": "no_vulnerability_detected",
                "advisory": True,
                "note": "experimental triage score; does not skip any clause",
                "policy_id": policy_id,
                "clause_id": clause_id,
                "risk": risk,
                "evidence": {},
                "attack": None,
                "attacks": attacks,
                "red_team": red_team,
            }


        audit = self.auditor.audit_clause(clause_text, attack)

        if audit.get("status") == "no_evidence":
            logger.warning("No evidence retrieved for clause %r", clause_text[:60])
            return {
                "status": "no_evidence",
                "advisory": True,
                "note": "experimental triage score; does not skip any clause",
                "policy_id": policy_id,
                "clause_id": clause_id,
                "risk": risk,
                "attack": attack,
                "attacks": attacks,
                "red_team": red_team,
                "audit": audit,
            }

        if as_bool(audit.get("violation_confirmed", False)) and audit.get("citation_valid") is not True:
            # A violation with no usable citation cannot be verified, so there is
            # no point spending a verifier call on it.
            logger.warning("Auditor cited no usable passage for clause %r", clause_text[:60])
            return {
                "status": "flagged_unverified",
                "advisory": True,
                "note": "experimental triage score; does not skip any clause",
                "policy_id": policy_id,
                "clause_id": clause_id,
                "risk": risk,
                "attack": attack,
                "attacks": attacks,
                "red_team": red_team,
                "audit": audit,
                "verification": None,
                "remediation": {
                    "patched_clause_text": clause_text,
                    "remediation_rationale": "Remediation skipped due to unverified evidence passage (failed closed).",
                    "asr_before": None,
                    "asr_after": None,
                    "agent_status": None,
                    "status": "flagged_unverified",
                },
            }

        retrieved_passage = audit.get("retrieved_passage") or audit.get("explanation", "RBI regulatory context.")

        # Evidence Verifier Agent (Fail-Closed: default to False)
        verification = verify_evidence(clause_text, audit, retrieved_passage)
        is_supported = as_bool(verification.get("is_supported", False))
        confidence = verification.get("confidence_score")
        evidence = audit.get("evidence") or {}
        currency = evidence.get("currency") or {}

        if not temporal.reliance_safe(currency):
            logger.warning(
                "Retrieved evidence is not safe to rely on (%s); failing closed",
                "; ".join(currency.get("warnings") or ["superseded"]),
            )
            is_supported = False

        if _confidence_is_low(confidence):
            logger.warning(
                "Verifier confidence %r is below the %s threshold for clause %r",
                confidence, CONFIDENCE_THRESHOLD, clause_text[:60],
            )

        finding_id = insert_audit_finding(
            policy_id=policy_id,
            clause_id=clause_id,
            attack_scenario=attack.get("attack_scenario", ""),
            matched_rbi_passage_id=str(audit.get("matched_rbi_passage_id", "")),
            violation_detected=as_bool(audit.get("violation_confirmed", False)) and is_supported,
            explanation=f"{audit.get('explanation', '')} [Verification: {verification.get('verification_rationale', '')}]",
            severity=audit.get("severity", "Medium"),
            evidence=evidence,
        )


        if is_supported and _confidence_is_low(confidence):
            remediation = {
                "patched_clause_text": clause_text,
                "remediation_rationale": "Remediation skipped: verifier confidence below 0.5.",
                "asr_before": None,
                "asr_after": None,
                "agent_status": None,
                "status": "low_confidence",
            }
            status = "low_confidence"
        elif is_supported:
            remediation = remediate_clause(clause_text, audit)
            patched_text = remediation.get("patched_clause_text", clause_text)

            retest_report = self.retest_agent.evaluate_patch(
                original_clause=clause_text,
                patched_clause=patched_text,
                attacks=attacks,
            )

            remediation["asr_before"] = retest_report["asr_before"]
            remediation["asr_after"] = retest_report["asr_after"]
            remediation["retest_metrics"] = retest_report

            remediation["agent_status"] = remediation.get("status")
            remediation["status"] = retest_report["verdict"]

            status = "remediated" if retest_report["retest_passed"] else "remediation_flagged"
        else:
            remediation = {
                "patched_clause_text": clause_text,
                "remediation_rationale": "Remediation skipped due to unverified evidence passage (failed closed).",
                "asr_before": None,
                "asr_after": None,
                "agent_status": None,
                "status": "flagged_unverified",
            }
            status = "flagged_unverified"

        remediation_id = insert_remediation_result(
            finding_id=finding_id,
            patched_clause_text=remediation.get("patched_clause_text", ""),
            asr_before=_asr_value(remediation.get("asr_before")),
            asr_after=_asr_value(remediation.get("asr_after")),
            status=remediation.get("status", "not_measured")
        )

        return {
            "status": status,
            "advisory": True,
            "note": "experimental triage score; does not skip any clause",
            "policy_id": policy_id,
            "clause_id": clause_id,
            "finding_id": finding_id,
            "remediation_id": remediation_id,
            "risk": risk,
            "attack": attack,
            "attacks": attacks,
            "red_team": red_team,
            "audit": audit,
            "verification": verification,
            "remediation": remediation
        }

    def detect(self, clause_text: str) -> dict:
        """Run only the detection half of the pipeline: red team, audit, verify.

        There are no database writes, no remediation and no re-test, so this is
        safe to run over a benchmark. The outcome is "positive", "negative" or
        "abstain"; anything unclear abstains rather than guessing.
        """
        if self.auditor.retriever is None:
            raise RetrieverUnavailable("The retrieval index is not available.")

        attacks, red_team = generate_adversarial_attacks(clause_text)
        llm_calls = len(SURFACES)
        attack = select_primary(attacks)

        if attack is None:
            return _detect_result("negative", None, attacks, red_team, None, None, llm_calls)

        audit = self.auditor.audit_clause(clause_text, attack)
        llm_calls += 1

        if audit.get("status") == "no_evidence" or audit.get("error"):
            return _detect_result("abstain", attack, attacks, red_team, audit, None, llm_calls)

        if not as_bool(audit.get("violation_confirmed", False)):
            return _detect_result("negative", attack, attacks, red_team, audit, None, llm_calls)

        if audit.get("citation_valid") is not True:
            return _detect_result("abstain", attack, attacks, red_team, audit, None, llm_calls)

        retrieved_passage = audit.get("retrieved_passage") or audit.get("explanation", "")
        verification = verify_evidence(clause_text, audit, retrieved_passage)
        llm_calls += 1

        if not as_bool(verification.get("is_supported", False)):
            return _detect_result("abstain", attack, attacks, red_team, audit, verification, llm_calls)

        if _confidence_is_low(verification.get("confidence_score")):
            return _detect_result("abstain", attack, attacks, red_team, audit, verification, llm_calls)

        return _detect_result("positive", attack, attacks, red_team, audit, verification, llm_calls)