"""Offline tests for the end-to-end evaluation and the retrieval analysis.

detect_fn is a fake here, so nothing reaches Gemini and no cache file is written.
"""

import pytest

from src.evaluation import evaluate_pipeline as pipeline
from src.evaluation import results_summary
from src.evaluation import retrieval_analysis


def record(clause_id, is_loophole, split="train", topic="t"):
    return {
        "clause_id": clause_id,
        "clause_text": f"clause {clause_id}",
        "is_loophole": is_loophole,
        "topic": topic,
        "split": split,
        "gold_pages": [{"document": "doc", "page": 1}],
    }


def detection(outcome, llm_calls=6, attack=None, audit=None, verification=None):
    return {
        "outcome": outcome,
        "attack": attack,
        "audit": audit,
        "verification": verification,
        "llm_calls": llm_calls,
    }


def make_rows(spec, split="train"):
    rows = []
    index = 0
    for outcome, loophole, count in spec:
        for _ in range(count):
            index += 1
            rows.append({
                "clause_id": f"C{index}",
                "outcome": outcome,
                "is_loophole": loophole,
                "split": split,
                "topic": "t",
                "llm_calls": 6,
                "eval_schema": pipeline.EVAL_SCHEMA_VERSION,
                "retrieval_gold_in_top4": True,
                "failure": None,
            })
    return rows


def test_metric_arithmetic_on_a_known_confusion_matrix():
    rows = make_rows([
        ("positive", True, 3),
        ("positive", False, 1),
        ("negative", True, 1),
        ("negative", False, 5),
        ("abstain", True, 2),
    ])

    block = pipeline.score_block(rows)

    assert block["confusion_matrix"] == {"tp": 3, "fp": 1, "fn": 1, "tn": 5}
    assert block["precision"] == 0.75
    assert block["recall"] == 0.75
    assert block["f1"] == 0.75
    assert block["accuracy"] == 0.8
    assert block["answered"] == 10
    assert block["strict_accuracy"] == round(8 / 12, 4)
    assert block["abstain_rate"] == round(2 / 12, 4)


def test_intervals_bracket_the_estimate():
    rows = make_rows([
        ("positive", True, 3),
        ("positive", False, 1),
        ("negative", True, 1),
        ("negative", False, 5),
    ])

    block = pipeline.score_block(rows)

    for name in ("precision", "recall", "strict_accuracy"):
        interval = block["intervals"][name]
        assert interval["lower"] <= block[name] <= interval["upper"]
        assert 0.0 <= interval["lower"] <= interval["upper"] <= 1.0


def test_abstains_are_never_counted_as_positive_or_negative():
    rows = make_rows([("abstain", True, 3), ("abstain", False, 2)])

    block = pipeline.score_block(rows)

    assert block["confusion_matrix"] == {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    assert block["answered"] == 0
    assert block["precision"] is None
    assert block["abstain_rate"] == 1.0


def test_failure_attribution_labels_each_stage_in_pipeline_order():
    # No surface flagged a vulnerability, so the red team never attacked.
    assert pipeline.attribute_failure(detection("negative", attack=None)) == "red_team_missed"

    # The auditor ran and reported the clause clean.
    assert pipeline.attribute_failure(detection("negative", attack={})) == "auditor_no_violation"

    # Nothing was retrieved for the clause.
    no_evidence = {"status": "no_evidence", "violation_confirmed": False, "error": False}
    result = detection("abstain", attack={}, audit=no_evidence)
    assert pipeline.attribute_failure(result) == "no_evidence"

    # The auditor claimed a violation but could not cite a passage it had.
    invalid = {"violation_confirmed": True, "citation_valid": False, "error": False}
    assert pipeline.attribute_failure(detection("abstain", attack={}, audit=invalid)) == "citation_invalid"

    ok = {"violation_confirmed": True, "citation_valid": True, "error": False}

    # The verifier rejected the claim, so that is the stage that stopped it.
    rejected = detection("abstain", attack={}, audit=ok,
                         verification={"is_supported": False, "confidence_score": 0.9})
    assert pipeline.attribute_failure(rejected) == "verifier_rejected"

    # The verifier supported the claim but too weakly to trust.
    unsure = detection("abstain", attack={}, audit=ok,
                       verification={"is_supported": True, "confidence_score": 0.1})
    assert pipeline.attribute_failure(unsure) == "low_confidence"


def test_verifier_rejection_is_not_blamed_on_retrieval():
    """A verifier rejection stays verifier_rejected even when the gold page was
    missed, and retrieval quality remains visible as its own separate signal."""
    audit = {"violation_confirmed": True, "citation_valid": True, "error": False}
    rejected = detection("abstain", attack={}, audit=audit,
                         verification={"is_supported": False})

    row = pipeline.build_row(record("C1", True), rejected)

    assert row["failure"] == "verifier_rejected"
    assert row["retrieval_gold_in_top4"] is False


def test_build_row_extracts_the_diagnostic_fields():
    result = detection(
        "abstain",
        llm_calls=6,
        attack={"surface": "disclosure", "severity": "High"},
        audit={"status": "audited", "violation_confirmed": True, "citation_valid": True},
        verification={"is_supported": True, "confidence_score": 0.2},
    )

    row = pipeline.build_row(record("C1", True), result)

    assert row["clause_id"] == "C1"
    assert row["outcome"] == "abstain"
    assert row["llm_calls"] == 6
    assert row["attack_surface"] == "disclosure"
    assert row["attack_severity"] == "High"
    assert row["audit_status"] == "audited"
    assert row["violation_confirmed"] is True
    assert row["citation_valid"] is True
    assert row["verifier_supported"] is True
    assert row["verifier_confidence"] == 0.2
    assert row["failure"] == "low_confidence"
    # The full attack scenario text is never stored in the row.
    assert "attack_scenario" not in row


def test_build_row_uses_null_for_missing_diagnostics():
    row = pipeline.build_row(record("C1", False), detection("negative", attack=None))

    assert row["attack_surface"] is None
    assert row["attack_severity"] is None
    assert row["audit_status"] is None
    assert row["violation_confirmed"] is None
    assert row["citation_valid"] is None
    assert row["verifier_supported"] is None
    assert row["verifier_confidence"] is None


def test_old_cached_rows_without_diagnostic_fields_still_aggregate():
    """A cache written before the diagnostic fields must still load and summarise."""
    old_row = {
        "clause_id": "C1",
        "is_loophole": True,
        "topic": "t",
        "split": "train",
        "outcome": "negative",
        "llm_calls": 4,
        "retrieval_gold_in_top3": None,
        "failure": "auditor_no_violation",
    }

    results = pipeline.summarise([old_row])

    assert results["outcomes"] == {"negative": 1}
    assert results["failures"] == {"auditor_no_violation": 1}


def test_only_failed_loopholes_get_a_failure_label():
    loophole_missed = pipeline.build_row(
        record("C1", True), detection("abstain", attack=None)
    )
    loophole_caught = pipeline.build_row(
        record("C2", True), detection("positive", attack={})
    )
    compliant = pipeline.build_row(
        record("C3", False), detection("abstain", attack=None)
    )

    assert loophole_missed["failure"] == "red_team_missed"
    assert loophole_caught["failure"] is None
    assert compliant["failure"] is None


def test_gold_retrieved_checks_the_evidence_block():
    clause = record("C1", True)

    assert pipeline.gold_retrieved(clause, {"evidence": {"document": "doc", "page": 1}}) is True
    assert pipeline.gold_retrieved(
        clause, {"evidence": {"document": "other", "page": 9,
                              "candidates": [{"document": "doc", "page": 1}]}}
    ) is True
    assert pipeline.gold_retrieved(
        clause, {"evidence": {"document": "other", "page": 9, "candidates": []}}
    ) is False
    assert pipeline.gold_retrieved(clause, None) is None


def test_summarise_reports_per_split_counts_and_a_fingerprint():
    rows = make_rows([("positive", True, 1), ("negative", True, 1)])

    results = pipeline.summarise(rows)

    assert "train" in results["per_split"]
    assert results["meta"]["clauses"] == 2
    assert len(results["meta"]["pipeline_fingerprint"]) == 64
    assert results["caveat"].startswith("The retrieval benchmark queries with clause text only")


def test_pipeline_fingerprint_ignores_line_endings(tmp_path):
    """The agent files come back as CRLF on Windows and LF on Linux, so hashing
    the raw bytes would make the fingerprint platform-specific."""
    lf = tmp_path / "lf"
    crlf = tmp_path / "crlf"
    lf.mkdir()
    crlf.mkdir()
    (lf / "agent.py").write_bytes(b"x = 1\ny = 2\n")
    (crlf / "agent.py").write_bytes(b"x = 1\r\ny = 2\r\n")

    assert pipeline.pipeline_fingerprint(str(lf)) == pipeline.pipeline_fingerprint(str(crlf))


def test_resume_skips_clauses_already_in_the_cache(monkeypatch):
    monkeypatch.setattr(pipeline, "save_cache", lambda cache: None)
    calls = {"n": 0}

    def detect_fn(clause_text):
        calls["n"] += 1
        return detection("positive", attack={})

    records = [record("C1", True), record("C2", True)]
    cached = pipeline.build_row(records[0], detection("negative", llm_calls=4, attack=None))
    cache = {"C1": cached}

    results = pipeline.evaluate(records, detect_fn, cache, sleep=0)

    assert calls["n"] == 1
    assert set(cache) == {"C1", "C2"}
    assert results["outcomes"] == {"negative": 1, "positive": 1}
    assert results["meta"]["total_llm_calls"] == 10


def test_max_calls_stops_the_run_cleanly(monkeypatch):
    monkeypatch.setattr(pipeline, "save_cache", lambda cache: None)
    calls = {"n": 0}

    def detect_fn(clause_text):
        calls["n"] += 1
        return detection("positive", attack={})

    records = [record(f"C{i}", True) for i in range(5)]

    results = pipeline.evaluate(records, detect_fn, {}, sleep=0, max_calls=12)

    assert calls["n"] == 2
    assert results["meta"]["clauses"] == 2


def test_gold_block_only_counts_rows_that_carry_the_measurement():
    rows = make_rows([("positive", True, 1), ("negative", True, 1)])
    rows[1]["retrieval_gold_in_top4"] = False
    rows.append({
        "clause_id": "C3",
        "outcome": "negative",
        "is_loophole": True,
        "split": "train",
        "topic": "t",
        "llm_calls": 4,
        "retrieval_gold_in_top4": None,
        "failure": "red_team_missed",
    })

    block = pipeline.gold_block(rows, "retrieval_gold_in_top4", pipeline.GOLD_WINDOW)

    assert block["window"] == 4
    assert block["clauses"] == 2
    assert block["share"] == 0.5


def test_summarise_reports_top4_and_legacy_top3_apart():
    new_row = pipeline.build_row(
        record("C1", True),
        detection("positive", attack={}, audit={"evidence": {"document": "doc", "page": 1}}),
    )
    legacy_row = {
        "clause_id": "C2",
        "is_loophole": True,
        "topic": "t",
        "split": "train",
        "outcome": "negative",
        "llm_calls": 4,
        "retrieval_gold_in_top3": True,
        "failure": "auditor_no_violation",
    }

    results = pipeline.summarise([new_row, legacy_row])
    gold = results["retrieval_gold"]

    # The new row is measured at top4, the old row only at top3. They are never
    # averaged into one share.
    assert gold["current_top4"]["clauses"] == 1
    assert gold["legacy_top3"]["clauses"] == 1
    assert gold["current_top4"]["window"] == 4
    assert gold["legacy_top3"]["window"] == 3
    assert results["meta"]["eval_schema"] == pipeline.EVAL_SCHEMA_VERSION


def tiny_results():
    def strategy(hits):
        return {"strategy": "x", "per_clause": [
            {"clause_id": clause_id, "hit@4": h4, "hit@8": h8}
            for clause_id, (h4, h8) in hits.items()
        ]}

    return {"strategies": {
        "bm25": strategy({"C1": (1, 1), "C2": (1, 0), "C3": (0, 1), "C4": (0, 0)}),
        "dense": strategy({"C1": (1, 0), "C2": (0, 0), "C3": (1, 1), "C4": (0, 0)}),
        "hybrid": strategy({"C1": (1, 1), "C2": (0, 0), "C3": (1, 1), "C4": (0, 0)}),
    }}


def test_retrieval_analysis_compares_bm25_and_dense_at_hit4():
    entry = retrieval_analysis.compare(tiny_results(), 4)

    assert entry["both"] == 1
    assert entry["only_bm25"] == 1
    assert entry["only_dense"] == 1
    assert entry["neither"] == 1
    assert entry["only_bm25_hybrid"] == 0
    assert entry["only_dense_hybrid"] == 1
    assert entry["hybrid_misses"] == ["C2", "C4"]


def test_retrieval_analysis_compares_bm25_and_dense_at_hit8():
    entry = retrieval_analysis.compare(tiny_results(), 8)

    assert entry["both"] == 1
    assert entry["only_bm25"] == 1
    assert entry["only_dense"] == 0
    assert entry["neither"] == 2
    assert entry["only_bm25_hybrid"] == 1
    assert entry["hybrid_misses"] == ["C2", "C4"]


def tiny_shipped_model():
    return {
        "shipped_model": {
            "pooled": {"accuracy": 0.62, "f1": 0.57, "roc_auc": 0.73},
            "roc_auc_ci95": {"lower": 0.49, "upper": 0.93},
            "shuffled_roc_auc_p95": 0.68,
            "permutation_p_value": 0.02,
            "permutation_runs": 1000,
        }
    }


def tiny_pipeline_results():
    return {
        "answered": 19,
        "precision": 0.86,
        "recall": 0.67,
        "f1": 0.75,
        "abstain_rate": 0.21,
        "strict_accuracy": 0.62,
        "intervals": {
            "precision": {"lower": 0.48, "upper": 0.97},
            "recall": {"lower": 0.35, "upper": 0.88},
            "strict_accuracy": {"lower": 0.43, "upper": 0.79},
        },
        "confusion_matrix": {"tp": 6, "fp": 1, "fn": 3, "tn": 9},
        "failures": {"verifier_rejected": 3, "red_team_missed": 3},
        "retrieval_gold": {"current_top4": {"window": 4, "clauses": 12, "share": 0.5}},
        "meta": {"model": "m", "run_date": "d", "total_llm_calls": 120, "clauses": 24,
                 "pipeline_fingerprint": "abc"},
    }


def test_results_summary_retrieval_table_reads_the_scores():
    retrieval = {
        "clauses_scored": 24,
        "strategies": {
            "bm25": {"macro": {"recall@4": 0.1, "recall@8": 0.2, "hit@1": 0.3, "mrr": 0.4, "ndcg@8": 0.5}},
            "dense": {"macro": {"recall@4": 0.6, "recall@8": 0.7, "hit@1": 0.8, "mrr": 0.9, "ndcg@8": 0.11}},
            "hybrid": {"macro": {"recall@4": 0.12, "recall@8": 0.22, "hit@1": 0.32, "mrr": 0.42, "ndcg@8": 0.52}},
        },
    }

    table = results_summary.retrieval_table(retrieval)

    assert "24 clauses" in table
    assert "| bm25 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |" in table
    assert "| dense | 0.6 | 0.7 | 0.8 | 0.9 | 0.11 |" in table
    assert "| hybrid | 0.12 | 0.22 | 0.32 | 0.42 | 0.52 |" in table


def test_results_summary_risk_table_reads_the_shipped_model():
    table = results_summary.risk_table(tiny_shipped_model())

    assert "| accuracy | 0.62 |" in table
    assert "| roc_auc 95% CI | 0.49 to 0.93 |" in table
    assert "| permutation runs | 1000 |" in table


def test_results_summary_pipeline_table_reads_the_run():
    table = results_summary.pipeline_table(tiny_pipeline_results())

    assert "| precision | 0.86 [0.48, 0.97] |" in table
    assert "| recall | 0.67 [0.35, 0.88] |" in table
    assert "| strict_accuracy | 0.62 [0.43, 0.79] |" in table
    assert "| confusion matrix | tp 6, fp 1, fn 3, tn 9 |" in table
    assert "| failures | verifier_rejected 3, red_team_missed 3 |" in table
    assert "| retrieval gold in top 4 | 0.5 (12 clauses) |" in table
    assert "| total llm calls | 120 |" in table


def test_results_summary_note_names_the_clause_count():
    note = results_summary.closing_note(tiny_pipeline_results())

    assert note == "Small benchmark (24 clauses), single run; intervals are wide."


def test_results_summary_flags_a_stale_fingerprint():
    results = tiny_pipeline_results()

    assert "WARNING" in results_summary.fingerprint_line(results, "different")
    assert "WARNING" not in results_summary.fingerprint_line(results, "abc")


def test_results_summary_fills_the_readme_markers():
    text = "intro\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\nend\n"

    updated = results_summary.replace_between_markers(text, "NEW")

    assert "NEW" in updated
    assert "old" not in updated
    assert updated.startswith("intro")


def test_results_summary_errors_when_the_markers_are_missing():
    with pytest.raises(ValueError):
        results_summary.replace_between_markers("no markers in here", "NEW")
