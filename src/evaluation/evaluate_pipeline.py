import argparse
import datetime
import hashlib
import json
import os
import time
from collections import Counter

from src.agents import llm
from src.agents.orchestrator import ReguardOrchestrator, _confidence_is_low
from src.agents.llm import as_bool
from src.evaluation.benchmark import build_dataset, gold_page_set

CACHE_PATH = "data/benchmarks/pipeline_cache.json"
RESULTS_PATH = "data/benchmarks/pipeline_results.json"
AGENTS_DIR = "src/agents"

# How many fused candidates the auditor is shown. The field that records whether
# a gold page landed in that window is named after it, so the two stay in step.
GOLD_WINDOW = 4

# 1 = the old three-candidate window, 2 = the current four-candidate window.
# Rows written before this existed carry no eval_schema and count as schema 1.
EVAL_SCHEMA_VERSION = 2

CAVEAT = (
    "The retrieval benchmark queries with clause text only; the pipeline queries with "
    "clause text plus the attack scenario. retrieval_gold_in_top4 measures the current "
    "four-candidate window; legacy rows kept retrieval_gold_in_top3 from the earlier "
    "three-candidate window and are reported apart, never merged."
)


def load_cache(path=CACHE_PATH):
    # Rows cached before the diagnostic fields existed are still loaded as-is.
    # A row written at the old three-candidate window keeps retrieval_gold_in_top3
    # and is reported apart from the current top-four rows. Re-run with --fresh to
    # regenerate it at the current window; the old file is overwritten only then.
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_cache(cache, path=CACHE_PATH):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2)


def ratio(part, whole):
    if not whole:
        return None
    return round(part / whole, 4)


def gold_retrieved(record, audit):
    """Was a gold page among the auditor's chosen passage or its candidates?"""
    if not audit:
        return None

    evidence = audit.get("evidence") or {}
    pages = set()
    if evidence.get("document") is not None:
        pages.add((evidence.get("document"), evidence.get("page")))
    for candidate in evidence.get("candidates") or []:
        pages.add((candidate.get("document"), candidate.get("page")))
    return bool(pages & gold_page_set(record))


def attribute_failure(result):
    """One label for why a loophole clause did not come out positive.

    The label names the stage that stopped the pipeline, in the order the
    pipeline itself runs the stages, so a verifier rejection is never reported
    as a retrieval miss. Retrieval quality is a separate signal, kept in
    retrieval_gold_in_top4, and is deliberately not a failure label here.
    """
    if result.get("attack") is None:
        return "red_team_missed"

    audit = result.get("audit") or {}
    if result.get("outcome") == "negative":
        # The auditor ran and reported no violation, with no error.
        return "auditor_no_violation"
    if audit.get("status") == "no_evidence":
        return "no_evidence"
    if as_bool(audit.get("violation_confirmed", False)) and audit.get("citation_valid") is not True:
        return "citation_invalid"

    verification = result.get("verification") or {}
    if verification:
        if not as_bool(verification.get("is_supported", False)):
            return "verifier_rejected"
        if _confidence_is_low(verification.get("confidence_score")):
            return "low_confidence"
    return "error"


def build_row(record, result):
    gold_in_top4 = gold_retrieved(record, result.get("audit"))
    outcome = result["outcome"]
    attack = result.get("attack") or {}
    audit = result.get("audit") or {}
    verification = result.get("verification") or {}

    row = {
        "clause_id": record["clause_id"],
        "is_loophole": bool(record["is_loophole"]),
        "topic": record.get("topic"),
        "split": record.get("split"),
        "outcome": outcome,
        "llm_calls": result.get("llm_calls", 0),
        "eval_schema": EVAL_SCHEMA_VERSION,
        # Named for the window it measures, so an old top-three value can never
        # be read here as a top-four one.
        "retrieval_gold_in_top4": gold_in_top4,
        # Bounded diagnostics only: which surface and severity raised the attack,
        # where the audit stopped, and what the verifier said.
        "attack_surface": attack.get("surface"),
        "attack_severity": attack.get("severity"),
        "audit_status": audit.get("status"),
        "violation_confirmed": audit.get("violation_confirmed"),
        "citation_valid": audit.get("citation_valid"),
        "verifier_supported": verification.get("is_supported"),
        "verifier_confidence": verification.get("confidence_score"),
    }
    if row["is_loophole"] and outcome != "positive":
        row["failure"] = attribute_failure(result)
    else:
        row["failure"] = None
    return row


def confusion(rows):
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for row in rows:
        outcome = row["outcome"]
        if outcome not in ("positive", "negative"):
            continue
        positive = outcome == "positive"
        loophole = row["is_loophole"]
        if positive and loophole:
            counts["tp"] += 1
        elif positive:
            counts["fp"] += 1
        elif loophole:
            counts["fn"] += 1
        else:
            counts["tn"] += 1
    return counts


def scores(counts):
    precision = ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = ratio(counts["tp"], counts["tp"] + counts["fn"])
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = round(2 * precision * recall / (precision + recall), 4)

    accuracy = ratio(counts["tp"] + counts["tn"], sum(counts.values()))
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def wilson(successes, total, z=1.96):
    """Wilson score interval for a share, or None when there is no data."""
    if not total:
        return {"lower": None, "upper": None}

    share = successes / total
    denom = 1 + z * z / total
    centre = (share + z * z / (2 * total)) / denom
    spread = z * ((share * (1 - share) + z * z / (4 * total)) / total) ** 0.5 / denom
    return {
        "lower": round(max(0.0, centre - spread), 4),
        "upper": round(min(1.0, centre + spread), 4),
    }


def score_block(rows):
    rows = list(rows)
    counts = confusion(rows)
    block = scores(counts)
    outcomes = Counter(row["outcome"] for row in rows)
    strict_correct = counts["tp"] + counts["tn"]

    block["confusion_matrix"] = counts
    block["outcomes"] = dict(outcomes)
    block["answered"] = sum(counts.values())
    block["abstain_rate"] = ratio(outcomes.get("abstain", 0), len(rows))
    block["strict_accuracy"] = ratio(strict_correct, len(rows))
    block["intervals"] = {
        "precision": wilson(counts["tp"], counts["tp"] + counts["fp"]),
        "recall": wilson(counts["tp"], counts["tp"] + counts["fn"]),
        "strict_accuracy": wilson(strict_correct, len(rows)),
    }
    return block


def pipeline_fingerprint(folder=AGENTS_DIR):
    digest = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        if name.endswith(".py"):
            with open(os.path.join(folder, name), "rb") as handle:
                # git checks these out as CRLF on Windows and LF elsewhere, so the
                # raw bytes would give a Windows and a Linux machine different
                # hashes for the same code.
                digest.update(handle.read().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def build_meta(rows):
    return {
        "model": llm.MODEL_NAME,
        "run_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "total_llm_calls": sum(row["llm_calls"] for row in rows),
        "clauses": len(rows),
        "eval_schema": EVAL_SCHEMA_VERSION,
        "pipeline_fingerprint": pipeline_fingerprint(),
    }


def gold_block(rows, key, window):
    """One retrieval measurement, over the rows that actually carry it."""
    measured = [row for row in rows if row.get(key) is not None]
    return {
        "window": window,
        "clauses": len(measured),
        "share": ratio(sum(1 for row in measured if row[key]), len(measured)),
    }


def summarise(rows):
    rows = list(rows)
    results = score_block(rows)
    results["failures"] = dict(Counter(row["failure"] for row in rows if row.get("failure")))

    # The current top-four window and the legacy top-three window are reported
    # apart: a mixed cache would otherwise average two different measurements.
    results["retrieval_gold"] = {
        "current_top4": gold_block(rows, "retrieval_gold_in_top4", GOLD_WINDOW),
        "legacy_top3": gold_block(rows, "retrieval_gold_in_top3", 3),
    }

    results["per_split"] = {
        split: score_block([row for row in rows if row["split"] == split])
        for split in sorted({row["split"] for row in rows})
    }
    results["meta"] = build_meta(rows)
    results["caveat"] = CAVEAT
    return results


def evaluate(records, detect_fn, cache, sleep=0, max_calls=None):
    """Run detect over the records, caching each clause as it finishes.

    A clause already in the cache is reused, so a stopped run resumes where it
    left off. max_calls caps the new logical LLM calls made by this run.
    """
    rows = {}
    spent = 0

    for record in records:
        clause_id = record["clause_id"]
        if clause_id in cache:
            rows[clause_id] = cache[clause_id]
            continue
        if max_calls is not None and spent >= max_calls:
            break

        result = detect_fn(record["clause_text"])
        spent += result.get("llm_calls", 0)

        row = build_row(record, result)
        cache[clause_id] = row
        rows[clause_id] = row
        save_cache(cache)

        if sleep:
            time.sleep(sleep)

    return summarise(rows.values())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="End-to-end detection evaluation.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("train", "dev", "test"), default=None)
    parser.add_argument("--sleep", type=float, default=4.0)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--fresh", action="store_true")
    return parser.parse_args(argv)


def print_summary(results):
    meta = results["meta"]
    print(f"Clauses: {meta['clauses']}  model: {meta['model']}  calls: {meta['total_llm_calls']}")
    print(f"Outcomes: {results['outcomes']}")
    print(f"Confusion: {results['confusion_matrix']}")
    print(f"precision={results['precision']} recall={results['recall']} "
          f"f1={results['f1']} accuracy={results['accuracy']}")
    print(f"strict_accuracy={results['strict_accuracy']} abstain_rate={results['abstain_rate']}")
    print(f"Failures: {results['failures']}")
    gold = results["retrieval_gold"]
    print(f"gold_in_top4_share={gold['current_top4']['share']} "
          f"({gold['current_top4']['clauses']} clauses)")
    if gold["legacy_top3"]["clauses"]:
        print(f"legacy gold_in_top3_share={gold['legacy_top3']['share']} "
              f"({gold['legacy_top3']['clauses']} legacy clauses)")


def main(argv=None):
    args = parse_args(argv)

    records = build_dataset()
    if args.split:
        records = [record for record in records if record["split"] == args.split]
    if args.limit is not None:
        records = records[:args.limit]

    cache = {} if args.fresh else load_cache()
    orchestrator = ReguardOrchestrator()

    results = evaluate(
        records, orchestrator.detect, cache, sleep=args.sleep, max_calls=args.max_calls
    )

    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print_summary(results)
    print(f"Results written to {RESULTS_PATH}")
    return results


if __name__ == "__main__":
    main()
