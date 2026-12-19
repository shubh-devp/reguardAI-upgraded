import json

RESULTS_PATH = "data/benchmarks/retrieval_results.json"
ANALYSIS_PATH = "data/benchmarks/retrieval_analysis.json"
CUTOFFS = (4, 8)


def clause_hits(results, name, k):
    rows = results["strategies"][name]["per_clause"]
    return {row["clause_id"]: bool(row.get(f"hit@{k}")) for row in rows}


def compare(results, k):
    """Where bm25 and dense differ, and whether hybrid picks the clause up."""
    bm25 = clause_hits(results, "bm25", k)
    dense = clause_hits(results, "dense", k)
    hybrid = clause_hits(results, "hybrid", k)

    analysis = {
        "both": 0,
        "only_bm25": 0,
        "only_dense": 0,
        "neither": 0,
        "only_bm25_hybrid": 0,
        "only_dense_hybrid": 0,
        "hybrid_misses": [],
    }

    for clause_id in bm25:
        b = bm25[clause_id]
        d = dense.get(clause_id, False)
        h = hybrid.get(clause_id, False)

        if b and d:
            analysis["both"] += 1
        elif b:
            analysis["only_bm25"] += 1
            if h:
                analysis["only_bm25_hybrid"] += 1
        elif d:
            analysis["only_dense"] += 1
            if h:
                analysis["only_dense_hybrid"] += 1
        else:
            analysis["neither"] += 1

        if not h:
            analysis["hybrid_misses"].append(clause_id)

    return analysis


def print_analysis(analysis):
    for k, entry in analysis.items():
        print(f"{k}: both={entry['both']} only_bm25={entry['only_bm25']} "
              f"only_dense={entry['only_dense']} neither={entry['neither']}")
        print(f"  hybrid covers {entry['only_bm25_hybrid']}/{entry['only_bm25']} bm25-only and "
              f"{entry['only_dense_hybrid']}/{entry['only_dense']} dense-only; "
              f"misses {len(entry['hybrid_misses'])} clauses")


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as handle:
        results = json.load(handle)

    analysis = {f"hit@{k}": compare(results, k) for k in CUTOFFS}
    print_analysis(analysis)

    with open(ANALYSIS_PATH, "w", encoding="utf-8") as handle:
        json.dump(analysis, handle, indent=2)
    print(f"Saved to {ANALYSIS_PATH}")
    return analysis


if __name__ == "__main__":
    main()
