"""Build the README results tables straight from the benchmark files.

Every number below is read from the JSON the evaluation scripts write, so the
README cannot drift from the measurements. Run it with:

    python -m src.evaluation.results_summary
    python -m src.evaluation.results_summary --write-readme
"""

import argparse
import json
import sys

RETRIEVAL_PATH = "data/benchmarks/retrieval_results.json"
ML_PATH = "data/benchmarks/ml_results.json"
PIPELINE_PATH = "data/benchmarks/pipeline_results.json"
README_PATH = "README.md"

START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"

RETRIEVAL_ROWS = ("bm25", "dense", "hybrid")


def load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def retrieval_table(retrieval):
    lines = [
        f"### Retrieval ({retrieval['clauses_scored']} clauses)",
        "",
        "| strategy | recall@4 | recall@8 | hit@1 | mrr | ndcg@8 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in RETRIEVAL_ROWS:
        macro = retrieval["strategies"][name]["macro"]
        lines.append(
            f"| {name} | {macro['recall@4']} | {macro['recall@8']} | "
            f"{macro['hit@1']} | {macro['mrr']} | {macro['ndcg@8']} |"
        )
    return "\n".join(lines)


def risk_table(ml):
    model = ml["shipped_model"]
    pooled = model["pooled"]
    interval = model["roc_auc_ci95"]
    return "\n".join([
        "### Risk model (advisory)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| accuracy | {pooled['accuracy']} |",
        f"| f1 | {pooled['f1']} |",
        f"| roc_auc | {pooled['roc_auc']} |",
        f"| roc_auc 95% CI | {interval['lower']} to {interval['upper']} |",
        f"| shuffled roc_auc p95 | {model['shuffled_roc_auc_p95']} |",
        f"| permutation p-value | {model['permutation_p_value']} |",
        f"| permutation runs | {model['permutation_runs']} |",
    ])


def with_interval(value, interval):
    return f"{value} [{interval['lower']}, {interval['upper']}]"


def pipeline_table(pipeline):
    matrix = pipeline["confusion_matrix"]
    gold = pipeline["retrieval_gold"]["current_top4"]
    failures = ", ".join(f"{name} {count}" for name, count in pipeline["failures"].items())
    meta = pipeline["meta"]
    return "\n".join([
        "### End-to-end detection",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| answered | {pipeline['answered']} |",
        f"| precision | {with_interval(pipeline['precision'], pipeline['intervals']['precision'])} |",
        f"| recall | {with_interval(pipeline['recall'], pipeline['intervals']['recall'])} |",
        f"| f1 | {pipeline['f1']} |",
        f"| abstain_rate | {pipeline['abstain_rate']} |",
        f"| strict_accuracy | {with_interval(pipeline['strict_accuracy'], pipeline['intervals']['strict_accuracy'])} |",
        f"| confusion matrix | tp {matrix['tp']}, fp {matrix['fp']}, fn {matrix['fn']}, tn {matrix['tn']} |",
        f"| failures | {failures} |",
        f"| retrieval gold in top {gold['window']} | {gold['share']} ({gold['clauses']} clauses) |",
        f"| model | {meta['model']} |",
        f"| run date | {meta['run_date']} |",
        f"| total llm calls | {meta['total_llm_calls']} |",
        f"| clauses | {meta['clauses']} |",
    ])


def fingerprint_line(pipeline, current):
    stored = pipeline["meta"]["pipeline_fingerprint"]
    if stored == current:
        return f"Pipeline fingerprint matches the current agents ({stored})."
    return "WARNING: pipeline results are stale; rerun evaluate_pipeline --fresh"


def closing_note(pipeline):
    count = pipeline["meta"]["clauses"]
    return f"Small benchmark ({count} clauses), single run; intervals are wide."


def build_markdown(retrieval, ml, pipeline, current):
    return "\n\n".join([
        retrieval_table(retrieval),
        risk_table(ml),
        pipeline_table(pipeline),
        fingerprint_line(pipeline, current),
        closing_note(pipeline),
    ])


def replace_between_markers(text, replacement):
    start = text.find(START_MARKER)
    end = text.find(END_MARKER)
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"README has no {START_MARKER} ... {END_MARKER} block to fill in.")
    head = text[: start + len(START_MARKER)]
    tail = text[end:]
    return f"{head}\n{replacement}\n{tail}"


def current_fingerprint():
    # imported here so importing this module stays light.
    from src.evaluation.evaluate_pipeline import pipeline_fingerprint

    return pipeline_fingerprint()


def write_readme(markdown, path=README_PATH):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    updated = replace_between_markers(text, markdown)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(updated)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise the benchmark files for the README.")
    parser.add_argument("--write-readme", action="store_true", help="write the tables into README.md")
    args = parser.parse_args(argv)

    retrieval = load(RETRIEVAL_PATH)
    ml = load(ML_PATH)
    pipeline = load(PIPELINE_PATH)
    markdown = build_markdown(retrieval, ml, pipeline, current_fingerprint())

    print(markdown)

    if args.write_readme:
        try:
            write_readme(markdown)
        except ValueError as error:
            print(error)
            return 1
        print(f"Wrote the results into {README_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
