import json
import logging
import os
import pickle
import random

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from src.evaluation.benchmark import build_dataset, summarize
from src.models import risk_classifier

logger = logging.getLogger(__name__)

RESULTS_PATH = "data/benchmarks/ml_results.json"
MODEL_PATH = "data/processed/risk_model.pkl"
SHIPPED_MODEL = "logistic_regression"
N_SPLITS = 5
RANDOM_STATE = 42
PERMUTATION_RUNS = 1000
BOOTSTRAP_RUNS = 1000


def word_vectorizer():
    """The feature set the shipped model uses."""
    return risk_classifier.build_vectorizer()


def char_vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)


CANDIDATES = {
    "logistic_regression": {
        "vectorizer": word_vectorizer,
        "model": risk_classifier.build_classifier,
        "description": "TF-IDF word 1-2 grams + logistic regression (the shipped model)",
    },
    "linear_svc": {
        "vectorizer": word_vectorizer,
        "model": lambda: LinearSVC(class_weight="balanced"),
        "description": "TF-IDF word 1-2 grams + linear SVM",
    },
    "logistic_regression_char": {
        "vectorizer": char_vectorizer,
        "model": risk_classifier.build_classifier,
        "description": "TF-IDF character 3-5 grams + logistic regression",
    },
}


def scores_for(model, features):
    """A continuous score per row, whichever way the model exposes it."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    # LinearSVC has no probabilities, so distance to the hyperplane is used.
    return model.decision_function(features)


def score_fold(y_true, y_pred, y_score):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_score), 4) if len(set(y_true)) > 1 else None,
    }


def out_of_fold_predictions(texts, labels, groups, candidate):
    """Every clause's score and label, from a model that never saw that clause."""
    folds = GroupKFold(n_splits=N_SPLITS)
    per_fold = []
    pooled_true, pooled_pred, pooled_scores = [], [], []

    for train_index, test_index in folds.split(texts, labels, groups):
        vectorizer = candidate["vectorizer"]()
        train_features = vectorizer.fit_transform([texts[i] for i in train_index])
        test_features = vectorizer.transform([texts[i] for i in test_index])

        model = candidate["model"]()
        model.fit(train_features, [labels[i] for i in train_index])

        y_true = [labels[i] for i in test_index]
        scores = list(scores_for(model, test_features))
        if hasattr(model, "predict_proba"):
            # Probabilities are thresholded at 0.5 for accuracy and F1.
            y_pred = [1 if score >= 0.5 else 0 for score in scores]
        else:
            # LinearSVC has no probabilities, so its own decision boundary is used.
            y_pred = list(model.predict(test_features))

        per_fold.append(score_fold(y_true, y_pred, scores))
        pooled_true.extend(y_true)
        pooled_pred.extend(y_pred)
        pooled_scores.extend(scores)

    return per_fold, pooled_true, pooled_pred, pooled_scores


def cross_validate(texts, labels, groups, label_name="true"):
    """Grouped k-fold CV by topic; the headline numbers are pooled out-of-fold."""
    results = {}

    for name, candidate in CANDIDATES.items():
        per_fold, pooled_true, pooled_pred, pooled_scores = out_of_fold_predictions(
            texts, labels, groups, candidate
        )

        results[name] = {
            "label": label_name,
            "description": candidate["description"],
            "pooled": score_fold(pooled_true, pooled_pred, pooled_scores),
            "folds": per_fold,
            "pooled_confusion_matrix": {
                "labels": ["compliant(0)", "loophole(1)"],
                "matrix": confusion_matrix(pooled_true, pooled_pred, labels=[0, 1]).tolist(),
            },
        }

    return results


def shuffled_control(texts, labels, groups, seed=RANDOM_STATE):
    shuffled = list(labels)
    random.Random(seed).shuffle(shuffled)
    results = cross_validate(texts, shuffled, groups, label_name="shuffled")
    return {name: block["pooled"] for name, block in results.items()}


def evaluate_held_out(records):
    """Score on the benchmark's own test split, held out from training."""
    train = [record for record in records if record["split"] == "train"]
    test = [record for record in records if record["split"] == "test"]

    results = {"train_size": len(train), "test_size": len(test)}
    if not train or not test:
        return results

    train_texts = [record["clause_text"] for record in train]
    train_labels = [int(record["is_loophole"]) for record in train]
    test_texts = [record["clause_text"] for record in test]
    test_labels = [int(record["is_loophole"]) for record in test]

    for name, candidate in CANDIDATES.items():
        vectorizer = candidate["vectorizer"]()
        train_features = vectorizer.fit_transform(train_texts)
        test_features = vectorizer.transform(test_texts)

        model = candidate["model"]()
        model.fit(train_features, train_labels)
        y_pred = list(model.predict(test_features))

        results[name] = score_fold(test_labels, y_pred, scores_for(model, test_features))
        results[name]["confusion_matrix"] = {
            "labels": ["compliant(0)", "loophole(1)"],
            "matrix": confusion_matrix(test_labels, y_pred, labels=[0, 1]).tolist(),
        }

    return results


def pooled_auc(texts, labels, groups, candidate):
    """ROC-AUC over all the out-of-fold scores pooled together."""
    _, pooled_true, _, pooled_scores = out_of_fold_predictions(texts, labels, groups, candidate)
    if len(set(pooled_true)) < 2:
        return None
    return round(roc_auc_score(pooled_true, pooled_scores), 4)


def percentile(values, pct):
    """Nearest-rank percentile, so no numpy dependency is needed."""
    if not values:
        return None
    ordered = sorted(values)
    rank = int(round((pct / 100) * (len(ordered) - 1)))
    return round(ordered[rank], 4)


def bootstrap_auc_ci(labels, scores, runs=BOOTSTRAP_RUNS, seed=RANDOM_STATE):
    """95% confidence interval for the pooled ROC-AUC, resampling the clauses."""
    rng = random.Random(seed)
    aucs = []
    total = len(labels)

    for _ in range(runs):
        pick = [rng.randrange(total) for _ in range(total)]
        sample_labels = [labels[i] for i in pick]
        if len(set(sample_labels)) < 2:
            # A resample with one class has no ROC-AUC, so it is skipped.
            continue
        aucs.append(roc_auc_score(sample_labels, [scores[i] for i in pick]))

    if not aucs:
        return {"lower": None, "upper": None}
    return {"lower": percentile(aucs, 2.5), "upper": percentile(aucs, 97.5)}


def permutation_test(texts, labels, groups, runs=PERMUTATION_RUNS, seed=RANDOM_STATE):
    """Shuffle the labels many times, repeating the whole grouped CV each time."""
    candidate = CANDIDATES[SHIPPED_MODEL]
    real_auc = pooled_auc(texts, labels, groups, candidate)

    rng = random.Random(seed)
    shuffled_aucs = []
    for _ in range(runs):
        shuffled = list(labels)
        rng.shuffle(shuffled)
        auc = pooled_auc(texts, shuffled, groups, candidate)
        if auc is not None:
            shuffled_aucs.append(auc)

    if real_auc is None or not shuffled_aucs:
        p_value = None
    else:
        p_value = round(sum(auc >= real_auc for auc in shuffled_aucs) / len(shuffled_aucs), 4)

    return {
        "runs": runs,
        "seed": seed,
        "observed_runs": len(shuffled_aucs),
        "real_roc_auc": real_auc,
        "shuffled_roc_auc_p95": percentile(shuffled_aucs, 95),
        "p_value": p_value,
    }


def explain(model, vectorizer, top_n=12):
    """Which TF-IDF features push a clause towards each class."""
    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_[0]
    ranked = sorted(zip(feature_names, coefficients), key=lambda pair: pair[1])

    return {
        "pushes_towards_loophole": [
            {"feature": name, "weight": round(float(weight), 4)} for name, weight in reversed(ranked[-top_n:])
        ],
        "pushes_towards_compliant": [
            {"feature": name, "weight": round(float(weight), 4)} for name, weight in ranked[:top_n]
        ],
    }


def fit_final_model(records, name=SHIPPED_MODEL):
    """Fit the shipped model on every labelled clause and persist it."""
    texts = [record["clause_text"] for record in records]
    labels = [int(record["is_loophole"]) for record in records]

    candidate = CANDIDATES[name]
    vectorizer = candidate["vectorizer"]()
    features = vectorizer.fit_transform(texts)
    model = candidate["model"]()
    model.fit(features, labels)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as handle:
        pickle.dump(
            {"vectorizer": vectorizer, "classifier": model, "sklearn_version": sklearn.__version__},
            handle,
        )

    return model, vectorizer


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    records = build_dataset()
    texts = [record["clause_text"] for record in records]
    labels = [int(record["is_loophole"]) for record in records]
    groups = [record["topic"] for record in records]

    model, vectorizer = fit_final_model(records)
    cross_validation = cross_validate(texts, labels, groups)
    permutation = permutation_test(texts, labels, groups)

    _, pooled_true, _, pooled_scores = out_of_fold_predictions(
        texts, labels, groups, CANDIDATES[SHIPPED_MODEL]
    )
    interval = bootstrap_auc_ci(pooled_true, pooled_scores)

    report = {
        "protocol": "GroupKFold by topic",
        "dataset": summarize(records),
        "cross_validation": cross_validation,
        "shuffled_label_control": shuffled_control(texts, labels, groups),
        "held_out_test_split": evaluate_held_out(records),
        "gate_behaviour": {
            "mode": "advisory",
            "note": "Triage score shown for information; it never skips a clause.",
        },
        "explainability": explain(model, vectorizer),
        "shipped_model": {
            "name": SHIPPED_MODEL,
            "description": CANDIDATES[SHIPPED_MODEL]["description"],
            "trained_on": len(records),
            "pooled": cross_validation[SHIPPED_MODEL]["pooled"],
            "roc_auc_ci95": interval,
            "real_roc_auc": permutation["real_roc_auc"],
            "shuffled_roc_auc_p95": permutation["shuffled_roc_auc_p95"],
            "permutation_p_value": permutation["p_value"],
            "permutation_runs": permutation["runs"],
            "permutation_seed": permutation["seed"],
        },
        "caveats": [
            "The risk model is advisory only: it never skips a clause.",
            "Scores are pooled out-of-fold with GroupKFold grouped by topic, so twin clauses never span a train/test split.",
            "With 24 clauses the interval is wide and the p-value is borderline; the model is advisory only.",
            "The held-out test split is 3 clauses and is reported only for completeness.",
            "Severity in the dataset summary is derived from a documented topic rule, not annotated.",
        ],
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    _print_report(report)
    print(f"\nWrote {RESULTS_PATH} and retrained {MODEL_PATH}")


def _print_report(report):
    dataset = report["dataset"]
    print(f"\nDataset: {dataset['total_clauses']} clauses "
          f"({dataset['loophole']} loophole / {dataset['compliant']} compliant), "
          f"{dataset['distinct_topics']} topics, {dataset['gold_evidence_pages']} gold evidence pages")
    print(f"Severity: {dataset['severity_distribution']} ({dataset['severity_source']})")
    print(f"Protocol: {report['protocol']}")

    print(f"\n{N_SPLITS}-fold grouped cross-validation (pooled out-of-fold, all clauses together):")
    for name, block in report["cross_validation"].items():
        pooled = block["pooled"]
        print(f"  {name}")
        print(f"    accuracy={pooled['accuracy']:.3f}  precision={pooled['precision']:.3f}  "
              f"recall={pooled['recall']:.3f}  f1={pooled['f1']:.3f}  roc_auc={pooled['roc_auc']:.3f}")
        print(f"    pooled confusion matrix {block['pooled_confusion_matrix']['labels']}: "
              f"{block['pooled_confusion_matrix']['matrix']}")

    print("\nShuffled-label control (same grouped folds, labels shuffled):")
    for name, pooled in report["shuffled_label_control"].items():
        print(f"  {name:<28} f1={pooled['f1']:.3f}  roc_auc={pooled['roc_auc']:.3f}")

    shipped = report["shipped_model"]
    interval = shipped["roc_auc_ci95"]
    print(f"\nPermutation test ({shipped['permutation_runs']} shuffled-label runs, seed {shipped['permutation_seed']}), pooled AUC:")
    print(f"  real AUC={shipped['real_roc_auc']:.3f}  95% CI={interval['lower']:.3f}-{interval['upper']:.3f}  "
          f"shuffled 95th-pct AUC={shipped['shuffled_roc_auc_p95']:.3f}  p={shipped['permutation_p_value']:.3f}")

    held = report["held_out_test_split"]
    print(f"\nHeld-out test split (train={held['train_size']}, test={held['test_size']}):")
    for name in CANDIDATES:
        if name in held:
            block = held[name]
            print(f"  {name:<28} prec={block['precision']:.3f} rec={block['recall']:.3f} f1={block['f1']:.3f}")

    print("\nTop features pushing towards a loophole:")
    for item in report["explainability"]["pushes_towards_loophole"][:8]:
        print(f"  {item['feature']:<28} {item['weight']:+.4f}")

    pooled = shipped["pooled"]
    print(f"\nSummary: accuracy={pooled['accuracy']:.3f} f1={pooled['f1']:.3f} "
          f"roc_auc={pooled['roc_auc']:.3f} ci95={interval['lower']:.3f}-{interval['upper']:.3f} "
          f"shuffled_p95_auc={shipped['shuffled_roc_auc_p95']:.3f} p={shipped['permutation_p_value']:.3f}")


if __name__ == "__main__":
    main()

