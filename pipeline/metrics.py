import re
import string
from collections import Counter
import numpy as np


def normalize_answer(s: str) -> str:
    """Official HotpotQA answer string normalization."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_em_f1(prediction: str, ground_truth: str) -> tuple[float, float]:
    """Exact replica of official HotpotQA exact_match_score and f1_score."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    em = float(normalized_prediction == normalized_ground_truth)

    if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return em, 0.0
    if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return em, 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0

    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return em, f1


def compute_retrieval_stats(
    queries: list[dict],
    pred_map: dict[int, list[int]],
    subset_indices: set[int] | None = None,
) -> dict[str, float]:
    buckets: dict[str, list[tuple[float, float, float]]] = {
        "all": [],
        "bridge": [],
        "comparison": [],
    }
    for q in queries:
        idx = q["idx"]
        if subset_indices is not None and idx not in subset_indices:
            continue
        gold = set(q["gold_rows"])
        if len(gold) < 2 or idx not in pred_map:
            continue

        top2 = set(pred_map[idx][:2])
        top5 = set(pred_map[idx][:5])
        r2 = len(gold & top2) / len(gold)
        r5 = len(gold & top5) / len(gold)
        pem = 1.0 if gold.issubset(top2) else 0.0

        buckets["all"].append((r2, r5, pem))
        if q["type"] in buckets:
            buckets[q["type"]].append((r2, r5, pem))

    stats: dict[str, float] = {}
    for split, vals in buckets.items():
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        stats[f"{split}_R@2"] = float(arr[:, 0].mean() * 100.0)
        stats[f"{split}_R@5"] = float(arr[:, 1].mean() * 100.0)
        stats[f"{split}_PairEM"] = float(arr[:, 2].mean() * 100.0)
    return stats


def compute_qa_stats(
    queries: list[dict],
    answer_preds: dict[int, str],
    subset_indices: set[int] | None = None,
) -> dict[str, float]:
    buckets: dict[str, list[tuple[float, float]]] = {
        "all": [],
        "bridge": [],
        "comparison": [],
    }
    for q in queries:
        idx = q["idx"]
        if subset_indices is not None and idx not in subset_indices:
            continue
        if idx not in answer_preds:
            continue

        em, f1 = compute_em_f1(answer_preds[idx], q["answer"])
        buckets["all"].append((em, f1))
        if q["type"] in buckets:
            buckets[q["type"]].append((em, f1))

    stats: dict[str, float] = {}
    for split, vals in buckets.items():
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        stats[f"{split}_EM"] = float(arr[:, 0].mean() * 100.0)
        stats[f"{split}_F1"] = float(arr[:, 1].mean() * 100.0)
    return stats