from collections import Counter
import re
import string

import numpy as np

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s):
    text = s.lower().translate(_PUNCT_TABLE)
    text = _ARTICLE_RE.sub(" ", text)
    return " ".join(text.split())


def compute_em_f1(prediction, ground_truth):
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    em = float(norm_pred == norm_gold)

    if norm_pred in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return em, 0.0
    if norm_gold in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return em, 0.0

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    num_same = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if num_same == 0:
        return em, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return em, f1


def _aggregate_buckets(buckets, metric_names):
    out = {}
    for split, rows in buckets.items():
        if not rows:
            continue
        arr = np.asarray(rows, dtype=np.float64)
        for i, name in enumerate(metric_names):
            out[f"{split}_{name}"] = float(arr[:, i].mean() * 100.0)
    return out


def compute_retrieval_stats(queries, pred_map, subset_indices = None):
    buckets = {"all": [], "bridge": [], "comparison": []}
    for q in queries:
        idx = q["idx"]
        if subset_indices is not None and idx not in subset_indices:
            continue
        gold = set(q["gold_rows"])
        if len(gold) < 2 or idx not in pred_map:
            continue

        top2 = set(pred_map[idx][:2])
        top5 = set(pred_map[idx][:5])
        row = (
            len(gold & top2) / len(gold),
            len(gold & top5) / len(gold),
            1.0 if gold.issubset(top2) else 0.0,
        )
        buckets["all"].append(row)
        if q["type"] in buckets:
            buckets[q["type"]].append(row)

    return _aggregate_buckets(buckets, ("R@2", "R@5", "PairEM"))


def compute_qa_stats(queries, answer_preds, subset_indices = None):
    buckets = {"all": [], "bridge": [], "comparison": []}
    for q in queries:
        idx = q["idx"]
        if subset_indices is not None and idx not in subset_indices:
            continue
        if idx not in answer_preds:
            continue

        row = compute_em_f1(answer_preds[idx], q["answer"])
        buckets["all"].append(row)
        if q["type"] in buckets:
            buckets[q["type"]].append(row)

    return _aggregate_buckets(buckets, ("EM", "F1"))