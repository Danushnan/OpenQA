
import re
import nltk
import json
import numpy as np
import argparse
import string
import time
import torch
import tensorflow as tf
import sys

from evaluate import load
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from collections import Counter

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"Could not enable TensorFlow memory growth: {e}")

print("TensorFlow GPUs:", gpus)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch device: {device}")


def normalise_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def calculate_em(prediction, reference):
    return normalise_answer(prediction) == normalise_answer(reference)


def calculate_token_f1(prediction, reference):
    prediction_tokens = normalise_answer(prediction).split()
    reference_tokens = normalise_answer(reference).split()

    if not prediction_tokens or not reference_tokens:
        return 1 if prediction_tokens == reference_tokens else 0

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)


def evaluate_model_answers(results, measure_bleurt=False, measure_bert=False):
    total_start = time.perf_counter()

    predictions = [result["response"] for result in results]
    references = [result["ground_truth"] for result in results]

    if len(predictions) != len(references):
        raise ValueError("Predictions and references have different lengths.")

    # Validate input data
    for i, (prediction, reference) in enumerate(zip(predictions, references)):
        if not isinstance(prediction, str) or not isinstance(reference, str):
            raise TypeError(
                f"Non-string prediction or reference at index {i}: "
                f"{type(prediction).__name__}, {type(reference).__name__}"
            )

    empty_predictions = [
        i for i, prediction in enumerate(predictions) if not prediction.strip()
    ]
    empty_references = [
        i for i, reference in enumerate(references) if not reference.strip()
    ]

    if empty_predictions or empty_references:
        print("\nWarning: Empty texts detected.")
        print("Empty prediction indices:", empty_predictions)
        print("Empty reference indices:", empty_references)

    evaluation = {}
    timings = {}

    print("\nCalculating ROUGE")
    start = time.perf_counter()

    rouge_scores = rouge.compute(
        predictions=predictions,
        references=references
    )

    timings["rouge_time_seconds"] = time.perf_counter() - start

    print("Calculating METEOR")
    start = time.perf_counter()

    meteor_scores = meteor.compute(
        predictions=predictions,
        references=references
    )

    timings["meteor_time_seconds"] = time.perf_counter() - start

    print("Calculating BLEU")
    start = time.perf_counter()

    bleu_scores = [
        sentence_bleu(
            [reference.split()],
            prediction.split(),
            smoothing_function=SmoothingFunction().method1
        )
        for prediction, reference in zip(predictions, references)
    ]

    timings["bleu_time_seconds"] = time.perf_counter() - start

    print("Calculating Token F1")
    start = time.perf_counter()

    token_f1 = [
        calculate_token_f1(prediction, reference)
        for prediction, reference in zip(predictions, references)
    ]

    timings["token_f1_time_seconds"] = time.perf_counter() - start

    print("Calculating Exact Match")
    start = time.perf_counter()

    em = [
        calculate_em(prediction, reference)
        for prediction, reference in zip(predictions, references)
    ]

    timings["em_time_seconds"] = time.perf_counter() - start

    evaluation = {
        "rouge_1": float(rouge_scores["rouge1"]),
        "rouge_2": float(rouge_scores["rouge2"]),
        "rouge_l": float(rouge_scores["rougeL"]),
        "bleu": float(np.mean(bleu_scores)),
        "meteor": float(meteor_scores["meteor"]),
        "token_f1": float(np.mean(token_f1)),
        "em": float(np.mean(em))
    }

    if measure_bleurt:
        print("Calculating BLEURT")
        start = time.perf_counter()

        bleurt_batch_size = 8
        bleurt_all_scores = []

        for i in range(0, len(predictions), bleurt_batch_size):
            batch_predictions = predictions[i:i + bleurt_batch_size]
            batch_references = references[i:i + bleurt_batch_size]

            batch_scores = bleurt.compute(
                predictions=batch_predictions,
                references=batch_references
            )

            bleurt_all_scores.extend(batch_scores["scores"])

        evaluation["bleurt"] = float(np.mean(bleurt_all_scores))
        timings["bleurt_time_seconds"] = time.perf_counter() - start

    if measure_bert:
        print("Calculating BERTScore")
        start = time.perf_counter()

        bert_predictions = [
            prediction if prediction.strip() else "[empty]"
            for prediction in predictions
        ]

        bert_references = [
            reference if reference.strip() else "[empty]"
            for reference in references
        ]

        bert_precision, bert_recall, bert_f1 = bert_score(
            bert_predictions,
            bert_references,
            lang="en",
            device=device,
            batch_size=32
        )

        if device == "cuda":
            torch.cuda.synchronize()

        evaluation["bert_score_precision"] = bert_precision.mean().item()
        evaluation["bert_score_recall"] = bert_recall.mean().item()
        evaluation["bert_score_f1"] = bert_f1.mean().item()

        timings["bert_score_time_seconds"] = time.perf_counter() - start

    timings["total_evaluation_time_seconds"] = (
        time.perf_counter() - total_start
    )

    evaluation.update(timings)

    return evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", help="Path to experiment JSON file")
    parser.add_argument("--bleurt", action="store_true", help="Measure BLEURT")
    parser.add_argument("--bert", action="store_true", help="Measure BERTScore")
    args = parser.parse_args()

    with open(args.experiment, "r") as f:
        experiment = json.load(f)

    evaluation = evaluate_model_answers(
        experiment["runs"],
        measure_bert=args.bert,
        measure_bleurt=args.bleurt
    )

    experiment = {
        "configuration": experiment["configuration"],
        "statistics": experiment["statistics"],
        "evaluation": evaluation,
        "runs": experiment["runs"]
    }

    with open(args.experiment, "w") as f:
        json.dump(experiment, f, indent=3)

    print("\n--- Evaluation Results ---")

    for metric, score in evaluation.items():
        if "time_seconds" in metric:
            print(f"{metric}: {score:.2f}s")
        else:
            print(f"{metric}: {score:.4f}")


if __name__ == "__main__":
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")

    rouge = load("rouge")
    meteor = load("meteor")

    if "--bleurt" in sys.argv:
        bleurt = load("bleurt", "bleurt-base-128")

    main()
