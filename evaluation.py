import re
import nltk
import json
import numpy as np
import argparse
import string
from evaluate import load
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
from collections import Counter

def normalise_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def calculate_em(prediction, reference):
    return normalise_answer(prediction) == normalise_answer(reference)

def calculate_token_f1(prediction, reference):
    prediction_tokens = normalise_answer(prediction).split()
    reference_tokens = normalise_answer(reference).split()

    if not prediction_tokens or not reference_tokens:
        if prediction_tokens == reference_tokens:
            return 1
        return 0

    common = Counter(prediction_tokens) & Counter(reference_tokens)
    overlap = sum(common.values())

    if overlap == 0:
        return 0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return 2 * precision * recall / (precision + recall)

def evaluate_model_answers(results, measure_bleurt=False, measure_bert=False):
    predictions = [result["response"] for result in results]
    references = [result["ground_truth"] for result in results]

    print("Calculating Rouge")
    rouge_scores = rouge.compute(predictions=predictions, references=references)

    print("Calculating Meteor")
    meteor_scores = meteor.compute(predictions=predictions, references=references)

    print("Calculating Bleu")
    bleu_scores =[sentence_bleu([reference.split()], prediction.split(), smoothing_function=SmoothingFunction().method1) 
                  for prediction, reference in zip(predictions, references)]

    print("Calculating Token F1")
    token_f1 = [calculate_token_f1(prediction, reference)
                for prediction, reference in zip(predictions, references)]

    print("Calculating Exact Match")
    em = [calculate_em(prediction, reference) 
                 for prediction, reference in zip(predictions, references)]

    avg_bleu = np.mean(bleu_scores)
    avg_token_f1 = np.mean(token_f1)
    avg_em = np.mean(em)

    evaluation =  {
        "rouge_1": float(rouge_scores["rouge1"]),
        "rouge_2": float(rouge_scores["rouge2"]),
        "rouge_l": float(rouge_scores["rougeL"]),
        "bleu": float(avg_bleu),
        "meteor": float(meteor_scores["meteor"]),
        "token_f1": float(avg_token_f1),
        "em": float(avg_em)
    }

    if measure_bleurt:
        print("Calculating Bleurt")
        bleurt_scores = bleurt.compute(predictions=predictions, references=references)
        avg_bleurt = np.mean(bleurt_scores["scores"])
        evaluation["bleurt"] = float(avg_bleurt)

    if measure_bert:
        print("Calculating Bert Metrics")
        bert_precision, bert_recall, bert_f1 = bert_score(predictions, references, lang="en")
        evaluation["bert_score_precision"] = bert_precision.mean().item()
        evaluation["bert_score_recall"] = bert_recall.mean().item()
        evaluation["bert_score_f1"] = bert_f1.mean().item()

    return evaluation

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", help="Path to experiment JSON file")
    parser.add_argument("--bleurt", action="store_true", help="Measure bleurt metric")
    parser.add_argument("--bert", action="store_true", help="Measure bert metric")
    args = parser.parse_args()

    with open(args.experiment, "r") as f:
        experiment = json.load(f)

    evaluation = evaluate_model_answers(experiment["runs"], measure_bert=args.bert, measure_bleurt=args.bleurt)
    experiment = {
        "configuration": experiment["configuration"],
        "evaluation": evaluation,
        "runs": experiment["runs"]
    }

    with open(args.experiment, "w") as f:
        json.dump(experiment, f, indent=3)

    for metric, score in evaluation.items():
        print(f"{metric}: {score:.4f}")
    
if __name__ == "__main__":
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')

    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')

    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab')

    rouge = load("rouge")
    meteor = load('meteor')
    bleurt = load('bleurt', 'bleurt-base-128')
    main()