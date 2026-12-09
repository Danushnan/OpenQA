import argparse
import json
from pathlib import Path

from decomp_baseline import ARTIFACTS_DIR, evaluate_qa_set, run_batch, run_decomp_rag
from llm import BatchedLLM, HotpotAnswer
from metrics import compute_qa_stats
from settings import settings
from tracking import log_tokens

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

ABLATION_SYSTEMS = [
    ("Dense-Only RAG", "dense_only", "Dense-Only"),
    ("Row 1: Hybrid Baseline", "row1_hybrid", "1. Hybrid Baseline (Top-2 RRF)"),
    ("Row 2: + Concat Hop-2 MLP", "row2_concat", "2. + Concat Hop-2 MLP [zq, zp1]"),
    ("Row 3: + Residual & Null-Hop", "row3_residual", "3. + Residual Diff & Null-Hop"),
    ("Row 4: + Diverse Hop-1 k-DPP", "row4_kdpp", "4. + Diverse Hop-1 k-DPP (B=8)"),
    ("Row 5: + Closed-Form 2-DPP", "row5_2dpp", "5. + Closed-Form 2-DPP (Full)"),
    ("Gold Context Oracle", "gold_oracle", None),
]


def cb_prompt(question):
    return (
        "Answer the following multi-hop question using your internal knowledge.\n"
        "- Return only the shortest exact answer entity or yes/no\n"
        "- Do not write a full sentence or repeat the question\n\n"
        f"Question: {question}\nAnswer:"
    )


def main():
    parser = argparse.ArgumentParser(description="Downstream Frozen Reader QA")
    parser.add_argument("--model", default="ministral-3b-latest")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-llm-baselines", action="store_true")
    parser.add_argument("--full-dev", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    llm = BatchedLLM(model=args.model)

    id2doc = json.loads((ARTIFACTS_DIR / "id2doc.json").read_text(encoding="utf-8"))
    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    dev_500_ids = json.loads((ARTIFACTS_DIR / "dev_500_ids.json").read_text(encoding="utf-8"))
    raw_preds = json.loads((ARTIFACTS_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))
    saved_preds = {sys_name: {int(qi): rows for qi, rows in pmap.items()} for sys_name, pmap in raw_preds.items()}

    gold_map = {q["idx"]: q["gold_rows"] for q in dev_q}
    all_dev_ids = [q["idx"] for q in dev_q]

    summary = {
        "reader_model": args.model,
        "dev_500_metrics": {},
        "dev_500_predictions": {},
        "full_dev_metrics": {},
    }

    if not args.skip_llm_baselines:
        cb_prompts = {idx: cb_prompt(dev_q[idx]["question"]) for idx in dev_500_ids}
        cb_parsed, cb_lat, cb_tok = run_batch(llm, cb_prompts, HotpotAnswer, workers=args.workers, desc="LLM baseline")
        cb_answers = {idx: obj.answer.strip() for idx, obj in cb_parsed.items()}
        cb_stats = compute_qa_stats(dev_q, cb_answers, set(dev_500_ids))
        summary["dev_500_metrics"]["LLM baseline"] = {**cb_stats, "avg_tokens": cb_tok, "avg_api_latency_ms": cb_lat}
        summary["dev_500_predictions"]["LLM baseline"] = {str(k): v for k, v in cb_answers.items()}
        log_tokens("llm_baseline", avg_tokens=cb_tok, model=args.model)
        print(f"LLM baseline | EM: {cb_stats['all_EM']:.2f}% | F1: {cb_stats['all_F1']:.2f}%")

        decomp_ans, decomp_metrics = run_decomp_rag(llm, dev_q, dev_500_ids, id2doc, args.workers)
        summary["dev_500_metrics"]["LLM Decomp + RAG"] = decomp_metrics
        summary["dev_500_predictions"]["LLM Decomp + RAG"] = {str(k): v for k, v in decomp_ans.items()}
        log_tokens("llm_decomp_rag", avg_tokens=decomp_metrics["avg_tokens"], model=args.model)
        print(
            f"LLM Decomp + RAG | R@2: {decomp_metrics['all_R@2']:.2f}% | "
            f"EM: {decomp_metrics['all_EM']:.2f}% | F1: {decomp_metrics['all_F1']:.2f}%"
        )

    for label, tag, pred_key in ABLATION_SYSTEMS:
        pred_map = gold_map if pred_key is None else saved_preds[pred_key]
        ans_map, qa_metrics = evaluate_qa_set(llm, dev_q, id2doc, pred_map, dev_500_ids, args.workers, label)
        summary["dev_500_metrics"][label] = qa_metrics
        summary["dev_500_predictions"][label] = {str(k): v for k, v in ans_map.items()}
        print(f"{label} | EM: {qa_metrics['all_EM']:.2f}% | F1: {qa_metrics['all_F1']:.2f}%")

        if args.full_dev:
            full_ans, full_metrics = evaluate_qa_set(
                llm, dev_q, id2doc, pred_map, all_dev_ids, args.workers, f"Full Dev ({tag})"
            )
            summary["full_dev_metrics"][tag] = full_metrics
            official_out = {
                "answer": {q["qid"]: full_ans[q["idx"]] for q in dev_q},
                "sp": {q["qid"]: [] for q in dev_q},
            }
            out_file = RESULTS_DIR / f"dev_official_{tag}.json"
            out_file.write_text(json.dumps(official_out), encoding="utf-8")
            print(f"Full Dev [{tag}] | EM: {full_metrics['all_EM']:.2f}% | F1: {full_metrics['all_F1']:.2f}%")

    out_path = RESULTS_DIR / "eval_qa_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()