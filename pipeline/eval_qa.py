import argparse
import json
from pathlib import Path
import sys
from decomp_baseline import ARTIFACTS_DIR, eval_qa_set, run_batch, run_decomp_rag, rag_qa_prompt
from metrics import compute_qa_stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from llm import BatchedLLM, HotpotAnswer
RESULTS_DIR = ROOT_DIR / "results"

ABLATION = [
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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-cache", action="store_true", help="Re-run decomposition instead of using cached preds")
    parser.add_argument("--only-main", action="store_true", help="Evaluate only Row 5 (+ Closed-Form 2-DPP)")
    args = parser.parse_args()
    if args.only_main:
        global ABLATION
        ABLATION = [("Row 5: + Closed-Form 2-DPP", "row5_2dpp", "5. + Closed-Form 2-DPP (Full)")]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    llm = BatchedLLM(model=args.model)

    id2doc = json.loads((ARTIFACTS_DIR / "id2doc.json").read_text(encoding="utf-8"))
    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    raw_preds = json.loads((ARTIFACTS_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))
    saved_preds = {sys_name: {int(qi): rows for qi, rows in pmap.items()} for sys_name, pmap in raw_preds.items()}

    gold_map = {q["idx"]: q["gold_rows"] for q in dev_q}
    all_dev_ids = [q["idx"] for q in dev_q]

    summary = {
        "reader_model": args.model,
        "full_dev_metrics": {},
        "full_dev_predictions": {},
    }

    if not args.only_main:
        decomp_ans, decomp_metrics = run_decomp_rag(llm, dev_q, all_dev_ids, id2doc, args.workers, use_cache=not args.no_cache)
        summary["full_dev_metrics"]["LLM Decomp + RAG"] = {k: v for k, v in decomp_metrics.items() if "R@" not in k}
        summary["full_dev_predictions"]["LLM Decomp + RAG"] = {str(k): v for k, v in decomp_ans.items()}
        print(f"LLM Decomp + RAG | EM: {decomp_metrics['all_EM']:.2f}% | F1: {decomp_metrics['all_F1']:.2f}%")

    all_reader_prompts = {} if args.only_main else {f"LLM baseline::{idx}": cb_prompt(dev_q[idx]["question"]) for idx in all_dev_ids}
    for _label, tag, pred_key in ABLATION:
        pred_map = gold_map if pred_key is None else saved_preds[pred_key]
        for idx in all_dev_ids:
            all_reader_prompts[f"{tag}::{idx}"] = rag_qa_prompt(dev_q[idx]["question"], pred_map[idx], id2doc)

    all_parsed, combined_lat, combined_tok = run_batch(llm, all_reader_prompts, HotpotAnswer, desc="All 8 Reader Systems (Combined)")

    if not args.only_main:
        cb_answers = {idx: all_parsed[f"LLM baseline::{idx}"].answer.strip() for idx in all_dev_ids}
        cb_stats = compute_qa_stats(dev_q, cb_answers, set(all_dev_ids))
        summary["full_dev_metrics"]["LLM baseline"] = {
            **cb_stats,
            "avg_tokens": combined_tok,
            "avg_api_latency_ms": combined_lat,
        }
        summary["full_dev_predictions"]["LLM baseline"] = {str(k): v for k, v in cb_answers.items()}
        print(f"LLM baseline | EM: {cb_stats['all_EM']:.2f}% | F1: {cb_stats['all_F1']:.2f}%")

    for _label, tag, _pred_key in ABLATION:
        full_ans = {idx: all_parsed[f"{tag}::{idx}"].answer.strip() for idx in all_dev_ids}
        full_stats = compute_qa_stats(dev_q, full_ans, set(all_dev_ids))
        summary["full_dev_metrics"][tag] = {
            **{k: v for k, v in full_stats.items() if "R@" not in k},
            "avg_tokens": combined_tok,
            "avg_api_latency_ms": combined_lat,
        }
        summary["full_dev_predictions"][tag] = {str(k): v for k, v in full_ans.items()}

        official_out = {
            "answer": {q["qid"]: full_ans[q["idx"]] for q in dev_q},
            "sp": {q["qid"]: [] for q in dev_q},
        }
        out_file = RESULTS_DIR / f"dev_official_{tag}.json"
        out_file.write_text(json.dumps(official_out), encoding="utf-8")
        print(f"Full Dev [{tag}] | EM: {full_stats['all_EM']:.2f}% | F1: {full_stats['all_F1']:.2f}%")

    out_path = RESULTS_DIR / f"eval_qa_results({args.model}).json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()