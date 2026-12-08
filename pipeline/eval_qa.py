import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
from pathlib import Path
import bm25s
import numpy as np
import Stemmer
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from llm import BatchedLLM, HotpotAnswer, DecomposedQuestions
from metrics import compute_qa_stats, compute_retrieval_stats
from settings import settings
from tracking import log_tokens

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"




def build_closed_book_prompt(question: str) -> str:
    return (
        "Answer the following multi-hop question using your internal knowledge.\n"
        "- Return only the shortest exact answer entity or yes/no\n"
        "- Do not write a full sentence or repeat the question\n\n"
        f"Question: {question}\nAnswer:"
    )


def build_rag_qa_prompt(question: str, doc_rows: list[int], id2doc: list[dict]) -> str:
    ctx = "\n\n".join(f"[{i+1}] {id2doc[r]['raw_doc']}" for i, r in enumerate(doc_rows[:2]))
    return (
        "Answer the multi-hop question using ONLY the provided paragraphs.\n"
        "- Return only the shortest exact answer entity or yes/no\n"
        "- Do not write a full sentence or repeat the question\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


def hybrid_single_query(
    query_text: str,
    encoder: SentenceTransformer,
    corpus_gpu: torch.Tensor,
    bm25: bm25s.BM25,
    stemmer,
    top_k: int = 2,
) -> list[int]:
    with torch.inference_mode():
        q_emb = encoder.encode(
            [query_text], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False
        ).to(torch.float16)
        dense_topk = torch.topk(torch.matmul(q_emb, corpus_gpu.T)[0], k=100).indices.cpu().numpy()

    bm25_topk, _ = bm25.retrieve(bm25s.tokenize([query_text], stopwords="en", stemmer=stemmer), k=100)

    rrf: dict[int, float] = {}
    for rank, r in enumerate(dense_topk):
        rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (60 + rank + 1)
    for rank, r in enumerate(bm25_topk[0]):
        rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (60 + rank + 1)

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [x[0] for x in ranked]


def run_concurrent_parse(
    llm: BatchedLLM,
    prompts_by_idx: dict[int, str],
    response_format,
    workers: int = 8,
    desc: str = "Evaluating",
) -> tuple[dict[int, object], float, float]:
    parsed_map: dict[int, object] = {}
    lats: list[float] = []
    toks: list[int] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(llm.response_with_metrics, prompt, response_format): idx
            for idx, prompt in prompts_by_idx.items()
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc=desc):
            idx = futures[fut]
            parsed, lat, tok = fut.result()
            parsed_map[idx] = parsed
            lats.append(lat)
            toks.append(tok)

    return parsed_map, float(np.mean(lats)), float(np.mean(toks))


def main():
    parser = argparse.ArgumentParser(description="Downstream Frozen Reader QA via LLM Structured Outputs")
    parser.add_argument("--model", default="ministral-3b-latest", help="Mistral model name for LLM()")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent API workers")
    parser.add_argument("--skip-llm-baselines", action="store_true")
    parser.add_argument("--full-dev", action="store_true", help="Export official HotpotQA JSONs for all 7,405 Dev queries")
    args = parser.parse_args()

    llm = BatchedLLM(model=args.model)

    with open(ART_DIR / "id2doc.json") as f:
        id2doc = json.load(f)
    with open(ART_DIR / "dev_queries.json") as f:
        dev_q = json.load(f)
    with open(ART_DIR / "dev_500_ids.json") as f:
        dev_500_ids = json.load(f)
    with open(ART_DIR / "dev_ablation_preds.json") as f:
        raw_preds = json.load(f)

    dev_500_set = set(dev_500_ids)
    saved_preds = {sys_name: {int(qi): rows for qi, rows in pmap.items()} for sys_name, pmap in raw_preds.items()}

    results_summary = {
        "reader_model": args.model,
        "dev_500_metrics": {},
        "dev_500_predictions": {},
        "full_dev_metrics": {},
    }

    if not args.skip_llm_baselines:
        cb_prompts = {idx: build_closed_book_prompt(dev_q[idx]["question"]) for idx in dev_500_ids}
        cb_parsed, cb_lat, cb_tok = run_concurrent_parse(
            llm, cb_prompts, HotpotAnswer, workers=args.workers, desc="LLM baseline"
        )
        cb_answers = {idx: obj.answer.strip() for idx, obj in cb_parsed.items()}
        cb_stats = compute_qa_stats(dev_q, cb_answers, dev_500_set)
        results_summary["dev_500_metrics"]["LLM baseline"] = {
            **cb_stats,
            "avg_tokens": cb_tok,
            "avg_api_latency_ms": cb_lat,
        }
        results_summary["dev_500_predictions"]["LLM baseline"] = {str(k): v for k, v in cb_answers.items()}
        print(
            f"LLM baseline       | EM: {cb_stats['all_EM']:.2f}% | F1: {cb_stats['all_F1']:.2f}% "
            f"| Bridge F1: {cb_stats['bridge_F1']:.2f}% | Comp F1: {cb_stats['comparison_F1']:.2f}% "
            f"| Avg Tokens: {cb_tok:.0f} | API Lat: {cb_lat:.1f} ms/q"
        )

        corpus_gpu = torch.load(ART_DIR / "corpus_embs.pt", map_location=DEVICE)
        bm25 = bm25s.BM25.load(str(ART_DIR / "bm25s_index"), load_corpus=False)
        stemmer = Stemmer.Stemmer("english")
        encoder = SentenceTransformer(
            "BAAI/bge-large-en-v1.5", device=DEVICE, model_kwargs={"torch_dtype": torch.float16}
        )

        decomp_prompts = {
            idx: (
                "Decompose the following multi-hop question into an ordered list of "
                "two atomic single-hop search questions.\n\n"
                f"Question: {dev_q[idx]['question']}"
            )
            for idx in dev_500_ids
        }
        decomp_parsed, dec_lat1, dec_tok1 = run_concurrent_parse(
            llm, decomp_prompts, DecomposedQuestions, workers=args.workers, desc="Decompose"
        )

        dec_preds: dict[int, list[int]] = {}
        dec_qa_prompts: dict[int, str] = {}
        for idx in tqdm(dev_500_ids, desc="Sub-Query Retrieval"):
            q = dev_q[idx]
            sub_qs = [sq.strip() for sq in decomp_parsed[idx].questions if sq.strip()][:2] or [q["question"]]
            chosen_rows: list[int] = []
            for sq in sub_qs:
                for hit in hybrid_single_query(sq, encoder, corpus_gpu, bm25, stemmer, top_k=2):
                    if hit not in chosen_rows:
                        chosen_rows.append(hit)
                        break
            if len(chosen_rows) < 2:
                for hit in hybrid_single_query(q["question"], encoder, corpus_gpu, bm25, stemmer, top_k=2):
                    if hit not in chosen_rows:
                        chosen_rows.append(hit)
                    if len(chosen_rows) == 2:
                        break
            dec_preds[idx] = chosen_rows[:2]
            dec_qa_prompts[idx] = build_rag_qa_prompt(q["question"], chosen_rows, id2doc)

        dec_qa_parsed, dec_lat2, dec_tok2 = run_concurrent_parse(
            llm, dec_qa_prompts, HotpotAnswer, workers=args.workers, desc="Reader"
        )
        dec_answers = {idx: obj.answer.strip() for idx, obj in dec_qa_parsed.items()}
        dec_ret = compute_retrieval_stats(dev_q, dec_preds, dev_500_set)
        dec_qa = compute_qa_stats(dev_q, dec_answers, dev_500_set)
        results_summary["dev_500_metrics"]["LLM Decomp + RAG"] = {
            **dec_ret,
            **dec_qa,
            "avg_tokens": dec_tok1 + dec_tok2,
            "avg_api_latency_ms": dec_lat1 + dec_lat2,
        }
        results_summary["dev_500_predictions"]["LLM Decomp + RAG"] = {str(k): v for k, v in dec_answers.items()}
        print(
            f"LLM Decomp + RAG | R@2: {dec_ret['all_R@2']:.2f}% | PairEM: {dec_ret['all_PairEM']:.2f}% "
            f"| EM: {dec_qa['all_EM']:.2f}% | F1: {dec_qa['all_F1']:.2f}% "
            f"| Avg Tokens: {dec_tok1 + dec_tok2:.0f} | API Lat: {dec_lat1 + dec_lat2:.1f} ms/q"
        )

        del corpus_gpu, encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    qa_systems = {
        "Dense-Only RAG": saved_preds["Dense-Only"],
        "Row 1: Hybrid Baseline": saved_preds["1. Hybrid Baseline (Top-2 RRF)"],
        "Row 2: + Concat Hop-2 MLP": saved_preds["2. + Concat Hop-2 MLP [zq, zp1]"],
        "Row 3: + Residual & Null-Hop": saved_preds["3. + Residual Diff & Null-Hop"],
        "Row 4: + Diverse Hop-1 k-DPP": saved_preds["4. + Diverse Hop-1 k-DPP (B=8)"],
        "Row 5: + Closed-Form 2-DPP": saved_preds["5. + Closed-Form 2-DPP (Full)"],
        "Gold Context Oracle": {q["idx"]: q["gold_rows"] for q in dev_q},
    }

    for sys_name, pred_map in qa_systems.items():
        prompts = {
            idx: build_rag_qa_prompt(dev_q[idx]["question"], pred_map[idx], id2doc)
            for idx in dev_500_ids
        }
        parsed_map, lat, tok = run_concurrent_parse(
            llm, prompts, HotpotAnswer, workers=args.workers, desc=sys_name
        )
        ans_map = {idx: obj.answer.strip() for idx, obj in parsed_map.items()}
        qa_stats = compute_qa_stats(dev_q, ans_map, dev_500_set)
        results_summary["dev_500_metrics"][sys_name] = {
            **qa_stats,
            "avg_tokens": tok,
            "avg_api_latency_ms": lat,
        }
        results_summary["dev_500_predictions"][sys_name] = {str(k): v for k, v in ans_map.items()}
        print(
            f"{sys_name:28s} | EM: {qa_stats['all_EM']:.2f}% | F1: {qa_stats['all_F1']:.2f}% "
            f"| Bridge F1: {qa_stats['bridge_F1']:.2f}% | Comp F1: {qa_stats['comparison_F1']:.2f}% "
            f"| Avg Tokens: {tok:.0f} | API Lat: {lat:.1f} ms/q"
        )

    if args.full_dev:
        print("\n=== Exporting Official HotpotQA Prediction JSONs (Full Dev N=7,405) ===")
        full_targets = {
            "row1_hybrid": saved_preds["1. Hybrid Baseline (Top-2 RRF)"],
            "row5_2dpp": saved_preds["5. + Closed-Form 2-DPP (Full)"],
        }
        for tag, full_pred_map in full_targets.items():
            prompts = {
                q["idx"]: build_rag_qa_prompt(q["question"], full_pred_map[q["idx"]], id2doc)
                for q in dev_q
            }
            parsed_map, _, _ = run_concurrent_parse(
                llm, prompts, HotpotAnswer, workers=args.workers, desc=f"Full Dev ({tag})"
            )
            full_ans_map = {idx: obj.answer.strip() for idx, obj in parsed_map.items()}
            official_out = {
                "answer": {q["qid"]: full_ans_map[q["idx"]] for q in dev_q},
                "sp": {q["qid"]: [] for q in dev_q},
            }
            full_qa = compute_qa_stats(dev_q, full_ans_map)
            results_summary["full_dev_metrics"][tag] = full_qa
            out_file = ART_DIR / f"dev_official_{tag}.json"
            with open(out_file, "w") as f:
                json.dump(official_out, f)
            print(
                f"Full Dev [{tag}] (N={len(dev_q)}) | EM: {full_qa['all_EM']:.2f}% "
                f"| F1: {full_qa['all_F1']:.2f}% -> Saved {out_file}"
            )

    with open(ART_DIR / "eval_qa_results.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    md_lines = [
        f"# Downstream Reader QA Results (`{args.model}`)\n",
        "| System | All EM (%) | All F1 (%) | Bridge F1 (%) | Comp F1 (%) | Avg Tokens | API Latency (ms/q) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in results_summary["dev_500_metrics"].items():
        md_lines.append(
            f"| {name} | {m['all_EM']:.2f} | {m['all_F1']:.2f} | "
            f"{m['bridge_F1']:.2f} | {m['comparison_F1']:.2f} | "
            f"{m.get('avg_tokens', 0):.0f} | {m.get('avg_api_latency_ms', 0):.1f} |"
        )
    if results_summary["full_dev_metrics"]:
        md_lines.append("\n## Full Dev Official Evaluation (N=7,405)\n")
        md_lines.append("| System | All EM (%) | All F1 (%) | Bridge F1 (%) | Comp F1 (%) |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for tag, m in results_summary["full_dev_metrics"].items():
            md_lines.append(
                f"| {tag} | {m['all_EM']:.2f} | {m['all_F1']:.2f} | "
                f"{m['bridge_F1']:.2f} | {m['comparison_F1']:.2f} |"
            )

    with open(ART_DIR / "eval_qa_table.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print("Saved QA results -> artifacts/eval_qa_results.json & artifacts/eval_qa_table.md")


if __name__ == "__main__":
    main()