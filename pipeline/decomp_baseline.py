from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer
import Stemmer
import torch
import time
import threading
from tqdm import tqdm
from metrics import compute_qa_stats, compute_retrieval_stats
import json

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from llm import BatchedLLM, DecomposedQuestions, HotpotAnswer
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RRF_K = 60


def rag_qa_prompt(question, doc_rows, id2doc):
    ctx = "\n\n".join(f"[{i + 1}] {id2doc[r]['raw_doc']}" for i, r in enumerate(doc_rows[:2]))
    return (
        "Answer the multi-hop question using ONLY the provided paragraphs.\n"
        "- Set `answer` to only the shortest exact entity or yes/no\n"
        "- Do not write a full sentence or repeat the question\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}"
    )


def batch_hybrid_top_k(queries, encoder, corpus_gpu, bm25, stemmer, top_k = 2, batch_size = 256):
    if not queries:
        return []

    with torch.inference_mode():
        q_embs = encoder.encode(
            queries,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        ).to(torch.float16)

        dense_topks = []
        for start in range(0, len(queries), batch_size):
            scores = q_embs[start : start + batch_size] @ corpus_gpu.T
            dense_topks.append(torch.topk(scores, k=100, dim=1).indices.cpu().numpy())
        dense_topks = np.vstack(dense_topks)

    tokens = bm25s.tokenize(queries, stopwords="en", stemmer=stemmer)
    bm25_topks, _ = bm25.retrieve(tokens, k=100)

    results = []
    for i in range(len(queries)):
        rrf = {}
        for rank, r in enumerate(dense_topks[i]):
            r_int = int(r)
            rrf[r_int] = rrf.get(r_int, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, r in enumerate(bm25_topks[i]):
            r_int = int(r)
            rrf[r_int] = rrf.get(r_int, 0.0) + 1.0 / (RRF_K + rank + 1)

        ranked = sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results.append([row_idx for row_idx, _ in ranked])
    return results


def run_batch(llm, prompts_by_idx, response_format, desc="Batch", on_error="raise"):
    return llm.run_batch_api(
        prompts_by_idx=prompts_by_idx,
        response_format=response_format,
        desc=desc,
        on_error=on_error,
    )


def eval_qa_set(llm, dev_q, id2doc, pred_map, target_ids, workers, desc):
    prompts = {idx: rag_qa_prompt(dev_q[idx]["question"], pred_map[idx], id2doc) for idx in target_ids}
    parsed_map, lat, tok = run_batch(llm, prompts, HotpotAnswer, desc=desc)
    answers = {idx: obj.answer.strip() for idx, obj in parsed_map.items()}
    stats = compute_qa_stats(dev_q, answers, set(target_ids))
    metrics = {**stats, "avg_tokens": tok, "avg_api_latency_ms": lat}
    return answers, metrics


def run_decomp_rag(llm, dev_q, dev_500_ids, id2doc, workers, use_cache: bool = True):
    cache_path = ARTIFACTS_DIR / f"decomp_preds_{llm.model}_{len(dev_500_ids)}.json"

    if use_cache and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        preds = {int(k): v for k, v in cached["preds"].items()}
        lat1 = cached.get("decomp_lat_ms", 0.0)
        tok1 = cached.get("decomp_tok", 0.0)
    else:
        decomp_prompts = {
            idx: (
                "Decompose the following multi-hop question into an ordered list of "
                "two atomic single-hop search questions.\n\n"
                f"Question: {dev_q[idx]['question']}"
            )
            for idx in dev_500_ids
        }
        decomp_parsed, lat1, tok1 = run_batch(
            llm, decomp_prompts, DecomposedQuestions, desc="Decompose"
        )

        per_idx_subqs = {}
        unique_queries = set()
        for idx in dev_500_ids:
            orig_q = dev_q[idx]["question"]
            decomp_obj = decomp_parsed.get(idx)
            raw_qs = decomp_obj.questions if decomp_obj else []
            sub_qs = [sq.strip() for sq in raw_qs if sq.strip()][:2] or [orig_q]
            per_idx_subqs[idx] = sub_qs
            unique_queries.update(sub_qs)
            unique_queries.add(orig_q)

        corpus_gpu = torch.load(ARTIFACTS_DIR / "corpus_embs.pt", map_location=DEVICE, weights_only=True)
        bm25 = bm25s.BM25.load(str(ARTIFACTS_DIR / "bm25s_index"), load_corpus=False)
        stemmer = Stemmer.Stemmer("english")
        encoder = SentenceTransformer(
            "BAAI/bge-large-en-v1.5", device=DEVICE, model_kwargs={"torch_dtype": torch.float16}
        )

        query_list = list(unique_queries)
        topk_list = batch_hybrid_top_k(query_list, encoder, corpus_gpu, bm25, stemmer, top_k=2)
        query_to_hits = dict(zip(query_list, topk_list))

        del corpus_gpu, encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        preds = {}
        for idx in dev_500_ids:
            chosen = []
            for sq in per_idx_subqs[idx]:
                for hit in query_to_hits[sq]:
                    if hit not in chosen:
                        chosen.append(hit)
                        break
            if len(chosen) < 2:
                for hit in query_to_hits[dev_q[idx]["question"]]:
                    if hit not in chosen:
                        chosen.append(hit)
                    if len(chosen) == 2:
                        break
            preds[idx] = chosen[:2]

        if use_cache:
            cache_path.write_text(
                json.dumps(
                    {
                        "preds": {str(k): v for k, v in preds.items()},
                        "decomp_lat_ms": lat1,
                        "decomp_tok": tok1,
                    }
                ),
                encoding="utf-8",
            )

    answers, qa_metrics = eval_qa_set(llm, dev_q, id2doc, preds, dev_500_ids, workers, "Reader")
    ret_stats = compute_retrieval_stats(dev_q, preds, set(dev_500_ids))
    metrics = {
        **ret_stats,
        **qa_metrics,
        "avg_tokens": qa_metrics["avg_tokens"] + tok1,
        "avg_api_latency_ms": qa_metrics["avg_api_latency_ms"] + lat1,
    }
    return answers, metrics