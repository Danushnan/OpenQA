from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer
import Stemmer
import torch
from tqdm import tqdm

from llm import BatchedLLM, DecomposedQuestions, HotpotAnswer
from metrics import compute_qa_stats, compute_retrieval_stats

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RRF_K = 60


def rag_qa_prompt(question, doc_rows, id2doc):
    ctx = "\n\n".join(f"[{i + 1}] {id2doc[r]['raw_doc']}" for i, r in enumerate(doc_rows[:2]))
    return (
        "Answer the multi-hop question using ONLY the provided paragraphs.\n"
        "- Return only the shortest exact answer entity or yes/no\n"
        "- Do not write a full sentence or repeat the question\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


def hybrid_top_k( query_text, encoder, corpus_gpu, bm25, stemmer, top_k = 2):
    with torch.inference_mode():
        q_emb = encoder.encode(
            [query_text], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False
        ).to(torch.float16)
        dense_topk = torch.topk((q_emb @ corpus_gpu.T)[0], k=100).indices.cpu().numpy()

    tokens = bm25s.tokenize([query_text], stopwords="en", stemmer=stemmer)
    bm25_topk, _ = bm25.retrieve(tokens, k=100)

    rrf = {}
    for rank, r in enumerate(dense_topk):
        rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, r in enumerate(bm25_topk[0]):
        rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (RRF_K + rank + 1)

    ranked = sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [row_idx for row_idx, _ in ranked]


def run_batch(llm, prompts_by_idx, response_format, workers, desc):
    parsed_map = {}
    lats = []
    toks = []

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


def eval_qa_set( llm, dev_q, id2doc, pred_map, target_ids, workers, desc):
    prompts = {idx: rag_qa_prompt(dev_q[idx]["question"], pred_map[idx], id2doc) for idx in target_ids}
    parsed_map, lat, tok = run_batch(llm, prompts, HotpotAnswer, workers=workers, desc=desc)
    answers = {idx: obj.answer.strip() for idx, obj in parsed_map.items()}
    stats = compute_qa_stats(dev_q, answers, set(target_ids))
    metrics = {**stats, "avg_tokens": tok, "avg_api_latency_ms": lat}
    return answers, metrics


def run_decomp_rag( llm, dev_q, dev_500_ids, id2doc, workers):
    corpus_gpu = torch.load(ARTIFACTS_DIR / "corpus_embs.pt", map_location=DEVICE, weights_only=True)
    bm25 = bm25s.BM25.load(str(ARTIFACTS_DIR / "bm25s_index"), load_corpus=False)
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
    decomp_parsed, lat1, tok1 = run_batch(
        llm, decomp_prompts, DecomposedQuestions, workers=workers, desc="Decompose"
    )

    preds= {}
    for idx in tqdm(dev_500_ids, desc="Sub-Query Retrieval"):
        q = dev_q[idx]
        sub_qs = [sq.strip() for sq in decomp_parsed[idx].questions if sq.strip()][:2] or [q["question"]]
        chosen = []
        for sq in sub_qs:
            for hit in hybrid_top_k(sq, encoder, corpus_gpu, bm25, stemmer, top_k=2):
                if hit not in chosen:
                    chosen.append(hit)
                    break
        if len(chosen) < 2:
            for hit in hybrid_top_k(q["question"], encoder, corpus_gpu, bm25, stemmer, top_k=2):
                if hit not in chosen:
                    chosen.append(hit)
                if len(chosen) == 2:
                    break
        preds[idx] = chosen[:2]

    del corpus_gpu, encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    answers, qa_metrics = eval_qa_set(llm, dev_q, id2doc, preds, dev_500_ids, workers, "Reader")
    ret_stats = compute_retrieval_stats(dev_q, preds, set(dev_500_ids))
    metrics = {
        **ret_stats,
        **qa_metrics,
        "avg_tokens": qa_metrics["avg_tokens"] + tok1,
        "avg_api_latency_ms": qa_metrics["avg_api_latency_ms"] + lat1,
    }
    return answers, metrics