import json
import os
import random
import bm25s
import numpy as np
import Stemmer
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from faiss_store import FaissStore

DB_PATH = "faiss_db"
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_row(
    title: str,
    sentences: list[str],
    id_to_row: dict[str, int],
    title_to_rows: dict[str, list[int]],
    id2doc: list[dict],
) -> int | None:
    clean_t = title.strip()
    if clean_t in id_to_row:
        return id_to_row[clean_t]

    candidates = title_to_rows.get(clean_t.lower(), [])
    if not candidates:
        return None
    if len(candidates) == 1 or not sentences:
        return candidates[0]

    first_sent = sentences[0].strip().lower()
    if first_sent:
        for r in candidates:
            if first_sent in id2doc[r]["raw_doc"].lower():
                return r
    return candidates[0]


def run():
    id_to_row, title_to_rows, id2doc, vec_chunks = {}, {}, [], []
    with FaissStore.open(DB_PATH) as store:
        for ids, docs, vectors, metas in tqdm(store.iter_batches(10000), desc="Unpacking DB"):
            vec_chunks.append(np.asarray(vectors, dtype=np.float16))
            for doc_id, doc_str, meta in zip(ids, docs, metas):
                row = len(id2doc)
                title = (meta or {}).get("title", "").strip()
                id_to_row[str(doc_id)] = row
                title_to_rows.setdefault(title.lower(), []).append(row)
                id2doc.append({"row": row, "id": str(doc_id), "title": title, "raw_doc": doc_str})

    corpus_embs = torch.from_numpy(np.vstack(vec_chunks))
    torch.save(corpus_embs, f"{OUT_DIR}/corpus_embs.pt")
    with open(f"{OUT_DIR}/id2doc.json", "w") as f:
        json.dump(id2doc, f)

    stemmer = Stemmer.Stemmer("english")
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize([d["raw_doc"] for d in id2doc], stopwords="en", stemmer=stemmer))
    bm25.save(f"{OUT_DIR}/bm25s_index")

    encoder = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device=DEVICE,
        model_kwargs={"torch_dtype": torch.float16},
    )
    corpus_gpu = corpus_embs.to(DEVICE)

    for split_name, hf_split in [("dev", "validation"), ("train", "train")]:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)
        queries, pool_rows = [], set()

        for idx, row in enumerate(tqdm(ds, desc=f"Aligning {split_name}")):
            ctx_title_to_row = {}
            for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
                r = resolve_row(t, sents, id_to_row, title_to_rows, id2doc)
                if r is not None:
                    ctx_title_to_row[t.strip()] = r
                    pool_rows.add(r)

            gold_rows = [
                ctx_title_to_row[t.strip()]
                for t in set(row["supporting_facts"]["title"])
                if t.strip() in ctx_title_to_row
            ]
            queries.append({
                "idx": idx,
                "qid": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "type": row["type"],
                "gold_rows": gold_rows,
            })

        with open(f"{OUT_DIR}/{split_name}_queries.json", "w") as f:
            json.dump(queries, f)
        with open(f"{OUT_DIR}/{split_name}_pool_rows.json", "w") as f:
            json.dump(sorted(pool_rows), f)

        bridge_idx = [q["idx"] for q in queries if q["type"] == "bridge"]
        comp_idx = [q["idx"] for q in queries if q["type"] == "comparison"]
        sampled_500 = sorted(
            random.sample(bridge_idx, min(400, len(bridge_idx)))
            + random.sample(comp_idx, min(100, len(comp_idx)))
        )

        if split_name == "train":
            with open(f"{OUT_DIR}/train_val_500_ids.json", "w") as f:
                json.dump(sampled_500, f)
        else:
            with open(f"{OUT_DIR}/dev_60k_rows.json", "w") as f:
                json.dump(sorted(pool_rows)[:60000], f)
            with open(f"{OUT_DIR}/dev_500_ids.json", "w") as f:
                json.dump(sampled_500, f)

        q_texts = [q["question"] for q in queries]
        with torch.inference_mode():
            q_embs = encoder.encode(
                q_texts,
                batch_size=256,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=True,
            ).to(torch.float16)
        torch.save(q_embs.cpu(), f"{OUT_DIR}/{split_name}_q_embs.pt")

        bm25_rows, _ = bm25.retrieve(bm25s.tokenize(q_texts, stopwords="en", stemmer=stemmer), k=200)
        top50_rows = np.zeros((len(queries), 50), dtype=np.int32)
        top50_scores = np.zeros((len(queries), 50), dtype=np.float32)

        for s in tqdm(range(0, len(queries), 256), desc=f"RRF fusion ({split_name})"):
            e = min(s + 256, len(queries))
            dense_topk = torch.topk(torch.matmul(q_embs[s:e], corpus_gpu.T), k=200, dim=-1).indices.cpu().numpy()
            for i in range(e - s):
                qi = s + i
                rrf = {}
                for rank, r in enumerate(dense_topk[i]):
                    rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (60 + rank + 1)
                for rank, r in enumerate(bm25_rows[qi]):
                    rrf[int(r)] = rrf.get(int(r), 0.0) + 1.0 / (60 + rank + 1)
                ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:50]
                sc = np.array([x[1] for x in ranked], dtype=np.float32)
                top50_rows[qi, : len(ranked)] = [x[0] for x in ranked]
                top50_scores[qi, : len(ranked)] = (sc - sc.min()) / (sc.max() - sc.min() + 1e-8)

        np.savez_compressed(f"{OUT_DIR}/{split_name}_hop1_rrf.npz", rows=top50_rows, scores=top50_scores)


if __name__ == "__main__":
    run()