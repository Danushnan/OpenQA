import json
from pathlib import Path
import random
import sys

import bm25s
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import Stemmer
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from faiss_store import FaissStore

DB_PATH = REPO_ROOT / "faiss_db"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RRF_K = 60


def resolve_row( title, sentences, id_to_row, title_to_rows, id2doc):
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


def unpack_store(db_path):
    id_to_row = {}
    title_to_rows = {}
    id2doc = []
    vec_chunks = []

    with FaissStore.open(str(db_path)) as store:
        for ids, docs, vectors, metas in tqdm(store.iter_batches(10000), desc="Unpacking DB"):
            vec_chunks.append(np.asarray(vectors, dtype=np.float16))
            for doc_id, doc_str, meta in zip(ids, docs, metas):
                row = len(id2doc)
                title = (meta or {}).get("title", "").strip()
                id_to_row[str(doc_id)] = row
                title_to_rows.setdefault(title.lower(), []).append(row)
                id2doc.append({"row": row, "id": str(doc_id), "title": title, "raw_doc": doc_str})

    corpus_embs = torch.from_numpy(np.vstack(vec_chunks))
    return corpus_embs, id2doc, id_to_row, title_to_rows


def fuse_rrf(dense_idx, bm25_idx, top_n = 50):
    scores_by_row = {}
    for rank, r in enumerate(dense_idx):
        scores_by_row[int(r)] = scores_by_row.get(int(r), 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, r in enumerate(bm25_idx):
        scores_by_row[int(r)] = scores_by_row.get(int(r), 0.0) + 1.0 / (RRF_K + rank + 1)

    ranked = sorted(scores_by_row.items(), key=lambda item: item[1], reverse=True)[:top_n]
    rows = np.array([r for r, _ in ranked], dtype=np.int32)
    raw_scores = np.array([s for _, s in ranked], dtype=np.float32)
    norm_scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)
    return rows, norm_scores


def process_split( split_name, hf_split, encoder, corpus_gpu, bm25, stemmer, id_to_row, title_to_rows, id2doc, rng):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split)
    queries = []
    pool_rows = set()

    for idx, row in enumerate(tqdm(ds, desc=f"Aligning {split_name}")):
        ctx_map = {}
        for t, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            r = resolve_row(t, sents, id_to_row, title_to_rows, id2doc)
            if r is not None:
                ctx_map[t.strip()] = r
                pool_rows.add(r)

        gold_rows = [
            ctx_map[t.strip()]
            for t in set(row["supporting_facts"]["title"])
            if t.strip() in ctx_map
        ]
        queries.append({
            "idx": idx,
            "qid": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "type": row["type"],
            "gold_rows": gold_rows,
        })

    (ARTIFACTS_DIR / f"{split_name}_queries.json").write_text(json.dumps(queries), encoding="utf-8")
    sorted_pool = sorted(pool_rows)
    (ARTIFACTS_DIR / f"{split_name}_pool_rows.json").write_text(json.dumps(sorted_pool), encoding="utf-8")

    bridge_idx = [q["idx"] for q in queries if q["type"] == "bridge"]
    comp_idx = [q["idx"] for q in queries if q["type"] == "comparison"]
    sampled_500 = sorted(
        rng.sample(bridge_idx, min(400, len(bridge_idx)))
        + rng.sample(comp_idx, min(100, len(comp_idx)))
    )

    if split_name == "train":
        (ARTIFACTS_DIR / "train_val_500_ids.json").write_text(json.dumps(sampled_500), encoding="utf-8")
    else:
        (ARTIFACTS_DIR / "dev_60k_rows.json").write_text(json.dumps(sorted_pool[:60000]), encoding="utf-8")
        (ARTIFACTS_DIR / "dev_500_ids.json").write_text(json.dumps(sampled_500), encoding="utf-8")

    q_texts = [q["question"] for q in queries]
    with torch.inference_mode():
        q_embs = encoder.encode(q_texts, batch_size=256, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=True,).to(torch.float16)
    torch.save(q_embs.cpu(), ARTIFACTS_DIR / f"{split_name}_q_embs.pt")

    bm25_rows, _ = bm25.retrieve(bm25s.tokenize(q_texts, stopwords="en", stemmer=stemmer), k=200)
    top50_rows = np.zeros((len(queries), 50), dtype=np.int32)
    top50_scores = np.zeros((len(queries), 50), dtype=np.float32)

    for start in tqdm(range(0, len(queries), 256), desc=f"RRF fusion ({split_name})"):
        end = min(start + 256, len(queries))
        dense_topk = torch.topk(q_embs[start:end] @ corpus_gpu.T, k=200, dim=-1).indices.cpu().numpy()
        for offset in range(end - start):
            qi = start + offset
            r_top, s_top = fuse_rrf(dense_topk[offset], bm25_rows[qi], top_n=50)
            top50_rows[qi, : len(r_top)] = r_top
            top50_scores[qi, : len(s_top)] = s_top

    np.savez_compressed(ARTIFACTS_DIR / f"{split_name}_hop1_rrf.npz", rows=top50_rows, scores=top50_scores)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    corpus_embs, id2doc, id_to_row, title_to_rows = unpack_store(DB_PATH)
    torch.save(corpus_embs, ARTIFACTS_DIR / "corpus_embs.pt")
    (ARTIFACTS_DIR / "id2doc.json").write_text(json.dumps(id2doc), encoding="utf-8")

    stemmer = Stemmer.Stemmer("english")
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize([d["raw_doc"] for d in id2doc], stopwords="en", stemmer=stemmer))
    bm25.save(str(ARTIFACTS_DIR / "bm25s_index"))

    encoder = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device=DEVICE,
        model_kwargs={"torch_dtype": torch.float16},
    )
    corpus_gpu = corpus_embs.to(DEVICE)

    for split_name, hf_split in [("dev", "validation"), ("train", "train")]:
        process_split(split_name, hf_split, encoder, corpus_gpu, bm25, stemmer, id_to_row, title_to_rows, id2doc, rng)


if __name__ == "__main__":
    main()