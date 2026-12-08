import json
import re
import sys
from pathlib import Path
import numpy as np
import torch
from retrieval import greedy_kdpp_select
from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "and",
    "or", "is", "was", "were", "are", "be", "been", "by", "as", "that",
    "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
    "did", "do", "does", "from", "into", "about", "both", "same", "between",
}


class TeeLogger:
    def __init__(self, filepath: Path):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def content_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def get_doc_title(doc: dict) -> str:
    if doc.get("title"):
        return doc["title"].strip()
    raw = doc.get("raw_doc", "")
    if raw.startswith("Title: "):
        return raw.split("\n", 1)[0].replace("Title: ", "", 1).strip()
    return "Unknown"


def format_doc_summary(row_idx: int, id2doc: list[dict], max_chars: int = 240) -> str:
    doc = id2doc[row_idx]
    title = get_doc_title(doc)
    snippet = doc["raw_doc"].replace("\n", " ")
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars] + "..."
    return f"[Row {row_idx} | Title: {title}] {snippet}"


def extract_case_1_twin_distractor(
    dev_q: list[dict],
    id2doc: list[dict],
    corpus_embs: torch.Tensor,
    row4_preds: dict[str, list[int]],
    row5_preds: dict[str, list[int]],
    top_k: int = 5,
) -> dict:
    print("\n" + "=" * 80)
    print("CASE STUDY 1: Twin-Distractor Beam Collapse Rescued by Closed-Form 2-DPP")
    print("=" * 80)

    matches = []
    for q in dev_q:
        q_key = str(q["idx"])
        gold = set(q["gold_rows"])
        if len(gold) != 2 or q_key not in row4_preds or q_key not in row5_preds:
            continue

        p4 = row4_preds[q_key][:2]
        p5 = row5_preds[q_key][:2]

        if not gold.issubset(set(p5)) or gold.issubset(set(p4)):
            continue

        t0 = get_doc_title(id2doc[p4[0]]).lower()
        t1 = get_doc_title(id2doc[p4[1]]).lower()
        cos_4 = float(torch.dot(corpus_embs[p4[0]].float(), corpus_embs[p4[1]].float()).item())
        cos_5 = float(torch.dot(corpus_embs[p5[0]].float(), corpus_embs[p5[1]].float()).item())

        same_title = (t0 == t1) and (t0 != "unknown")
        if same_title or cos_4 >= 0.82:
            matches.append((same_title, cos_4 - cos_5, q, p4, p5, cos_4, cos_5))

    matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
    print(f"Found {len(matches)} qualifying twin-distractor rescue cases. Showing top {min(top_k, len(matches))}:\n")

    exported = []
    for rank, (same_t, _, q, p4, p5, c4, c5) in enumerate(matches[:top_k], 1):
        print(f"--- Candidate 1.{rank} (QID: {q['qid']} | Type: {q['type']} | Same-Title Collapse: {same_t}) ---")
        print(f"Question : {q['question']}")
        print(f"Answer   : {q['answer']}")
        print(f"Row 4 (Additive Beam) -> Pair cos(p1, p2) = {c4:.3f} [FAIL]:")
        print(f"  1) {format_doc_summary(p4[0], id2doc)}")
        print(f"  2) {format_doc_summary(p4[1], id2doc)}")
        print(f"Row 5 (2-DPP Pruning) -> Pair cos(p1, p2) = {c5:.3f} [SUCCESS]:")
        print(f"  1) {format_doc_summary(p5[0], id2doc)}")
        print(f"  2) {format_doc_summary(p5[1], id2doc)}\n")
        exported.append({
            "qid": q["qid"],
            "type": q["type"],
            "question": q["question"],
            "answer": q["answer"],
            "same_title_collapse": same_t,
            "row4_cos": c4,
            "row4_docs": [id2doc[p4[0]], id2doc[p4[1]]],
            "row5_cos": c5,
            "row5_docs": [id2doc[p5[0]], id2doc[p5[1]]],
        })

    return {"total_found": len(matches), "top_examples": exported}


def extract_case_2_zero_overlap_bridge(
    dev_q: list[dict],
    id2doc: list[dict],
    rrf_rows: np.ndarray,
    row1_preds: dict[str, list[int]],
    row5_preds: dict[str, list[int]],
    top_k: int = 5,
) -> dict:
    print("\n" + "=" * 80)
    print("CASE STUDY 2: Zero-Overlap Bridge Paragraph Rescued by Residual Hop-2")
    print("=" * 80)

    matches = []
    for q in dev_q:
        if q["type"] != "bridge":
            continue
        idx = q["idx"]
        q_key = str(idx)
        gold = list(q["gold_rows"])
        if len(gold) != 2 or q_key not in row5_preds:
            continue

        p5 = set(row5_preds[q_key][:2])
        p1_base = set(row1_preds[q_key][:2])
        if not set(gold).issubset(p5) or set(gold).issubset(p1_base):
            continue

        q_toks = content_tokens(q["question"])
        hop1_pool = set(rrf_rows[idx].tolist())

        for g_bridge in gold:
            g_other = gold[1] if g_bridge == gold[0] else gold[0]
            bridge_toks = content_tokens(id2doc[g_bridge]["raw_doc"])
            overlap = q_toks & bridge_toks
            if len(overlap) == 0 and g_bridge not in hop1_pool and g_other in hop1_pool:
                matches.append((q, g_other, g_bridge))
                break

    print(f"Found {len(matches)} zero-overlap bridge rescue cases. Showing top {min(top_k, len(matches))}:\n")
    exported = []
    for rank, (q, p1_gold, p2_gold) in enumerate(matches[:top_k], 1):
        print(f"--- Candidate 2.{rank} (QID: {q['qid']}) ---")
        print(f"Question : {q['question']}")
        print(f"Answer   : {q['answer']}")
        print(f"Hop-1 Anchor (In RRF Top-50)      : {format_doc_summary(p1_gold, id2doc)}")
        print(f"Hop-2 Bridge (0 Query Overlap)    : {format_doc_summary(p2_gold, id2doc)}\n")
        exported.append({
            "qid": q["qid"],
            "question": q["question"],
            "answer": q["answer"],
            "hop1_anchor": id2doc[p1_gold],
            "hop2_bridge": id2doc[p2_gold],
        })

    return {"total_found": len(matches), "top_examples": exported}


@torch.inference_mode()
def extract_case_3_compression_failure(
    dev_q: list[dict],
    id2doc: list[dict],
    corpus_embs: torch.Tensor,
    dev_q_embs: torch.Tensor,
    rrf_rows: np.ndarray,
    rrf_scores: np.ndarray,
    row5_preds: dict[str, list[int]],
    top_k: int = 5,
) -> dict:
    print("\n" + "=" * 80)
    print("CASE STUDY 3: Single-Vector Compression Failure (Negative Result Analysis)")
    print("=" * 80)

    model = ResidualHop2Predictor(dim=1024, use_residual=True).to(DEVICE).eval()
    model.load_state_dict(torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE))
    corpus_gpu = corpus_embs.to(DEVICE)

    matches = []
    for q in dev_q:
        if q["type"] != "bridge":
            continue
        idx = q["idx"]
        q_key = str(idx)
        gold = list(q["gold_rows"])
        if len(gold) != 2 or q_key not in row5_preds:
            continue

        p5 = set(row5_preds[q_key][:2])
        if set(gold).issubset(p5):
            continue

        cand_rows = torch.tensor(rrf_rows[idx], dtype=torch.long, device=DEVICE)
        cand_scores = torch.tensor(rrf_scores[idx], dtype=torch.float32, device=DEVICE)
        cand_embs = corpus_gpu[cand_rows].float()
        seed_local = greedy_kdpp_select(cand_embs, cand_scores, k=8, gamma=1.0)
        seed_rows = set(cand_rows[seed_local].cpu().tolist())

        hits = [g for g in gold if g in seed_rows]
        misses = [g for g in gold if g not in seed_rows]
        if len(hits) == 1 and len(misses) == 1:
            p1_hit, p2_miss = hits[0], misses[0]
            word_len = len(id2doc[p2_miss]["raw_doc"].split())
            if word_len < 90:
                continue

            zq = dev_q_embs[idx].to(DEVICE).float().unsqueeze(0)
            zp1 = corpus_gpu[p1_hit].float().unsqueeze(0)
            z_hat = model(zq, zp1).to(torch.float16)
            sims = torch.matmul(z_hat, corpus_gpu.T)[0]
            target_sim = float(sims[p2_miss].item())
            rank_p2 = int((sims > sims[p2_miss]).sum().item()) + 1

            if rank_p2 > 10:
                matches.append((word_len, rank_p2, q, p1_hit, p2_miss, target_sim))

    matches.sort(key=lambda x: x[0], reverse=True)
    print(f"Found {len(matches)} single-vector compression failure cases. Showing top {min(top_k, len(matches))}:\n")

    exported = []
    for rank, (wlen, h2_rank, q, p1_hit, p2_miss, sim_val) in enumerate(matches[:top_k], 1):
        print(f"--- Candidate 3.{rank} (QID: {q['qid']} | p2* Length: {wlen} words | Hop-2 Rank: #{h2_rank}) ---")
        print(f"Question : {q['question']}")
        print(f"Answer   : {q['answer']}")
        print(f"Hop-1 Seed Hit (Stage 1)          : {format_doc_summary(p1_hit, id2doc)}")
        print(f"Hop-2 Missed Target (cos={sim_val:.3f}) : {format_doc_summary(p2_miss, id2doc, max_chars=360)}\n")
        exported.append({
            "qid": q["qid"],
            "question": q["question"],
            "answer": q["answer"],
            "p2_word_len": wlen,
            "hop2_rank": h2_rank,
            "hop2_cos_sim": sim_val,
            "hop1_seed_hit": id2doc[p1_hit],
            "hop2_missed_target": id2doc[p2_miss],
        })

    return {"total_found": len(matches), "top_examples": exported}


def main():
    sys.stdout = TeeLogger(ART_DIR / "case_studies.txt")

    with open(ART_DIR / "id2doc.json") as f:
        id2doc = json.load(f)
    with open(ART_DIR / "dev_queries.json") as f:
        dev_q = json.load(f)
    with open(ART_DIR / "dev_ablation_preds.json") as f:
        all_preds = json.load(f)

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt")
    dev_q_embs = torch.load(ART_DIR / "dev_q_embs.pt")
    rrf = np.load(ART_DIR / "dev_hop1_rrf.npz")

    row1_preds = all_preds["1. Hybrid Baseline (Top-2 RRF)"]
    row4_preds = all_preds["4. + Diverse Hop-1 k-DPP (B=8)"]
    row5_preds = all_preds["5. + Closed-Form 2-DPP (Full)"]

    case_summary = {
        "case_1_twin_distractor": extract_case_1_twin_distractor(dev_q, id2doc, corpus_embs, row4_preds, row5_preds),
        "case_2_zero_overlap_bridge": extract_case_2_zero_overlap_bridge(dev_q, id2doc, rrf["rows"], row1_preds, row5_preds),
        "case_3_compression_failure": extract_case_3_compression_failure(
            dev_q, id2doc, corpus_embs, dev_q_embs, rrf["rows"], rrf["scores"], row5_preds
        ),
    }

    with open(ART_DIR / "case_studies.json", "w", encoding="utf-8") as f:
        json.dump(case_summary, f, indent=2)
    print("Saved case studies -> artifacts/case_studies.txt & artifacts/case_studies.json")


if __name__ == "__main__":
    main()