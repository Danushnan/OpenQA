import json
import re
from pathlib import Path

import numpy as np
import torch

from retrieval import greedy_kdpp_select
from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
RESULTS_DIR = Path("results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "and",
    "or", "is", "was", "were", "are", "be", "been", "by", "as", "that",
    "which", "who", "whom", "whose", "what", "when", "where", "why", "how",
    "did", "do", "does", "from", "into", "about", "both", "same", "between",
}


def content_tokens(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def get_title(doc):
    if doc.get("title"):
        return doc["title"].strip()
    raw = doc.get("raw_doc", "")
    if raw.startswith("Title: "):
        return raw.split("\n", 1)[0].removeprefix("Title: ").strip()
    return "Unknown"

def find_twin_dist(dev_q, id2doc, corpus_embs, row4_preds, row5_preds, top_k=5):
    """Find cases where additive beam collapsed onto duplicate/near-duplicate docs."""
    matches = []
    for q in dev_q:
        q_key = str(q["idx"])
        gold = set(q["gold_rows"])
        if len(gold) != 2 or q_key not in row4_preds or q_key not in row5_preds:
            continue

        p4, p5 = row4_preds[q_key][:2], row5_preds[q_key][:2]
        if not gold.issubset(p5) or gold.issubset(p4):
            continue

        t0, t1 = get_title(id2doc[p4[0]]).lower(), get_title(id2doc[p4[1]]).lower()
        cos_4 = float(torch.dot(corpus_embs[p4[0]].float(), corpus_embs[p4[1]].float()))
        cos_5 = float(torch.dot(corpus_embs[p5[0]].float(), corpus_embs[p5[1]].float()))

        same_title = (t0 == t1) and (t0 != "unknown")
        if same_title or cos_4 >= 0.82:
            matches.append((same_title, cos_4 - cos_5, q, p4, p5, cos_4, cos_5))

    matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
    examples = [
        {
            "qid": q["qid"],
            "type": q["type"],
            "question": q["question"],
            "answer": q["answer"],
            "same_title_collapse": same_t,
            "row4_cos": round(c4, 4),
            "row4_docs": [id2doc[p4[0]], id2doc[p4[1]]],
            "row5_cos": round(c5, 4),
            "row5_docs": [id2doc[p5[0]], id2doc[p5[1]]],
        }
        for same_t, _, q, p4, p5, c4, c5 in matches[:top_k]
    ]
    return {"total_found": len(matches), "top_examples": examples}


def find_zero(dev_q, id2doc, rrf_rows, row1_preds, row5_preds, top_k=5):
    """Find bridge questions where the 2nd hop had zero lexical overlap with the query."""
    matches = []
    for q in dev_q:
        if q["type"] != "bridge":
            continue
        idx, q_key = q["idx"], str(q["idx"])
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
            if not (q_toks & bridge_toks) and g_bridge not in hop1_pool and g_other in hop1_pool:
                matches.append((q, g_other, g_bridge))
                break

    examples = [
        {
            "qid": q["qid"],
            "question": q["question"],
            "answer": q["answer"],
            "hop1_anchor": id2doc[p1_gold],
            "hop2_bridge": id2doc[p2_gold],
        }
        for q, p1_gold, p2_gold in matches[:top_k]
    ]
    return {"total_found": len(matches), "top_examples": examples}


@torch.inference_mode()
def find_comp_fail(dev_q, id2doc, corpus_embs, dev_q_embs, rrf_rows, rrf_scores, row5_preds, top_k=5):
    """Error analysis: long bridge passages missed despite retrieving the 1st hop."""
    model = ResidualHop2Predictor(dim=1024, use_residual=True).to(DEVICE).eval()
    state = torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    corpus_gpu = corpus_embs.to(DEVICE)

    matches = []
    for q in dev_q:
        if q["type"] != "bridge":
            continue
        idx, q_key = q["idx"], str(q["idx"])
        gold = list(q["gold_rows"])
        if len(gold) != 2 or q_key not in row5_preds or set(gold).issubset(row5_preds[q_key][:2]):
            continue

        cand_rows = torch.tensor(rrf_rows[idx], dtype=torch.long, device=DEVICE)
        cand_scores = torch.tensor(rrf_scores[idx], dtype=torch.float32, device=DEVICE)
        seed_local = greedy_kdpp_select(corpus_gpu[cand_rows].float(), cand_scores, k=8, gamma=1.0)
        seed_rows = set(cand_rows[seed_local].cpu().tolist())

        hits = [g for g in gold if g in seed_rows]
        misses = [g for g in gold if g not in seed_rows]
        if len(hits) != 1 or len(misses) != 1:
            continue

        p1_hit, p2_miss = hits[0], misses[0]
        word_len = len(id2doc[p2_miss]["raw_doc"].split())
        if word_len < 90:
            continue

        zq = dev_q_embs[idx].to(DEVICE).float().unsqueeze(0)
        zp1 = corpus_gpu[p1_hit].float().unsqueeze(0)
        z_hat = model(zq, zp1).to(torch.float16)

        sims = (z_hat @ corpus_gpu.T)[0]
        target_sim = float(sims[p2_miss])
        rank_p2 = int((sims > sims[p2_miss]).sum()) + 1

        if rank_p2 > 10:
            matches.append((word_len, rank_p2, q, p1_hit, p2_miss, target_sim))

    matches.sort(key=lambda x: x[0], reverse=True)
    examples = [
        {
            "qid": q["qid"],
            "question": q["question"],
            "answer": q["answer"],
            "p2_word_len": wlen,
            "hop2_rank": h2_rank,
            "hop2_cos_sim": round(sim_val, 4),
            "hop1_seed_hit": id2doc[p1_hit],
            "hop2_missed_target": id2doc[p2_miss],
        }
        for wlen, h2_rank, q, p1_hit, p2_miss, sim_val in matches[:top_k]
    ]
    return {"total_found": len(matches), "top_examples": examples}


def print_report(summary):
    c1 = summary["case_1_twin_distractor"]
    print(f"\n[Case 1: Twin-Distractor Rescue] {c1['total_found']} found")
    for ex in c1["top_examples"]:
        print(f"  {ex['qid']} | same_title={ex['same_title_collapse']} | cos: {ex['row4_cos']:.3f} -> {ex['row5_cos']:.3f}")
        print(f"    Q: {ex['question']}")

    c2 = summary["case_2_zero_overlap_bridge"]
    print(f"\n[Case 2: Zero-Overlap Bridge] {c2['total_found']} found")
    for ex in c2["top_examples"]:
        print(f"  {ex['qid']} | Q: {ex['question']}")

    c3 = summary["case_3_compression_failure"]
    print(f"\n[Case 3: Compression Failure] {c3['total_found']} found")
    for ex in c3["top_examples"]:
        print(f"  {ex['qid']} | len={ex['p2_word_len']}w | rank=#{ex['hop2_rank']} (cos={ex['hop2_cos_sim']:.3f})")
        print(f"    Q: {ex['question']}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    id2doc = json.loads((ART_DIR / "id2doc.json").read_text(encoding="utf-8"))
    dev_q = json.loads((ART_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    all_preds = json.loads((ART_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt", weights_only=True)
    dev_q_embs = torch.load(ART_DIR / "dev_q_embs.pt", weights_only=True)
    rrf = np.load(ART_DIR / "dev_hop1_rrf.npz")

    row1 = all_preds["1. Hybrid Baseline (Top-2 RRF)"]
    row4 = all_preds["4. + Diverse Hop-1 k-DPP (B=8)"]
    row5 = all_preds["5. + Closed-Form 2-DPP (Full)"]

    summary = {
        "case_1_twin_distractor": find_twin_dist(dev_q, id2doc, corpus_embs, row4, row5),
        "case_2_zero_overlap_bridge": find_zero(dev_q, id2doc, rrf["rows"], row1, row5),
        "case_3_compression_failure": find_comp_fail(
            dev_q, id2doc, corpus_embs, dev_q_embs, rrf["rows"], rrf["scores"], row5
        ),
    }

    out_json = RESULTS_DIR / "case_studies.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_report(summary)
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()