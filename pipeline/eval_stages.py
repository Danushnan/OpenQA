import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval import greedy_kdpp_select, MultiHop2DPPRetriever
from train_hop2 import ResidualHop2Predictor

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIGS = [
    ("Row 3: Residual + Null-Hop", dict(use_kdpp_hop1=False, use_null_hop=True, use_2dpp_pruning=False)),
    ("Row 4: + Hop-1 k-DPP (B=8)", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=False)),
    ("Row 5: + Closed-Form 2-DPP", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True)),
]


@torch.inference_mode()
def trace_query_funnel( retriever, zq, cand_rows_np, cand_scores_np, gold_rows):
    zq_f = zq.to(DEVICE).float()
    cand_rows = torch.tensor(cand_rows_np, dtype=torch.long, device=DEVICE)
    cand_scores = torch.tensor(cand_scores_np, dtype=torch.float32, device=DEVICE)
    cand_embs = retriever.corpus_embs[cand_rows].float()

    in_s1_pool = gold_rows.issubset(cand_rows.tolist())

    if retriever.use_kdpp_hop1:
        seed_idx = greedy_kdpp_select(cand_embs, cand_scores, k=retriever.B, gamma=1.0)
    else:
        seed_idx = list(range(min(retriever.B, cand_rows.size(0))))
    seed_rows = cand_rows[seed_idx]
    seed_embs = cand_embs[seed_idx]
    has_1_anchor = len(gold_rows & set(seed_rows.tolist())) >= 1

    if retriever.use_null_hop:
        null_emb = torch.zeros((1, 1024), device=DEVICE, dtype=torch.float32)
        hop1_inputs = torch.cat([seed_embs, null_emb], dim=0)
    else:
        hop1_inputs = seed_embs

    zq_exp = zq_f.unsqueeze(0).expand_as(hop1_inputs)
    z_hat_p2 = retriever.hop2_model(zq_exp, hop1_inputs).to(torch.float16)

    target_corpus = (
        retriever.corpus_embs[retriever.subset_rows]
        if retriever.subset_rows is not None
        else retriever.corpus_embs
    )
    hop2_sims = z_hat_p2 @ target_corpus.T
    _, top_idx = torch.topk(hop2_sims, k=retriever.M, dim=-1)
    top_rows = retriever.subset_rows[top_idx] if retriever.subset_rows is not None else top_idx

    pool_rows = torch.unique(torch.cat([cand_rows, top_rows.reshape(-1)]))
    in_s2_union = gold_rows.issubset(pool_rows.tolist())

    num_pool = pool_rows.size(0)
    pool_embs = retriever.corpus_embs[pool_rows].float()

    r1_map = torch.zeros(num_pool, device=DEVICE, dtype=torch.float32)
    cand_matches = pool_rows.unsqueeze(1) == cand_rows.unsqueeze(0)
    has_cand = cand_matches.any(dim=1)
    r1_map[has_cand] = cand_scores[cand_matches.float().argmax(dim=1)[has_cand]]

    dense_sim = pool_embs @ zq_f
    dense_norm = (dense_sim - dense_sim.min()) / (dense_sim.max() - dense_sim.min() + 1e-8)
    r1_map = torch.where(has_cand, r1_map, 0.5 * dense_norm)

    hop2_mat = z_hat_p2.float() @ pool_embs.T
    hop2_mat = (hop2_mat - hop2_mat.min()) / (hop2_mat.max() - hop2_mat.min() + 1e-8)

    null_idx = retriever.B if retriever.use_null_hop else 0
    seed_assign = torch.full((num_pool,), null_idx, dtype=torch.long, device=DEVICE)
    seed_matches = pool_rows.unsqueeze(1) == seed_rows.unsqueeze(0)
    is_seed = seed_matches.any(dim=1)
    seed_assign[is_seed] = seed_matches.float().argmax(dim=1)[is_seed]

    pair_rel = r1_map.unsqueeze(1) + retriever.alpha * hop2_mat[seed_assign]
    if not retriever.use_null_hop:
        pair_rel[~is_seed] = -1e9

    if retriever.use_2dpp_pruning:
        cos_sim = pool_embs @ pool_embs.T
        pair_scores = pair_rel * torch.clamp(1.0 - cos_sim**2, min=0.0)
    else:
        pair_scores = pair_rel

    pair_scores.fill_diagonal_(-1e9)
    i_best, j_best = divmod(int(torch.argmax(pair_scores)), num_pool)
    top2_rows = {int(pool_rows[i_best]), int(pool_rows[j_best])}

    return {
        "s1_top50_both": in_s1_pool,
        "s1_seed8_anchor": has_1_anchor,
        "s2_union_both": in_s2_union,
        "s3_top2_both": gold_rows.issubset(top2_rows),
    }


@torch.inference_mode()
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    tuned_path = ARTIFACTS_DIR / "tuned_config.json"
    alpha = json.loads(tuned_path.read_text(encoding="utf-8")).get("alpha", 1.25) if tuned_path.exists() else 1.25

    corpus_embs = torch.load(ARTIFACTS_DIR / "corpus_embs.pt", weights_only=True)
    dev_q_embs = torch.load(ARTIFACTS_DIR / "dev_q_embs.pt", weights_only=True)
    dev_rrf = np.load(ARTIFACTS_DIR / "dev_hop1_rrf.npz")

    model = ResidualHop2Predictor(dim=1024, use_residual=True)
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "residual_hop2_mlp.pt", map_location=DEVICE, weights_only=True))

    valid_queries = [q for q in dev_q if len(q["gold_rows"]) == 2]
    n_valid = len(valid_queries)
    results = {}

    print(f"Funnel audit (N={n_valid}, alpha={alpha})")
    for name, flags in CONFIGS:
        retriever = MultiHop2DPPRetriever(corpus_embs, model, B=8, M=10, alpha=alpha, **flags)
        counts = {"s1_top50_both": 0, "s1_seed8_anchor": 0, "s2_union_both": 0, "s3_top2_both": 0}

        for q in valid_queries:
            idx = q["idx"]
            flags_hit = trace_query_funnel(
                retriever,
                dev_q_embs[idx],
                dev_rrf["rows"][idx],
                dev_rrf["scores"][idx],
                set(q["gold_rows"]),
            )
            for k, hit in flags_hit.items():
                counts[k] += int(hit)

        pcts = {k: v / n_valid * 100.0 for k, v in counts.items()}
        pcts["s3_retention_given_in_union"] = (counts["s3_top2_both"] / max(counts["s2_union_both"], 1)) * 100.0
        results[name] = pcts

        print(
            f"{name} | S1_pool={pcts['s1_top50_both']:.2f}% | S1_seed={pcts['s1_seed8_anchor']:.2f}% | "
            f"S2_union={pcts['s2_union_both']:.2f}% | S3_top2={pcts['s3_top2_both']:.2f}% | "
            f"ret={pcts['s3_retention_given_in_union']:.2f}%"
        )

    out_path = RESULTS_DIR / "funnel_retention.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()