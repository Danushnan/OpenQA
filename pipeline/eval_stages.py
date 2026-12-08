import json
from pathlib import Path
import numpy as np
import torch

from retrieval import MultiHop2DPPRetriever, greedy_kdpp_select
from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.inference_mode()
def trace_funnel_single(
    retriever: MultiHop2DPPRetriever,
    zq: torch.Tensor,
    hop1_cand_rows: np.ndarray,
    hop1_rrf_scores: np.ndarray,
    gold_rows: set[int],
) -> dict[str, bool]:
    zq_f = zq.to(DEVICE).float()
    cand_rows_t = torch.tensor(hop1_cand_rows, dtype=torch.long, device=DEVICE)
    cand_scores_t = torch.tensor(hop1_rrf_scores, dtype=torch.float32, device=DEVICE)
    cand_embs_f = retriever.corpus_embs[cand_rows_t].float()

    s1_pool = set(cand_rows_t.tolist())
    in_s1_pool = gold_rows.issubset(s1_pool)

    if retriever.use_kdpp_hop1:
        seed_local_idx = greedy_kdpp_select(cand_embs_f, cand_scores_t, k=retriever.B, gamma=1.0)
    else:
        seed_local_idx = list(range(min(retriever.B, cand_rows_t.size(0))))
    seed_rows = cand_rows_t[seed_local_idx]
    seed_embs = cand_embs_f[seed_local_idx]
    s1_seeds = set(seed_rows.tolist())
    has_1_anchor = len(gold_rows & s1_seeds) >= 1

    if retriever.use_null_hop:
        null_emb = torch.zeros((1, 1024), device=DEVICE, dtype=torch.float32)
        hop1_inputs = torch.cat([seed_embs, null_emb], dim=0)
    else:
        hop1_inputs = seed_embs

    zq_exp = zq_f.unsqueeze(0).expand_as(hop1_inputs)
    z_hat_p2 = retriever.hop2_model(zq_exp, hop1_inputs).to(torch.float16)

    if retriever.subset_rows is not None:
        sub_corpus = retriever.corpus_embs[retriever.subset_rows]
        hop2_sims = torch.matmul(z_hat_p2, sub_corpus.T)
        _, top_sub_idx = torch.topk(hop2_sims, k=retriever.M, dim=-1)
        top_rows = retriever.subset_rows[top_sub_idx]
    else:
        hop2_sims = torch.matmul(z_hat_p2, retriever.corpus_embs.T)
        _, top_rows = torch.topk(hop2_sims, k=retriever.M, dim=-1)

    pool_rows = torch.unique(torch.cat([cand_rows_t, top_rows.reshape(-1)]))
    s2_union = set(pool_rows.tolist())
    in_s2_union = gold_rows.issubset(s2_union)

    P = pool_rows.size(0)
    pool_embs = retriever.corpus_embs[pool_rows].float()

    r1_map = torch.zeros(P, device=DEVICE, dtype=torch.float32)
    matches = pool_rows.unsqueeze(1) == cand_rows_t.unsqueeze(0)
    has_match = matches.any(dim=1)
    r1_map[has_match] = cand_scores_t[matches.float().argmax(dim=1)[has_match]]
    dense_q_sim = torch.matmul(pool_embs, zq_f)
    dense_norm = (dense_q_sim - dense_q_sim.min()) / (dense_q_sim.max() - dense_q_sim.min() + 1e-8)
    r1_map = torch.where(has_match, r1_map, 0.5 * dense_norm)

    hop2_matrix = torch.matmul(z_hat_p2.float(), pool_embs.T)
    hop2_matrix = (hop2_matrix - hop2_matrix.min()) / (hop2_matrix.max() - hop2_matrix.min() + 1e-8)

    null_idx = retriever.B if retriever.use_null_hop else 0
    seed_assign = torch.full((P,), null_idx, dtype=torch.long, device=DEVICE)
    seed_matches = pool_rows.unsqueeze(1) == seed_rows.unsqueeze(0)
    is_seed = seed_matches.any(dim=1)
    seed_assign[is_seed] = seed_matches.float().argmax(dim=1)[is_seed]

    pair_rel = r1_map.unsqueeze(1) + retriever.alpha * hop2_matrix[seed_assign]
    if not retriever.use_null_hop:
        pair_rel[~is_seed] = -1e9

    if retriever.use_2dpp_pruning:
        cos_sim = torch.matmul(pool_embs, pool_embs.T)
        pair_scores = pair_rel * torch.clamp(1.0 - cos_sim ** 2, min=0.0)
    else:
        pair_scores = pair_rel

    pair_scores.fill_diagonal_(-1e9)
    best_flat = int(torch.argmax(pair_scores).item())
    i_best, j_best = divmod(best_flat, P)
    top2_rows = [int(pool_rows[i_best].item()), int(pool_rows[j_best].item())]
    in_s3_top2 = gold_rows.issubset(set(top2_rows))

    return {
        "s1_top50_both": in_s1_pool,
        "s1_seed8_anchor": has_1_anchor,
        "s2_union_both": in_s2_union,
        "s3_top2_both": in_s3_top2,
    }


def main():
    with open(ART_DIR / "dev_queries.json") as f:
        dev_q = json.load(f)
    with open(ART_DIR / "tuned_config.json") as f:
        alpha = json.load(f).get("alpha", 1.25)

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt")
    dev_q_embs = torch.load(ART_DIR / "dev_q_embs.pt")
    dev_rrf = np.load(ART_DIR / "dev_hop1_rrf.npz")

    model = ResidualHop2Predictor(dim=1024, use_residual=True)
    model.load_state_dict(torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE))

    configs = [
        ("Row 3: Residual + Null-Hop", dict(use_kdpp_hop1=False, use_null_hop=True, use_2dpp_pruning=False)),
        ("Row 4: + Hop-1 k-DPP (B=8)", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=False)),
        ("Row 5: + Closed-Form 2-DPP", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True)),
    ]

    valid_queries = [q for q in dev_q if len(q["gold_rows"]) == 2]
    N = len(valid_queries)
    results = {}

    header = (
        f"{'Config':28s} | {'S1 Top-50 (Both)':16s} | {'S1 Seed-8 (>=1)':15s} "
        f"| {'S2 Union ~130 (Both)':20s} | {'S3 Top-2 (PairEM)':17s} | {'S3 Retention':12s}"
    )
    print(f"Running Full-Dev Retrieval Funnel Audit (N={N}, alpha={alpha})...\n")
    print(header)
    print("-" * len(header))

    for name, flags in configs:
        retriever = MultiHop2DPPRetriever(corpus_embs, model, B=8, M=10, alpha=alpha, **flags)
        counts = {"s1_top50_both": 0, "s1_seed8_anchor": 0, "s2_union_both": 0, "s3_top2_both": 0}

        for q in valid_queries:
            idx = q["idx"]
            st = trace_funnel_single(
                retriever,
                dev_q_embs[idx],
                dev_rrf["rows"][idx],
                dev_rrf["scores"][idx],
                set(q["gold_rows"]),
            )
            for k, v in st.items():
                counts[k] += int(v)

        pcts = {k: v / N * 100.0 for k, v in counts.items()}
        retention = (counts["s3_top2_both"] / max(counts["s2_union_both"], 1)) * 100.0
        pcts["s3_retention_given_in_union"] = retention
        results[name] = pcts

        print(
            f"{name:28s} | {pcts['s1_top50_both']:15.2f}% | {pcts['s1_seed8_anchor']:14.2f}% "
            f"| {pcts['s2_union_both']:19.2f}% | {pcts['s3_top2_both']:16.2f}% | {retention:11.2f}%"
        )

    with open(ART_DIR / "funnel_retention.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved -> artifacts/funnel_retention.json")


if __name__ == "__main__":
    main()