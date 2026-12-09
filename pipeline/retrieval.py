import json
from pathlib import Path

import numpy as np
import torch

from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def greedy_kdpp(cand_embs: torch.Tensor, rel_scores: torch.Tensor, k: int = 8, gamma: float = 1.0):
    n_cands, dim = cand_embs.shape
    k = min(k, n_cands)
    weights = torch.clamp(rel_scores, min=1e-6).pow(gamma)
    orth_basis = torch.zeros((k, dim), device=cand_embs.device, dtype=cand_embs.dtype)
    m_gains = weights.square()
    selected: list[int] = []

    for step in range(k):
        best_idx = int(torch.argmax(m_gains))
        selected.append(best_idx)
        m_gains[best_idx] = -1.0

        vec = cand_embs[best_idx].clone()
        if step > 0:
            proj = orth_basis[:step] @ vec
            vec = vec - proj @ orth_basis[:step]
        norm = torch.norm(vec)
        if norm > 1e-6:
            vec = vec / norm
            orth_basis[step] = vec
            dots = cand_embs @ vec
            m_gains = m_gains * torch.clamp(1.0 - dots.square(), min=0.0)
            m_gains[selected] = -1.0

    return selected


class MultiHop2DPPRetriever:
    def __init__(
        self, corpus_embs, hop2_model, B = 8, M = 10, alpha = 0.85, use_kdpp_hop1 = True, use_null_hop = True, use_2dpp_pruning = True,subset_rows = None):
        self.corpus_embs = corpus_embs.to(DEVICE)
        self.hop2_model = hop2_model.to(DEVICE).eval()
        self.B = B
        self.M = M
        self.alpha = alpha
        self.use_kdpp_hop1 = use_kdpp_hop1
        self.use_null_hop = use_null_hop
        self.use_2dpp_pruning = use_2dpp_pruning
        self.subset_rows = subset_rows.to(DEVICE) if subset_rows is not None else None

    @torch.inference_mode()
    def retrieve_single( self, zq, hop1_cand_rows, hop1_rrf_scores):
        zq_f = zq.to(DEVICE).float()
        cand_rows = torch.tensor(hop1_cand_rows, dtype=torch.long, device=DEVICE)
        cand_scores = torch.tensor(hop1_rrf_scores, dtype=torch.float32, device=DEVICE)
        cand_embs = self.corpus_embs[cand_rows].float()

        if self.use_kdpp_hop1:
            seed_idx = greedy_kdpp(cand_embs, cand_scores, k=self.B, gamma=1.0)
        else:
            seed_idx = list(range(min(self.B, cand_rows.size(0))))

        seed_rows = cand_rows[seed_idx]
        seed_embs = cand_embs[seed_idx]

        if self.use_null_hop:
            null_emb = torch.zeros((1, 1024), device=DEVICE, dtype=torch.float32)
            hop1_inputs = torch.cat([seed_embs, null_emb], dim=0)
        else:
            hop1_inputs = seed_embs

        zq_exp = zq_f.unsqueeze(0).expand_as(hop1_inputs)
        z_hat_p2 = self.hop2_model(zq_exp, hop1_inputs).to(torch.float16)

        target_corpus = (
            self.corpus_embs[self.subset_rows]
            if self.subset_rows is not None
            else self.corpus_embs
        )
        hop2_sims = z_hat_p2 @ target_corpus.T
        _, top_idx = torch.topk(hop2_sims, k=self.M, dim=-1)
        top_rows = self.subset_rows[top_idx] if self.subset_rows is not None else top_idx

        pool_rows = torch.unique(torch.cat([cand_rows, top_rows.reshape(-1)]))
        num_pool = pool_rows.size(0)
        pool_embs = self.corpus_embs[pool_rows].float()

        r1_map = torch.zeros(num_pool, device=DEVICE, dtype=torch.float32)
        cand_matches = pool_rows.unsqueeze(1) == cand_rows.unsqueeze(0)
        has_cand = cand_matches.any(dim=1)
        r1_map[has_cand] = cand_scores[cand_matches.float().argmax(dim=1)[has_cand]]

        dense_sim = pool_embs @ zq_f
        dense_norm = (dense_sim - dense_sim.min()) / (dense_sim.max() - dense_sim.min() + 1e-8)
        r1_map = torch.where(has_cand, r1_map, 0.5 * dense_norm)

        hop2_mat = z_hat_p2.float() @ pool_embs.T
        hop2_mat = (hop2_mat - hop2_mat.min()) / (hop2_mat.max() - hop2_mat.min() + 1e-8)

        null_idx = self.B if self.use_null_hop else 0
        seed_assign = torch.full((num_pool,), null_idx, dtype=torch.long, device=DEVICE)
        seed_matches = pool_rows.unsqueeze(1) == seed_rows.unsqueeze(0)
        is_seed = seed_matches.any(dim=1)
        seed_assign[is_seed] = seed_matches.float().argmax(dim=1)[is_seed]

        pair_rel = r1_map.unsqueeze(1) + self.alpha * hop2_mat[seed_assign]
        if not self.use_null_hop:
            pair_rel[~is_seed] = -1e9

        if self.use_2dpp_pruning:
            cos_sim = pool_embs @ pool_embs.T
            pair_scores = pair_rel * torch.clamp(1.0 - cos_sim.square(), min=0.0)
        else:
            pair_scores = pair_rel

        pair_scores.fill_diagonal_(-1e9)
        i_best, j_best = divmod(int(torch.argmax(pair_scores)), num_pool)
        return [int(pool_rows[i_best]), int(pool_rows[j_best])], float(pair_scores[i_best, j_best])


def tune_alpha():
    train_q = json.loads((ART_DIR / "train_queries.json").read_text(encoding="utf-8"))
    val_ids = json.loads((ART_DIR / "train_val_500_ids.json").read_text(encoding="utf-8"))

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt", weights_only=True)
    train_q_embs = torch.load(ART_DIR / "train_q_embs.pt", weights_only=True)
    train_rrf = np.load(ART_DIR / "train_hop1_rrf.npz")

    model = ResidualHop2Predictor(dim=1024, use_residual=True)
    model.load_state_dict(torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE, weights_only=True))
    retriever = MultiHop2DPPRetriever(corpus_embs, model, B=8, M=10, alpha=0.85)

    best_alpha, best_em = 0.85, -1.0
    for alpha in [0.25, 0.5, 0.75, 0.85, 1.0, 1.25]:
        retriever.alpha = alpha
        hits = valid = 0
        for idx in val_ids:
            gold = set(train_q[idx]["gold_rows"])
            if len(gold) < 2:
                continue
            valid += 1
            pred, _ = retriever.retrieve_single(train_q_embs[idx], train_rrf["rows"][idx], train_rrf["scores"][idx])
            if gold.issubset(pred):
                hits += 1
        em = hits / max(valid, 1) * 100.0
        print(f"alpha={alpha:.2f} -> PairEM={em:.2f}%")
        if em > best_em:
            best_em, best_alpha = em, alpha

    out_path = ART_DIR / "tuned_config.json"
    out_path.write_text(json.dumps({"alpha": best_alpha, "train_val_pair_em": best_em}, indent=2), encoding="utf-8")
    print(f"Saved alpha={best_alpha} to {out_path}")


if __name__ == "__main__":
    tune_alpha()