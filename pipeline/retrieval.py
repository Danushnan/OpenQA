import json
from pathlib import Path
import numpy as np
import torch

from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def greedy_kdpp_select(
    cand_embs: torch.Tensor,
    rel_scores: torch.Tensor,
    k: int = 8,
    gamma: float = 1.0,
) -> list[int]:
    """Greedy MAP inference for k-DPP over K=50 candidates via incremental orthogonalization."""
    N, D = cand_embs.shape
    k = min(k, N)
    weights = torch.clamp(rel_scores, min=1e-6).pow(gamma)
    orth_basis = torch.zeros((k, D), device=cand_embs.device, dtype=cand_embs.dtype)
    marginal_gains = (weights ** 2).clone()
    selected = []

    for step in range(k):
        best_idx = int(torch.argmax(marginal_gains).item())
        selected.append(best_idx)
        marginal_gains[best_idx] = -1.0

        v = cand_embs[best_idx].clone()
        if step > 0:
            proj = torch.matmul(orth_basis[:step], v)
            v = v - torch.matmul(proj, orth_basis[:step])
        norm_v = torch.norm(v)
        if norm_v > 1e-6:
            v = v / norm_v
            orth_basis[step] = v
            dots = torch.matmul(cand_embs, v)
            marginal_gains = marginal_gains * torch.clamp(1.0 - dots ** 2, min=0.0)
            marginal_gains[selected] = -1.0

    return selected


class MultiHop2DPPRetriever:
    def __init__(
        self,
        corpus_embs: torch.Tensor,
        hop2_model: ResidualHop2Predictor,
        B: int = 8,
        M: int = 10,
        alpha: float = 0.85,
        use_kdpp_hop1: bool = True,
        use_null_hop: bool = True,
        use_2dpp_pruning: bool = True,
        subset_rows: torch.Tensor | None = None,
    ):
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
    def retrieve_single(
        self,
        zq: torch.Tensor,
        hop1_cand_rows: np.ndarray,
        hop1_rrf_scores: np.ndarray,
    ) -> tuple[list[int], float]:
        zq_f = zq.to(DEVICE).float()
        cand_rows_t = torch.tensor(hop1_cand_rows, dtype=torch.long, device=DEVICE)
        cand_scores_t = torch.tensor(hop1_rrf_scores, dtype=torch.float32, device=DEVICE)
        cand_embs_f = self.corpus_embs[cand_rows_t].float()  

        if self.use_kdpp_hop1:
            seed_local_idx = greedy_kdpp_select(cand_embs_f, cand_scores_t, k=self.B, gamma=1.0)
        else:
            seed_local_idx = list(range(min(self.B, cand_rows_t.size(0))))

        seed_rows = cand_rows_t[seed_local_idx]    
        seed_embs = cand_embs_f[seed_local_idx]    

        if self.use_null_hop:
            null_emb = torch.zeros((1, 1024), device=DEVICE, dtype=torch.float32)
            hop1_inputs = torch.cat([seed_embs, null_emb], dim=0) 
        else:
            hop1_inputs = seed_embs  

        zq_exp = zq_f.unsqueeze(0).expand_as(hop1_inputs)
        z_hat_p2 = self.hop2_model(zq_exp, hop1_inputs).to(torch.float16)

        if self.subset_rows is not None:
            sub_corpus = self.corpus_embs[self.subset_rows]
            hop2_sims = torch.matmul(z_hat_p2, sub_corpus.T)
            _, top_sub_idx = torch.topk(hop2_sims, k=self.M, dim=-1)
            top_rows = self.subset_rows[top_sub_idx]
        else:
            hop2_sims = torch.matmul(z_hat_p2, self.corpus_embs.T)
            _, top_rows = torch.topk(hop2_sims, k=self.M, dim=-1)

        pool_rows = torch.unique(torch.cat([cand_rows_t, top_rows.reshape(-1)]))  
        P = pool_rows.size(0)
        pool_embs = self.corpus_embs[pool_rows].float() 

        r1_map = torch.zeros(P, device=DEVICE, dtype=torch.float32)
        matches = pool_rows.unsqueeze(1) == cand_rows_t.unsqueeze(0)
        has_match = matches.any(dim=1)
        r1_map[has_match] = cand_scores_t[matches.float().argmax(dim=1)[has_match]]
        dense_q_sim = torch.matmul(pool_embs, zq_f)
        dense_norm = (dense_q_sim - dense_q_sim.min()) / (dense_q_sim.max() - dense_q_sim.min() + 1e-8)
        r1_map = torch.where(has_match, r1_map, 0.5 * dense_norm)

        hop2_matrix = torch.matmul(z_hat_p2.float(), pool_embs.T) 
        hop2_matrix = (hop2_matrix - hop2_matrix.min()) / (hop2_matrix.max() - hop2_matrix.min() + 1e-8)

        null_idx = self.B if self.use_null_hop else 0
        seed_assign = torch.full((P,), null_idx, dtype=torch.long, device=DEVICE)
        seed_matches = pool_rows.unsqueeze(1) == seed_rows.unsqueeze(0)
        is_seed = seed_matches.any(dim=1)
        seed_assign[is_seed] = seed_matches.float().argmax(dim=1)[is_seed]

        pair_rel = r1_map.unsqueeze(1) + self.alpha * hop2_matrix[seed_assign] 

        if not self.use_null_hop:
            pair_rel[~is_seed] = -1e9

        if self.use_2dpp_pruning:
            cos_sim = torch.matmul(pool_embs, pool_embs.T)
            pair_scores = pair_rel * torch.clamp(1.0 - cos_sim ** 2, min=0.0)
        else:
            pair_scores = pair_rel

        pair_scores.fill_diagonal_(-1e9)
        best_flat = int(torch.argmax(pair_scores).item())
        i_best, j_best = divmod(best_flat, P)
        return [int(pool_rows[i_best].item()), int(pool_rows[j_best].item())], float(pair_scores[i_best, j_best].item())


def tune_alpha_on_train_val():
    with open(ART_DIR / "train_queries.json") as f:
        train_q = json.load(f)
    with open(ART_DIR / "train_val_500_ids.json") as f:
        train_val_ids = json.load(f)

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt")
    train_q_embs = torch.load(ART_DIR / "train_q_embs.pt")
    train_rrf = np.load(ART_DIR / "train_hop1_rrf.npz")

    model = ResidualHop2Predictor(dim=1024, use_residual=True)
    model.load_state_dict(torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE))
    retriever = MultiHop2DPPRetriever(corpus_embs, model, B=8, M=10, alpha=0.85)

    best_alpha, best_em = 0.85, -1.0
    for a in [0.25, 0.5, 0.75, 0.85, 1.0, 1.25]:
        retriever.alpha = a
        hits, valid = 0, 0
        for idx in train_val_ids:
            gold = set(train_q[idx]["gold_rows"])
            if len(gold) < 2:
                continue
            valid += 1
            pred, _ = retriever.retrieve_single(train_q_embs[idx], train_rrf["rows"][idx], train_rrf["scores"][idx])
            if gold.issubset(set(pred)):
                hits += 1
        em = hits / max(valid, 1) * 100.0
        print(f"Alpha={a:.2f} -> Train-Val 500 Pair EM: {em:.2f}%")
        if em > best_em:
            best_em, best_alpha = em, a

    with open(ART_DIR / "tuned_config.json", "w") as f:
        json.dump({"alpha": best_alpha, "train_val_pair_em": best_em}, f, indent=2)
    print(f"Locked optimal alpha={best_alpha} from train_val_500_ids.json")


if __name__ == "__main__":
    tune_alpha_on_train_val()