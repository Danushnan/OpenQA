import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ResidualHop2Predictor(nn.Module):
    """Maps [z_q, z_p1, z_q - z_p1] (3072-d) -> L2-normalized z_hat_p2 (1024-d)."""
    def __init__(self, dim: int = 1024, dropout: float = 0.1, use_residual: bool = True):
        super().__init__()
        self.use_residual = use_residual
        in_dim = dim * 3 if use_residual else dim * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        if use_residual:
            self.res_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, z_q: torch.Tensor, z_p1: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            diff = z_q - z_p1
            inp = torch.cat([z_q, z_p1, diff], dim=-1)
            out = self.net(inp) + self.res_proj(diff)
        else:
            inp = torch.cat([z_q, z_p1], dim=-1)
            out = self.net(inp)
        return F.normalize(out, p=2, dim=-1)


def extract_directed_triples(queries: list[dict], id2doc: list[dict], q_embs: torch.Tensor, corpus_embs: torch.Tensor):
    triples = []
    for q in queries:
        gold = q["gold_rows"]
        if len(gold) != 2:
            continue
        r0, r1 = gold[0], gold[1]
        d0, d1 = id2doc[r0], id2doc[r1]

        if q["type"] == "comparison":
            triples.append((q["idx"], r0, r1))
            triples.append((q["idx"], r1, r0))
        else:
            t0_in_1 = d0["title"].lower() in d1["raw_doc"].lower()
            t1_in_0 = d1["title"].lower() in d0["raw_doc"].lower()
            if t1_in_0 and not t0_in_1:
                triples.append((q["idx"], r0, r1))
            elif t0_in_1 and not t1_in_0:
                triples.append((q["idx"], r1, r0))
            else:
                zq = q_embs[q["idx"]].float()
                s0 = torch.dot(zq, corpus_embs[r0].float()).item()
                s1 = torch.dot(zq, corpus_embs[r1].float()).item()
                triples.append((q["idx"], r0, r1) if s0 >= s1 else (q["idx"], r1, r0))
    return np.array(triples, dtype=np.int32)


@torch.inference_mode()
def mine_twin_negatives(
    triples: np.ndarray,
    q_embs: torch.Tensor,
    corpus_embs: torch.Tensor,
    forbidden_rows: list[int],
    batch_size: int = 512,
) -> np.ndarray:
    corpus_gpu = corpus_embs.to(DEVICE)
    valid_mask = torch.ones(corpus_gpu.size(0), dtype=torch.bool, device=DEVICE)
    if forbidden_rows:
        valid_mask[torch.tensor(forbidden_rows, dtype=torch.long, device=DEVICE)] = False

    hard_negs = np.zeros((len(triples), 10), dtype=np.int32)
    for s in tqdm(range(0, len(triples), batch_size), desc="Mining twin distractors"):
        e = min(s + batch_size, len(triples))
        b = triples[s:e]
        zq_b = q_embs[torch.tensor(b[:, 0], dtype=torch.long)].to(DEVICE)
        zp2_b = corpus_gpu[torch.tensor(b[:, 2], dtype=torch.long)]
        probe = F.normalize(0.5 * zq_b + 0.5 * zp2_b, dim=-1).to(torch.float16)

        sims = torch.matmul(probe, corpus_gpu.T)
        sims[:, ~valid_mask] = -1e4
        for i in range(e - s):
            sims[i, b[i, 1]] = -1e4
            sims[i, b[i, 2]] = -1e4

        hard_negs[s:e] = torch.topk(sims, k=10, dim=-1).indices.cpu().numpy()
    return hard_negs


class Hop2Dataset(Dataset):
    def __init__(self, triples: np.ndarray, hard_negs: np.ndarray):
        self.triples = triples
        self.hard_negs = hard_negs

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        q_id, p1_id, p2_id = self.triples[idx]
        neg_ids = np.random.choice(self.hard_negs[idx], size=4, replace=False)
        return q_id, p1_id, p2_id, neg_ids


@torch.inference_mode()
def eval_val_recall(model: ResidualHop2Predictor, val_triples: np.ndarray, q_gpu: torch.Tensor, c_gpu: torch.Tensor) -> float:
    """Evaluates Hop-2 Recall@10 on held-out train_val triples (never touches dev)."""
    model.eval()
    hits, total = 0, len(val_triples)
    for s in range(0, total, 512):
        b = val_triples[s : s + 512]
        zq = q_gpu[torch.tensor(b[:, 0], device=DEVICE)]
        zp1 = c_gpu[torch.tensor(b[:, 1], device=DEVICE)]
        z_hat = model(zq, zp1)
        sims = torch.matmul(z_hat, c_gpu.T)

        for i in range(len(b)):
            sims[i, b[i, 1]] = -1e4
        top10 = torch.topk(sims, k=10, dim=-1).indices.cpu().numpy()
        for i in range(len(b)):
            if b[i, 2] in top10[i]:
                hits += 1
    return hits / max(total, 1) * 100.0


def train_variant(
    use_residual: bool,
    save_name: str,
    fit_triples: np.ndarray,
    fit_negs: np.ndarray,
    val_triples: np.ndarray,
    q_gpu: torch.Tensor,
    c_gpu: torch.Tensor,
    epochs: int = 12,
    batch_size: int = 512,
):
    loader = DataLoader(Hop2Dataset(fit_triples, fit_negs), batch_size=batch_size, shuffle=True, drop_last=True)
    model = ResidualHop2Predictor(dim=1024, dropout=0.1, use_residual=use_residual).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    temperature = 0.05

    best_val_r10 = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for q_id, p1_id, p2_id, neg_ids in loader:
            zq = q_gpu[q_id.to(DEVICE)]
            zp1 = c_gpu[p1_id.to(DEVICE)]
            zp2_pos = c_gpu[p2_id.to(DEVICE)]
            zp2_neg = c_gpu[neg_ids.to(DEVICE)]

            if use_residual:
                null_mask = torch.rand(zq.size(0), 1, device=DEVICE) < 0.15
                zp1 = torch.where(null_mask, torch.zeros_like(zp1), zp1)

            z_hat = model(zq, zp1)
            in_batch_logits = torch.matmul(z_hat, zp2_pos.T) / temperature
            hard_neg_logits = torch.einsum("bd,bkd->bk", z_hat, zp2_neg) / temperature
            logits = torch.cat([in_batch_logits, hard_neg_logits], dim=-1)
            loss = F.cross_entropy(logits, torch.arange(zq.size(0), device=DEVICE))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_r10 = eval_val_recall(model, val_triples, q_gpu, c_gpu)
        print(f"[{save_name}] Epoch {epoch:02d}/{epochs} | Loss: {total_loss/len(loader):.4f} | Train-Val Hop2 R@10: {val_r10:.2f}%")
        if val_r10 > best_val_r10:
            best_val_r10 = val_r10
            torch.save(model.state_dict(), ART_DIR / save_name)

    print(f"Saved best {save_name} (Train-Val Hop2 R@10 = {best_val_r10:.2f}%)")


if __name__ == "__main__":
    with open(ART_DIR / "id2doc.json") as f:
        id2doc = json.load(f)
    with open(ART_DIR / "train_queries.json") as f:
        train_q = json.load(f)
    with open(ART_DIR / "train_val_500_ids.json") as f:
        train_val_set = set(json.load(f))
    with open(ART_DIR / "dev_pool_rows.json") as f:
        dev_pool_rows = json.load(f)

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt")
    train_q_embs = torch.load(ART_DIR / "train_q_embs.pt")

    fit_queries = [q for q in train_q if q["idx"] not in train_val_set]
    val_queries = [q for q in train_q if q["idx"] in train_val_set]

    fit_triples = extract_directed_triples(fit_queries, id2doc, train_q_embs, corpus_embs)
    val_triples = extract_directed_triples(val_queries, id2doc, train_q_embs, corpus_embs)

    val_gold_rows = [r for q in val_queries for r in q["gold_rows"]]
    forbidden = list(set(dev_pool_rows) | set(val_gold_rows))

    fit_negs = mine_twin_negatives(fit_triples, train_q_embs, corpus_embs, forbidden)
    np.savez_compressed(ART_DIR / "train_hop2_triples.npz", triples=fit_triples, hard_negs=fit_negs)

    q_gpu = train_q_embs.to(DEVICE).float()
    c_gpu = corpus_embs.to(DEVICE).float()

    train_variant(True, "residual_hop2_mlp.pt", fit_triples, fit_negs, val_triples, q_gpu, c_gpu)
    train_variant(False, "concat_hop2_mlp.pt", fit_triples, fit_negs, val_triples, q_gpu, c_gpu)