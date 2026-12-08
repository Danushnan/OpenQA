import json
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from metrics import compute_retrieval_stats
from retrieval import MultiHop2DPPRetriever
from train_hop2 import ResidualHop2Predictor

ART_DIR = Path("artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_neural_retriever(
    retriever: MultiHop2DPPRetriever,
    dev_q: list[dict],
    dev_q_embs: torch.Tensor,
    rrf_rows: np.ndarray,
    rrf_scores: np.ndarray,
) -> tuple[dict[str, float], dict[int, list[int]]]:
    latencies_ms = []
    pred_map: dict[int, list[int]] = {}

    for q in tqdm(dev_q, desc="Retrieving", leave=False):
        idx = q["idx"]
        t0 = time.perf_counter()
        top_pair, _ = retriever.retrieve_single(
            dev_q_embs[idx], rrf_rows[idx], rrf_scores[idx]
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_map[idx] = top_pair

    stats = compute_retrieval_stats(dev_q, pred_map)
    stats["Stage2_3_ms"] = float(np.mean(latencies_ms))
    return stats, pred_map


@torch.inference_mode()
def main():
    with open(ART_DIR / "dev_queries.json") as f:
        dev_q = json.load(f)
    with open(ART_DIR / "dev_500_ids.json") as f:
        dev_500_set = set(json.load(f))

    tuned_path = ART_DIR / "tuned_config.json"
    alpha = json.load(open(tuned_path))["alpha"] if tuned_path.exists() else 0.85

    corpus_embs = torch.load(ART_DIR / "corpus_embs.pt")
    dev_q_embs = torch.load(ART_DIR / "dev_q_embs.pt")
    rrf = np.load(ART_DIR / "dev_hop1_rrf.npz")
    rrf_rows, rrf_scores = rrf["rows"], rrf["scores"]

    saved_preds: dict[str, dict[int, list[int]]] = {}
    retrieval_summary = {
        "alpha": alpha,
        "core_baselines": {},
        "ablation_table": {},
        "scaling_curve": {},
    }

    print("=== Core Retrieval Baselines (Full Dev N=7,405 & Dev-500) ===")
    corpus_gpu = corpus_embs.to(DEVICE)
    q_gpu = dev_q_embs.to(DEVICE)
    dense_preds: dict[int, list[int]] = {}

    t0 = time.perf_counter()
    for s in range(0, len(dev_q), 256):
        e = min(s + 256, len(dev_q))
        sims = torch.matmul(q_gpu[s:e], corpus_gpu.T)
        top5 = torch.topk(sims, k=5, dim=-1).indices.cpu().numpy()
        for i in range(e - s):
            dense_preds[s + i] = top5[i].tolist()
    dense_ms = (time.perf_counter() - t0) * 1000.0 / len(dev_q)

    dense_full = compute_retrieval_stats(dev_q, dense_preds)
    dense_500 = compute_retrieval_stats(dev_q, dense_preds, dev_500_set)
    saved_preds["Dense-Only"] = dense_preds
    retrieval_summary["core_baselines"]["Dense-Only"] = {
        "full": dense_full,
        "dev_500": dense_500,
        "latency_ms_per_q": float(dense_ms),
    }
    print(
        f"Dense-Only | Full R@2: {dense_full['all_R@2']:.2f}% | R@5: {dense_full['all_R@5']:.2f}% "
        f"| PairEM: {dense_full['all_PairEM']:.2f}% | Dev-500 PairEM: {dense_500['all_PairEM']:.2f}% "
        f"| {dense_ms:.2f} ms/q"
    )

    hybrid_preds = {q["idx"]: rrf_rows[q["idx"], :5].tolist() for q in dev_q}
    hybrid_full = compute_retrieval_stats(dev_q, hybrid_preds)
    hybrid_500 = compute_retrieval_stats(dev_q, hybrid_preds, dev_500_set)
    saved_preds["1. Hybrid Baseline (Top-2 RRF)"] = hybrid_preds
    retrieval_summary["core_baselines"]["Hybrid RRF"] = {
        "full": hybrid_full,
        "dev_500": hybrid_500,
    }
    print(
        f"Hybrid RRF | Full R@2: {hybrid_full['all_R@2']:.2f}% | R@5: {hybrid_full['all_R@5']:.2f}% "
        f"| PairEM: {hybrid_full['all_PairEM']:.2f}% | Dev-500 PairEM: {hybrid_500['all_PairEM']:.2f}%"
    )

    print(f"\n=== 5-Row Controlled Ablation Matrix (Full 500k Pool, N=7,405, alpha={alpha}) ===")
    res_model = ResidualHop2Predictor(dim=1024, use_residual=True)
    res_model.load_state_dict(torch.load(ART_DIR / "residual_hop2_mlp.pt", map_location=DEVICE))

    cat_model = ResidualHop2Predictor(dim=1024, use_residual=False)
    cat_model.load_state_dict(torch.load(ART_DIR / "concat_hop2_mlp.pt", map_location=DEVICE))

    ablation_specs = [
        ("1. Hybrid Baseline (Top-2 RRF)", None, None),
        ("2. + Concat Hop-2 MLP [zq, zp1]", cat_model, dict(use_kdpp_hop1=False, use_null_hop=False, use_2dpp_pruning=False)),
        ("3. + Residual Diff & Null-Hop", res_model, dict(use_kdpp_hop1=False, use_null_hop=True, use_2dpp_pruning=False)),
        ("4. + Diverse Hop-1 k-DPP (B=8)", res_model, dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=False)),
        ("5. + Closed-Form 2-DPP (Full)", res_model, dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True)),
    ]

    for row_name, mdl, kwargs in ablation_specs:
        if mdl is None:
            stats = dict(hybrid_full, Stage2_3_ms=0.0)
        else:
            retriever = MultiHop2DPPRetriever(corpus_embs, mdl, B=8, M=10, alpha=alpha, **kwargs)
            stats, preds = run_neural_retriever(retriever, dev_q, dev_q_embs, rrf_rows, rrf_scores)
            saved_preds[row_name] = preds

        retrieval_summary["ablation_table"][row_name] = stats
        print(
            f"{row_name:34s} | All R@2: {stats['all_R@2']:.2f}% | All PairEM: {stats['all_PairEM']:.2f}% "
            f"| Bridge PairEM: {stats['bridge_PairEM']:.2f}% | Comp PairEM: {stats['comparison_PairEM']:.2f}% "
            f"| Stage 2-3: {stats['Stage2_3_ms']:.2f} ms/q"
        )

    with open(ART_DIR / "dev_ablation_preds.json", "w") as f:
        json.dump({k: {str(qi): v for qi, v in p.items()} for k, p in saved_preds.items()}, f)

    print("\n=== Corpus Scaling Curve: 60k Subset vs. 500k Full Pool ===")
    with open(ART_DIR / "dev_60k_rows.json") as f:
        dev_60k_list = json.load(f)
    dev_60k_set = set(dev_60k_list)
    dev_60k_tensor = torch.tensor(dev_60k_list, dtype=torch.long)

    rrf_60k_rows = np.zeros_like(rrf_rows)
    rrf_60k_scores = np.zeros_like(rrf_scores)
    for i in range(len(dev_q)):
        valid = [(r, s) for r, s in zip(rrf_rows[i], rrf_scores[i]) if int(r) in dev_60k_set]
        for j, (r, s) in enumerate(valid[:50]):
            rrf_60k_rows[i, j] = r
            rrf_60k_scores[i, j] = s

    hybrid_60k_preds = {q["idx"]: rrf_60k_rows[q["idx"], :5].tolist() for q in dev_q}
    hybrid_60k_stats = compute_retrieval_stats(dev_q, hybrid_60k_preds)
    hybrid_delta = hybrid_full["all_PairEM"] - hybrid_60k_stats["all_PairEM"]
    retrieval_summary["scaling_curve"]["Hybrid Baseline (Row 1)"] = {
        "60k": hybrid_60k_stats,
        "500k": hybrid_full,
        "delta_pair_em": float(hybrid_delta),
    }
    print(
        f"{'Hybrid Baseline (Row 1)':26s} | 60k PairEM: {hybrid_60k_stats['all_PairEM']:.2f}% -> "
        f"500k PairEM: {hybrid_full['all_PairEM']:.2f}% (Delta: {hybrid_delta:+.2f}%)"
    )

    for mode_label, use_2dpp, row_key in [
        ("Additive Beam (Row 4)", False, "4. + Diverse Hop-1 k-DPP (B=8)"),
        ("Closed-Form 2-DPP (Row 5)", True, "5. + Closed-Form 2-DPP (Full)"),
    ]:
        ret_60k = MultiHop2DPPRetriever(
            corpus_embs, res_model, B=8, M=10, alpha=alpha,
            use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=use_2dpp,
            subset_rows=dev_60k_tensor,
        )
        stats_60k, _ = run_neural_retriever(ret_60k, dev_q, dev_q_embs, rrf_60k_rows, rrf_60k_scores)
        stats_500k = compute_retrieval_stats(dev_q, saved_preds[row_key])
        delta = stats_500k["all_PairEM"] - stats_60k["all_PairEM"]
        retrieval_summary["scaling_curve"][mode_label] = {
            "60k": stats_60k,
            "500k": stats_500k,
            "delta_pair_em": float(delta),
        }
        print(
            f"{mode_label:26s} | 60k PairEM: {stats_60k['all_PairEM']:.2f}% -> "
            f"500k PairEM: {stats_500k['all_PairEM']:.2f}% (Delta: {delta:+.2f}%)"
        )

    with open(ART_DIR / "eval_retrieval_results.json", "w") as f:
        json.dump(retrieval_summary, f, indent=2)

    md_lines = [
        f"# Retrieval Ablation & Scaling Results (N={len(dev_q)}, alpha={alpha})\n",
        "## 5-Row Controlled Ablation Matrix (500k Pool)\n",
        "| System | All R@2 (%) | All PairEM (%) | Bridge PairEM (%) | Comp PairEM (%) | Stage 2-3 (ms/q) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row_name, m in retrieval_summary["ablation_table"].items():
        md_lines.append(
            f"| {row_name} | {m['all_R@2']:.2f} | {m['all_PairEM']:.2f} | "
            f"{m['bridge_PairEM']:.2f} | {m['comparison_PairEM']:.2f} | {m['Stage2_3_ms']:.2f} |"
        )
    md_lines.append("\n## Corpus Scaling Curve (60k vs. 500k)\n")
    md_lines.append("| System | 60k PairEM (%) | 500k PairEM (%) | Delta (%) |")
    md_lines.append("| :--- | :---: | :---: | :---: |")
    for label, sc in retrieval_summary["scaling_curve"].items():
        md_lines.append(
            f"| {label} | {sc['60k']['all_PairEM']:.2f} | {sc['500k']['all_PairEM']:.2f} | {sc['delta_pair_em']:+.2f} |"
        )

    with open(ART_DIR / "eval_retrieval_table.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print("Saved retrieval results -> artifacts/eval_retrieval_results.json & artifacts/eval_retrieval_table.md")


if __name__ == "__main__":
    main()