import json
from pathlib import Path
import sys
import time
import argparse
import numpy as np
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import compute_retrieval_stats
from retrieval import MultiHop2DPPRetriever
from train_hop2 import ResidualHop2Predictor

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ablation = [
    ("1. Hybrid Baseline (Top-2 RRF)", None, None),
    ("2. + Concat Hop-2 MLP [zq, zp1]", "cat", dict(use_kdpp_hop1=False, use_null_hop=False, use_2dpp_pruning=False)),
    ("3. + Residual Diff & Null-Hop", "res", dict(use_kdpp_hop1=False, use_null_hop=True, use_2dpp_pruning=False)),
    ("4. + Diverse Hop-1 k-DPP (B=8)", "res", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=False)),
    ("5. + Closed-Form 2-DPP (Full)", "res", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True)),
]


def run_retriever(retriever, dev_q, dev_q_embs, rrf_rows, rrf_scores,):
    latencies_ms = []
    pred_map = {}

    for q in tqdm(dev_q, desc="Retrieving", leave=False):
        idx = q["idx"]
        t0 = time.perf_counter()
        top_pair, _ = retriever.retrieve_single(dev_q_embs[idx], rrf_rows[idx], rrf_scores[idx])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_map[idx] = top_pair

    stats = compute_retrieval_stats(dev_q, pred_map)
    stats["Stage2_3_ms"] = float(np.mean(latencies_ms))
    return stats, pred_map


def eval_dense_baseline(dev_q, dev_q_embs, corpus_embs, dev_500_set, batch_size=256):
    corpus_gpu = corpus_embs.to(DEVICE)
    q_gpu = dev_q_embs.to(DEVICE)
    preds = {}

    t0 = time.perf_counter()
    for start in range(0, len(dev_q), batch_size):
        end = min(start + batch_size, len(dev_q))
        sims = q_gpu[start:end] @ corpus_gpu.T
        top5 = torch.topk(sims, k=5, dim=-1).indices.cpu().numpy()
        for offset in range(end - start):
            preds[start + offset] = top5[offset].tolist()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(dev_q)

    return preds, {
        "full": compute_retrieval_stats(dev_q, preds),
        "dev_500": compute_retrieval_stats(dev_q, preds, dev_500_set),
        "latency_ms_per_q": float(elapsed_ms),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Retrieval Evaluation")
    parser.add_argument("--only-main", action="store_true", help="Evaluate only Row 5 (+ Closed-Form 2-DPP)")
    args = parser.parse_args()

    global ablation
    if args.only_main:
        ablation = [("5. + Closed-Form 2-DPP (Full)", "res", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True))]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    dev_500_set = set(json.loads((ARTIFACTS_DIR / "dev_500_ids.json").read_text(encoding="utf-8"))) if (ARTIFACTS_DIR / "dev_500_ids.json").exists() else set()

    tuned_path = ARTIFACTS_DIR / "tuned_config.json"
    alpha = json.loads(tuned_path.read_text(encoding="utf-8"))["alpha"] if tuned_path.exists() else 0.85

    corpus_embs = torch.load(ARTIFACTS_DIR / "corpus_embs.pt", weights_only=True)
    dev_q_embs = torch.load(ARTIFACTS_DIR / "dev_q_embs.pt", weights_only=True)
    rrf = np.load(ARTIFACTS_DIR / "dev_hop1_rrf.npz")
    rrf_rows, rrf_scores = rrf["rows"], rrf["scores"]

    res_model = ResidualHop2Predictor(dim=1024, use_residual=True)
    res_model.load_state_dict(torch.load(ARTIFACTS_DIR / "residual_hop2_mlp.pt", map_location=DEVICE, weights_only=True))

    models = {"res": res_model}
    if not args.only_main:
        cat_model = ResidualHop2Predictor(dim=1024, use_residual=False)
        cat_model.load_state_dict(torch.load(ARTIFACTS_DIR / "concat_hop2_mlp.pt", map_location=DEVICE, weights_only=True))
        models["cat"] = cat_model

    saved_preds = {}
    summary = {
        "alpha": alpha,
        "core_baselines": {},
        "ablation_table": {},
        "scaling_curve": {},
    }

    if not args.only_main:
        dense_preds, dense_info = eval_dense_baseline(dev_q, dev_q_embs, corpus_embs, dev_500_set)
        saved_preds["Dense-Only"] = dense_preds
        summary["core_baselines"]["Dense-Only"] = dense_info
        print(
            f"Dense-Only | R@2: {dense_info['full']['all_R@2']:.2f}% | "
            f"PairEM: {dense_info['full']['all_PairEM']:.2f}% | {dense_info['latency_ms_per_q']:.2f} ms/q"
        )

        hybrid_preds = {q["idx"]: rrf_rows[q["idx"], :5].tolist() for q in dev_q}
        hybrid_full = compute_retrieval_stats(dev_q, hybrid_preds)
        hybrid_500 = compute_retrieval_stats(dev_q, hybrid_preds, dev_500_set)
        saved_preds["1. Hybrid Baseline (Top-2 RRF)"] = hybrid_preds
        summary["core_baselines"]["Hybrid RRF"] = {"full": hybrid_full, "dev_500": hybrid_500}
        print(f"Hybrid RRF | R@2: {hybrid_full['all_R@2']:.2f}% | PairEM: {hybrid_full['all_PairEM']:.2f}%")

    for row_name, model_key, kwargs in ablation:
        if model_key is None:
            stats = {**hybrid_full, "Stage2_3_ms": 0.0}
        else:
            retriever = MultiHop2DPPRetriever(corpus_embs, models[model_key], B=8, M=10, alpha=alpha, **kwargs)
            stats, preds = run_retriever(retriever, dev_q, dev_q_embs, rrf_rows, rrf_scores)
            saved_preds[row_name] = preds
        summary["ablation_table"][row_name] = stats
        print(
            f"{row_name}: R@2={stats['all_R@2']:.2f}%, PairEM={stats['all_PairEM']:.2f}%, "
            f"Stage2-3={stats['Stage2_3_ms']:.2f} ms/q"
        )

    preds_path = ARTIFACTS_DIR / "dev_ablation_preds.json"
    preds_path.write_text(
        json.dumps({k: {str(qi): v for qi, v in p.items()} for k, p in saved_preds.items()}),
        encoding="utf-8",
    )

    out_path = RESULTS_DIR / "eval_retrieval_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON results to {out_path}")

if __name__ == "__main__":
    main()