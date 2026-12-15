import json
from pathlib import Path
import sys

import numpy as np
import torch

from eval_retrieval import ARTIFACTS_DIR, DEVICE, RESULTS_DIR, ROOT_DIR, run_retriever

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from metrics import compute_retrieval_stats
from retrieval import MultiHop2DPPRetriever
from train_hop2 import ResidualHop2Predictor

SCALING_MODES = [
    ("Row 4", False, "Row 4 full"),
    ("Row 5", True, "Row 5 full)"),
]




def build_60k_rrf(dev_q, rrf_rows, rrf_scores, keep_set):
    rows_60k = np.zeros_like(rrf_rows)
    scores_60k = np.zeros_like(rrf_scores)
    for i in range(len(dev_q)):
        valid = [(r, s) for r, s in zip(rrf_rows[i], rrf_scores[i]) if int(r) in keep_set][:50]
        for j, (r, s) in enumerate(valid):
            rows_60k[i, j] = r
            scores_60k[i, j] = s
    return rows_60k, scores_60k

@torch.inference_mode()
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    t_path = ARTIFACTS_DIR / "tuned_config.json"
    alpha = json.loads(t_path.read_text(encoding="utf-8"))["alpha"] if t_path.exists() else 0.85

    corpus_embs = torch.load(ARTIFACTS_DIR / "corpus_embs.pt", weights_only=True)
    dev_q_embs = torch.load(ARTIFACTS_DIR / "dev_q_embs.pt", weights_only=True)
    rrf = np.load(ARTIFACTS_DIR / "dev_hop1_rrf.npz")
    rrf_rows, rrf_scores = rrf["rows"], rrf["scores"]

    res_model = ResidualHop2Predictor(dim=1024, use_residual=True)
    res_model.load_state_dict(torch.load(ARTIFACTS_DIR / "residual_hop2_mlp.pt", map_location=DEVICE, weights_only=True))

    raw_preds = json.loads((ARTIFACTS_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))
    saved_preds = {k: {int(qi): rows for qi, rows in p.items()} for k, p in raw_preds.items()}

    dev_60k_list = json.loads((ARTIFACTS_DIR / "dev_60k_rows.json").read_text(encoding="utf-8"))
    dev_60k_tensor = torch.tensor(dev_60k_list, dtype=torch.long)
    rrf_60k_rows, rrf_60k_scores = build_60k_rrf(dev_q, rrf_rows, rrf_scores, set(dev_60k_list))

    scaling_curve = {}

    h500k_p = saved_preds["1. Hybrid Baseline (Top-2 RRF)"]
    h500k_s = compute_retrieval_stats(dev_q, h500k_p)
    h60k_p = {q["idx"]: rrf_60k_rows[q["idx"], :5].tolist() for q in dev_q}
    h60k_s = compute_retrieval_stats(dev_q, h60k_p)
    scaling_curve["Hybrid Baseline (Row 1)"] = {
        "60k": h60k_s,
        "500k": h500k_s,
        "delta_pair_em": float(h500k_s["all_PairEM"] - h60k_s["all_PairEM"]),
    }

    for mode_label, use_2dpp, row_key in SCALING_MODES:
        ret_60k = MultiHop2DPPRetriever(corpus_embs, res_model, B=8, M=10, alpha=alpha, use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=use_2dpp, subset_rows=dev_60k_tensor)
        s_60k, _ = run_retriever(ret_60k, dev_q, dev_q_embs, rrf_60k_rows, rrf_60k_scores)
        s_500k = compute_retrieval_stats(dev_q, saved_preds[row_key])
        delta = float(s_500k["all_PairEM"] - s_60k["all_PairEM"])
        scaling_curve[mode_label] = {
            "60k": s_60k,
            "500k": s_500k,
            "delta_pair_em": delta,
        }
        print(f"{mode_label} | 60k->500k PairEM delta: {delta:+.2f}%")

    out_path = RESULTS_DIR / "eval_retrieval_results.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"alpha": alpha}
    summary["scaling_curve"] = scaling_curve
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated scaling curve in {out_path}")

if __name__ == "__main__":
    main()