import glob
import json
import os
import sys

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from retrieval import greedy_kdpp, MultiHop2DPPRetriever
from train_hop2 import ResidualHop2Predictor

ARTIFACTS_DIR = os.path.join(ROOT_DIR, "artifacts")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIGS = [
    ("Row 3: Residual + Null-Hop", dict(use_kdpp_hop1=False, use_null_hop=True, use_2dpp_pruning=False)),
    ("Row 4: + Hop-1 k-DPP (B=8)", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=False)),
    ("Row 5: + Closed-Form 2-DPP", dict(use_kdpp_hop1=True, use_null_hop=True, use_2dpp_pruning=True)),
]

METRIC_KEYS = [
    "s1_t50b",
    "s1_sd8_anchor",
    "s2_un_b",
    #"s2_miss",
    "s3_t2_b",
    "f_s1_nsd",
    "f_s2h2_m",
    "fail_s3_rm",
]

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_qa_predictions():
    matches = sorted(glob.glob(os.path.join(RESULTS_DIR, "eval_qa_results*.json")))
    if not matches:
        return {}
    data = load_json(matches[0])
    return data.get("full_dev_predictions", data)["row5_2dpp"]

@torch.inference_mode()
def trace_query_funnel(retriever, zq, cand_rows_np, cand_scores_np, gold_rows):
    zq_f = zq.to(DEVICE).float()
    cand_rows = torch.tensor(cand_rows_np, dtype=torch.long, device=DEVICE)
    cand_scores = torch.tensor(cand_scores_np, dtype=torch.float32, device=DEVICE)
    cand_embs = retriever.corpus_embs[cand_rows].float()

    in_s1_pool = gold_rows.issubset(cand_rows.tolist())

    sd_idx = greedy_kdpp(cand_embs, cand_scores, k=retriever.B) if retriever.use_kdpp_hop1 else list(range(retriever.B))
    sd_rows = cand_rows[sd_idx]
    sd_embs = cand_embs[sd_idx]
    has_1_anchor = bool(gold_rows & set(sd_rows.tolist()))

    if retriever.use_null_hop:
        null_emb = torch.zeros((1, 1024), device=DEVICE, dtype=torch.float32)
        hop1_inputs = torch.cat([sd_embs, null_emb], dim=0)
    else:
        hop1_inputs = sd_embs

    z_hat_p2 = retriever.hop2_model(zq_f.unsqueeze(0).expand_as(hop1_inputs), hop1_inputs).to(torch.float16)
    _, top_rows = torch.topk(z_hat_p2 @ retriever.corpus_embs.T, k=retriever.M, dim=-1)

    pool_rows = torch.unique(torch.cat([cand_rows, top_rows.reshape(-1)]))
    in_s2_union = gold_rows.issubset(pool_rows.tolist())

    num_pool = pool_rows.size(0)
    pool_embs = retriever.corpus_embs[pool_rows].float()

    r1_map = torch.zeros(num_pool, device=DEVICE, dtype=torch.float32)
    cand_matches = pool_rows.unsqueeze(1) == cand_rows.unsqueeze(0)
    has_cand = cand_matches.any(dim=1)
    r1_map[has_cand] = cand_scores[cand_matches.float().argmax(dim=1)[has_cand]]

    dns_sim = pool_embs @ zq_f
    dns_norm = (dns_sim - dns_sim.min()) / (dns_sim.max() - dns_sim.min() + 1e-8)
    r1_map = torch.where(has_cand, r1_map, 0.5 * dns_norm)

    hop2_mat = z_hat_p2.float() @ pool_embs.T
    hop2_mat = (hop2_mat - hop2_mat.min()) / (hop2_mat.max() - hop2_mat.min() + 1e-8)

    null_idx = retriever.B if retriever.use_null_hop else 0
    sd_asn = torch.full((num_pool,), null_idx, dtype=torch.long, device=DEVICE)
    sd_matches = pool_rows.unsqueeze(1) == sd_rows.unsqueeze(0)
    is_sd = sd_matches.any(dim=1)
    sd_asn[is_sd] = sd_matches.float().argmax(dim=1)[is_sd]

    pair_rel = r1_map.unsqueeze(1) + retriever.alpha * hop2_mat[sd_asn]
    if not retriever.use_null_hop:
        pair_rel[~is_sd] = -1e9

    if retriever.use_2dpp_pruning:
        cos_sim = pool_embs @ pool_embs.T
        pair_scores = pair_rel * torch.clamp(1.0 - cos_sim**2, min=0.0)
    else:
        pair_scores = pair_rel

    pair_scores.fill_diagonal_(-1e9)
    i_best, j_best = divmod(int(torch.argmax(pair_scores)), num_pool)
    top2_list = [int(pool_rows[i_best]), int(pool_rows[j_best])]
    in_s3_top2 = gold_rows.issubset(top2_list)

    return {
        "s1_t50b": in_s1_pool,
        "s1_sd8_anchor": has_1_anchor,
        "s2_un_b": in_s2_union,
        "s3_t2_b": in_s3_top2,
        "f_s1_nsd": not has_1_anchor,
        "f_s2h2_m": has_1_anchor and not in_s2_union,
        "fail_s3_rm": in_s2_union and not in_s3_top2,
        "top2_rows": top2_list,
    }

@torch.inference_mode()
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    dev_q = load_json(os.path.join(ARTIFACTS_DIR, "dev_queries.json"))
    id2doc = load_json(os.path.join(ARTIFACTS_DIR, "id2doc.json"))
    qa_preds_r5 = load_qa_predictions()
    alpha = load_json(os.path.join(ARTIFACTS_DIR, "tuned_config.json"))["alpha"]

    corpus_embs = torch.load(os.path.join(ARTIFACTS_DIR, "corpus_embs.pt"), weights_only=True)
    dev_q_embs = torch.load(os.path.join(ARTIFACTS_DIR, "dev_q_embs.pt"), weights_only=True)
    dev_rrf = np.load(os.path.join(ARTIFACTS_DIR, "dev_hop1_rrf.npz"))

    model = ResidualHop2Predictor(dim=1024, use_residual=True)
    ckpt = torch.load(os.path.join(ARTIFACTS_DIR, "residual_hop2_mlp.pt"), map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt)
    model.to(DEVICE).eval()

    valid_queries = [q for q in dev_q if len(q["gold_rows"]) == 2]
    results = {}
    cnf_trc = {}

    print(f"Funnel audit (N={len(valid_queries)}, alpha={alpha})")
    for name, flags in CONFIGS:
        retriever = MultiHop2DPPRetriever(corpus_embs, model, B=8, M=10, alpha=alpha, **flags)
        splits = {"all": [], "bridge": [], "comparison": []}
        traces = {}

        for q in valid_queries:
            idx = q["idx"]
            hit = trace_query_funnel(
                retriever,
                dev_q_embs[idx],
                dev_rrf["rows"][idx],
                dev_rrf["scores"][idx],
                set(q["gold_rows"]),
            )
            traces[idx] = hit
            splits["all"].append(hit)
            splits[q["type"]].append(hit)

        cnf_trc[name] = traces
        results[name] = {}

        for split_name, rows in splits.items():
            n = len(rows)
            agg = {k: sum(r[k] for r in rows) / n * 100.0 for k in METRIC_KEYS}
            in_union = sum(r["s2_un_b"] for r in rows)
            top2_hits = sum(r["s3_t2_b"] for r in rows)
            agg["s3_ru"] = (top2_hits / in_union) * 100.0 if in_union else 0.0
            agg["n"] = n
            results[name][split_name] = agg

            print(
                f"{name} [{split_name:<10}] | S1_pool={agg['s1_t50b']:.2f}% | S1_sd={agg['s1_sd8_anchor']:.2f}% | "
                f"S2_union={agg['s2_un_b']:.2f}% | S3_top2={agg['s3_t2_b']:.2f}% | "
                f"ret={agg['s3_ru']:.2f}% | "
                f"drops(S1/S2/S3)={agg['f_s1_nsd']:.1f}/{agg['f_s2h2_m']:.1f}/{agg['fail_s3_rm']:.1f}%"
            )

    r4_traces = cnf_trc[CONFIGS[1][0]]
    r5_traces = cnf_trc[CONFIGS[2][0]]
    cases = {
        "c_2d_win": [],
        "b_s2_r": [],
        "b_s2_h2_f": [],
        "b_s3_rf": [],
        "s1_nsdf": [],
    }

    for q in valid_queries:
        idx = q["idx"]
        qid = q["qid"]
        qtype = q["type"]
        t4, t5 = r4_traces[idx], r5_traces[idx]

        rules = [
            ("c_2d_win", qtype == "comparison" and t4["s2_un_b"] and not t4["s3_t2_b"] and t5["s3_t2_b"]),
            ("b_s2_r", qtype == "bridge" and not t5["s1_t50b"] and t5["s3_t2_b"]),
            ("b_s2_h2_f", qtype == "bridge" and t5["f_s2h2_m"]),
            ("b_s3_rf", qtype == "bridge" and t5["fail_s3_rm"]),
            ("s1_nsdf", t5["f_s1_nsd"]),
        ]

        for bucket, matched in rules:
            if matched and len(cases[bucket]) < 5:
                cases[bucket].append({
                    "qid": qid,
                    "idx": idx,
                    "type": qtype,
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "row5_pred_answer": qa_preds_r5.get(qid, ""),
                    "gold_titles": [id2doc[r]["title"] for r in q["gold_rows"]],
                    "row4_top2_titles": [id2doc[r]["title"] for r in t4["top2_rows"]],
                    "row5_top2_titles": [id2doc[r]["title"] for r in t5["top2_rows"]],
                    "stage_flags_row5": {k: v for k, v in t5.items() if k != "top2_rows"},
                })
                break

    out_funnel = os.path.join(RESULTS_DIR, "funnel_retention.json")
    out_cases = os.path.join(RESULTS_DIR, "funnel_case_studies.json")
    save_json(out_funnel, results)
    save_json(out_cases, cases)
    print(f"Wrote {out_funnel} and {out_cases}")


if __name__ == "__main__":
    main()