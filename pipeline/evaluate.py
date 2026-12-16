import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PIPELINE_DIR.parent
sys.path[:0] = [str(ROOT_DIR), str(PIPELINE_DIR)]

from retrieval import tune_alpha

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"

SCRIPT_PREPARE = PIPELINE_DIR / "prepare_artifacts.py"
SCRIPT_TRAIN = PIPELINE_DIR / "train_hop2.py"
SCRIPT_EVAL_RET = PIPELINE_DIR / "eval_retrieval.py"
SCRIPT_EVAL_QA = PIPELINE_DIR / "eval_qa.py"
SCRIPT_ANALYSIS = PIPELINE_DIR / "eval_stages.py"
TAG_TO_PRED_KEY = {
    "row5_2dpp": "5. + Closed-Form 2-DPP (Full)",
    "row1_hybrid": "1. Hybrid Baseline (Top-2 RRF)",
    "row2_concat": "2. + Concat Hop-2 MLP [zq, zp1]",
    "row3_residual": "3. + Residual Diff & Null-Hop",
    "row4_kdpp": "4. + Diverse Hop-1 k-DPP (B=8)",
}

REQ_ARTIFACTS = [
    "corpus_embs.pt",
    "id2doc.json",
    "dev_queries.json",
    "dev_q_embs.pt",
    "dev_hop1_rrf.npz",
    "dev_500_ids.json",
    "dev_pool_rows.json",
    "train_queries.json",
    "train_q_embs.pt",
    "train_hop1_rrf.npz",
    "train_val_500_ids.json",
]


def run_step(script_path, extra_args=()):
    print(f"Running {script_path.name}")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(script_path), *extra_args], check=True)
    print(f"Done {script_path.name} ({(time.perf_counter() - t0) / 60:.2f}m)")


def export_hotpotqa_official_preds(only_main=True):
    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    id2doc = json.loads((ARTIFACTS_DIR / "id2doc.json").read_text(encoding="utf-8"))
    raw_preds = json.loads((ARTIFACTS_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))

    target_tags = ["row5_2dpp"] if only_main else list(TAG_TO_PRED_KEY)

    for tag in target_tags:
        official_path = RESULTS_DIR / f"dev_official_{tag}.json"
        official_data = json.loads(official_path.read_text(encoding="utf-8"))
        pred_map = {int(qi): rows for qi, rows in raw_preds[TAG_TO_PRED_KEY[tag]].items()}

        official_data["sp"] = {
            q["qid"]: [[id2doc[row_idx]["title"], 0] for row_idx in pred_map[q["idx"]]]
            for q in dev_q
        }
        official_path.write_text(json.dumps(official_data), encoding="utf-8")
        print(f"Saved {official_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Hop 2-DPP Pipeline Orchestrator")
    parser.add_argument("--mode", choices=["main", "ablation"], required=True)
    parser.add_argument("--model", default="ministral-3b-latest")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-qa", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    only_main = args.mode == "main"

    if args.force or any(not (ARTIFACTS_DIR / name).exists() for name in REQ_ARTIFACTS):
        run_step(SCRIPT_PREPARE)

    req_ckpts = ["residual_hop2_mlp.pt"] if only_main else ["residual_hop2_mlp.pt", "concat_hop2_mlp.pt"]
    if args.force or any(not (ARTIFACTS_DIR / name).exists() for name in req_ckpts):
        run_step(SCRIPT_TRAIN)

    if args.force or (not only_main and not (ARTIFACTS_DIR / "tuned_config.json").exists()):
        print("Running tune_alpha")
        tune_alpha()

    eval_flags = ["--only-main"] if only_main else []
    run_step(SCRIPT_EVAL_RET, eval_flags)

    if not args.skip_qa:
        qa_flags = [*eval_flags, "--model", args.model, "--workers", str(args.workers)]
        if args.force:
            qa_flags.append("--no-cache")
        run_step(SCRIPT_EVAL_QA, qa_flags)
        export_hotpotqa_official_preds(only_main=only_main)

    if not only_main:
        run_step(SCRIPT_ANALYSIS)


if __name__ == "__main__":
    main()