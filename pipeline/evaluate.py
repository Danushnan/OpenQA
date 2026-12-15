import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

PIPELINE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PIPELINE_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from retrieval import tune_alpha

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"

SCRIPT_PREPARE = PIPELINE_DIR / "prepare_artifacts.py"
SCRIPT_TRAIN = PIPELINE_DIR / "train_hop2.py"
SCRIPT_EVAL_RET = PIPELINE_DIR / "eval_retrieval.py"
SCRIPT_EVAL_QA = PIPELINE_DIR / "eval_qa.py"
SCRIPT_ANALYSIS = PIPELINE_DIR / "analysis.py"

TAG_TO_PRED_KEY = {
    "row5_2dpp": "5. + Closed-Form 2-DPP (Full)",
    "row1_hybrid": "1. Hybrid Baseline (Top-2 RRF)",
    "row2_kdpp": "2. + k-DPP Hop-1",
    "row3_concat": "3. + Concat Hop-2",
    "row4_res": "4. + Residual Null-Hop",
}


def run_step(script_path: Path, extra_args: list[str] | None = None):
    if not script_path.exists():
        raise FileNotFoundError(f"Expected script not found: {script_path}")
    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    print(f"Running {script_path.name}...")
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"Done {script_path.name} ({(time.perf_counter() - t0) / 60:.2f}m)")


def _extract_title_and_sent_count(doc_entry) -> tuple[str, int]:
    if isinstance(doc_entry, dict):
        title = doc_entry.get("title", "")
        sents = doc_entry.get("sentences", [0])
        return title, max(1, len(sents))
    first_line = str(doc_entry).splitlines()[0] if doc_entry else ""
    title = first_line.removeprefix("Title: ").strip()
    return title, 1


def export_hotpotqa_official_preds(only_main: bool = True, all_sentences: bool = False):
    dev_q = json.loads((ARTIFACTS_DIR / "dev_queries.json").read_text(encoding="utf-8"))
    id2doc = json.loads((ARTIFACTS_DIR / "id2doc.json").read_text(encoding="utf-8"))
    raw_preds = json.loads((ARTIFACTS_DIR / "dev_ablation_preds.json").read_text(encoding="utf-8"))

    target_tags = ["row5_2dpp"] if only_main else list(TAG_TO_PRED_KEY.keys())

    for tag in target_tags:
        official_path = RESULTS_DIR / f"dev_official_{tag}.json"
        pred_key = TAG_TO_PRED_KEY.get(tag)
        if not official_path.exists() or pred_key not in raw_preds:
            continue

        official_data = json.loads(official_path.read_text(encoding="utf-8"))
        pred_map = {int(qi): rows for qi, rows in raw_preds[pred_key].items()}

        sp_out = {}
        for q in dev_q:
            sp_pairs = []
            for row_idx in pred_map.get(q["idx"], []):
                doc_entry = id2doc[str(row_idx)] if isinstance(id2doc, dict) else id2doc[row_idx]
                title, num_sents = _extract_title_and_sent_count(doc_entry)
                if all_sentences:
                    for s_idx in range(num_sents):
                        sp_pairs.append([title, s_idx])
                else:
                    sp_pairs.append([title, 0])
            sp_out[q["qid"]] = sp_pairs

        official_data["sp"] = sp_out
        official_path.write_text(json.dumps(official_data), encoding="utf-8")
        print(f"Saved {official_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Hop 2-DPP Pipeline Orchestrator")
    parser.add_argument(
        "--mode",
        choices=["main", "ablation"],
        required=True,
        help="'main' passes --only-main to eval scripts; 'ablation' runs full baselines, ablations, and analysis.py.",
    )
    parser.add_argument("--model", default="ministral-3b-latest", help="Reader LLM model name")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-qa", action="store_true", help="Skip eval_qa.py (retrieval evaluation only)")

    parser.add_argument("--rebuild-artifacts", action="store_true", help="Force re-run prepare_artifacts.py (corpus/query embeddings, BM25, RRF)")
    parser.add_argument("--retrain-weights", action="store_true", help="Force re-run train_hop2.py (residual & concat MLP weights)")
    parser.add_argument("--retune-alpha", action="store_true", help="Force re-run tune_alpha() (tuned_config.json)")
    parser.add_argument("--redo-cache", action="store_true", help="Pass --no-cache to eval_qa.py (redo LLM decomposition cache)")
    parser.add_argument("--force-all", action="store_true", help="Force re-run every stage from scratch")

    args = parser.parse_args()
    only_main = args.mode == "main"

    req_artifacts = [
        ARTIFACTS_DIR / "corpus_embs.pt",
        ARTIFACTS_DIR / "dev_queries.json",
        ARTIFACTS_DIR / "dev_q_embs.pt",
        ARTIFACTS_DIR / "dev_hop1_rrf.npz",
    ]
    if not args.skip_qa:
        req_artifacts.append(ARTIFACTS_DIR / "id2doc.json")
    if not only_main or args.retrain_weights or args.retune_alpha or args.force_all:
        req_artifacts += [
            ARTIFACTS_DIR / "dev_500_ids.json",
            ARTIFACTS_DIR / "dev_pool_rows.json",
            ARTIFACTS_DIR / "train_queries.json",
            ARTIFACTS_DIR / "train_q_embs.pt",
            ARTIFACTS_DIR / "train_hop1_rrf.npz",
            ARTIFACTS_DIR / "train_val_500_ids.json",
        ]

    missing_artifacts = [p.name for p in req_artifacts if not p.exists()]
    if args.force_all or args.rebuild_artifacts or missing_artifacts:
        run_step(SCRIPT_PREPARE)

    req_ckpts = [ARTIFACTS_DIR / "residual_hop2_mlp.pt"]
    if not only_main:
        req_ckpts.append(ARTIFACTS_DIR / "concat_hop2_mlp.pt")

    missing_ckpts = [p.name for p in req_ckpts if not p.exists()]
    if args.force_all or args.retrain_weights or missing_ckpts:
        run_step(SCRIPT_TRAIN)

    tuned_path = ARTIFACTS_DIR / "tuned_config.json"
    if args.force_all or args.retune_alpha or (not only_main and not tuned_path.exists()):
        print("Running tune_alpha...")
        tune_alpha()

    eval_flags = ["--only-main"] if only_main else []
    run_step(SCRIPT_EVAL_RET, eval_flags)

    if not args.skip_qa:
        qa_flags = eval_flags + ["--model", args.model, "--workers", str(args.workers)]
        if args.redo_cache or args.force_all:
            qa_flags.append("--no-cache")
        run_step(SCRIPT_EVAL_QA, qa_flags)
        export_hotpotqa_official_preds(only_main=only_main)

    if not only_main:
        run_step(SCRIPT_ANALYSIS)


if __name__ == "__main__":
    main()