import argparse
import glob
import json
from pathlib import Path
import shutil
import subprocess

ROOT_DIR = Path(__file__).resolve().parent
if ROOT_DIR.name == "pipeline":
    ROOT_DIR = ROOT_DIR.parent
RESULTS_DIR = ROOT_DIR / "results"

SYSTEM_ORDER = [
    ("dense_only", "Dense Only (BGE-large)"),
    ("bm25_only", "Sparse Only (BM25)"),
    ("row1_hybrid", "1. Hybrid Baseline (Top-2 RRF)"),
    ("row2_kdpp", "2. + $k$-DPP Hop-1"),
    ("row3_concat", "3. + Concat Hop-2"),
    ("row4_res", "4. + Residual Null-Hop"),
    ("row5_2dpp", "5. + Closed-Form 2-DPP (Full)"),
    ("decomp_rag", "LLM Decomp + RAG"),
    ("oracle", "Oracle Context (Upper Bound)"),
]


def _escape_tex(text: str) -> str:
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        text = text.replace(ch, rep)
    return text


def _fmt(val, decimals: int = 2) -> str:
    if val is None or val == "":
        return "--"
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}"
    return str(val)


def load_qa_metrics(qa_path: Path) -> dict:
    data = json.loads(qa_path.read_text(encoding="utf-8"))
    if "full_dev_metrics" in data and isinstance(data["full_dev_metrics"], dict):
        return data["full_dev_metrics"]
    return {k: v for k, v in data.items() if isinstance(v, dict) and "predictions" not in k}


def load_retrieval_metrics(ret_path: Path) -> dict:
    if not ret_path.exists():
        return {}
    data = json.loads(ret_path.read_text(encoding="utf-8"))
    out = {}
    for k, v in data.items():
        if isinstance(v, dict):
            out[k] = v.get("all", v)
    return out


def build_latex_table(qa_metrics: dict, ret_metrics: dict, caption: str, label: str) -> str:
    has_ret = bool(ret_metrics)

    seen = set()
    ordered_tags = []
    for tag, display in SYSTEM_ORDER:
        if tag in qa_metrics:
            ordered_tags.append((tag, display))
            seen.add(tag)
    for tag in qa_metrics:
        if tag not in seen:
            ordered_tags.append((tag, _escape_tex(tag)))

    non_oracle = [t for t, _ in ordered_tags if "oracle" not in t.lower()]

    def best_val(src: dict, keys: list[str], lower_is_better: bool = False):
        vals = []
        for t in non_oracle:
            entry = src.get(t, {})
            for k in keys:
                if k in entry and isinstance(entry[k], (int, float)):
                    vals.append(entry[k])
                    break
        if not vals:
            return None
        return min(vals) if lower_is_better else max(vals)

    best_r2 = best_val(ret_metrics, ["R@2", "all_R@2"])
    best_pairem = best_val(ret_metrics, ["PairEM", "all_PairEM"])
    best_em = best_val(qa_metrics, ["all_EM", "EM"])
    best_f1 = best_val(qa_metrics, ["all_F1", "F1"])
    best_bridge_f1 = best_val(qa_metrics, ["bridge_F1"])
    best_comp_f1 = best_val(qa_metrics, ["comparison_F1"])

    def cell(entry: dict, keys: list[str], best_target, decimals: int = 2, is_oracle: bool = False) -> str:
        val = None
        for k in keys:
            if k in entry:
                val = entry[k]
                break
        s = _fmt(val, decimals)
        if (
            not is_oracle
            and best_target is not None
            and isinstance(val, (int, float))
            and abs(val - best_target) < 1e-6
        ):
            return rf"\textbf{{{s}}}"
        return s

    if has_ret:
        col_spec = "lccccccrr"
        header = (
            r"System & R@2 & PairEM & EM & F1 & Bridge F1 & Comp. F1 & Tokens & Lat. (ms) \\"
        )
    else:
        col_spec = "lccccrr"
        header = r"System & EM & F1 & Bridge F1 & Comp. F1 & Tokens & Lat. (ms) \\"

    rows = []
    for idx, (tag, display) in enumerate(ordered_tags):
        qm = qa_metrics[tag]
        rm = ret_metrics.get(tag, {})
        is_oracle = "oracle" in tag.lower()

        if is_oracle and rows:
            rows.append(r"\midrule")

        cols = [display]
        if has_ret:
            cols.append(cell(rm, ["R@2", "all_R@2"], best_r2, 2, is_oracle))
            cols.append(cell(rm, ["PairEM", "all_PairEM"], best_pairem, 2, is_oracle))

        cols.extend([
            cell(qm, ["all_EM", "EM"], best_em, 2, is_oracle),
            cell(qm, ["all_F1", "F1"], best_f1, 2, is_oracle),
            cell(qm, ["bridge_F1"], best_bridge_f1, 2, is_oracle),
            cell(qm, ["comparison_F1"], best_comp_f1, 2, is_oracle),
            _fmt(qm.get("avg_tokens"), 1),
            _fmt(qm.get("avg_api_latency_ms"), 1),
        ])
        rows.append(" & ".join(cols) + r" \\")

    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{{col_spec}}}
\toprule
{header}
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{{caption}}}
\label{{{label}}}
\end{{table*}}
"""


def compile_cropped_pdf(tex_table: str, out_pdf: Path):
    if shutil.which("pdflatex") is None:
        print("pdflatex not found; skipping PDF compilation (use the .tex file directly).")
        return

    tabular_only = tex_table
    for wrapper in [r"\begin{table*}[t]", r"\end{table*}", r"\centering"]:
        tabular_only = tabular_only.replace(wrapper, "")
    tabular_only = "\n".join(
        ln for ln in tabular_only.splitlines()
        if not ln.strip().startswith((r"\caption{", r"\label{"))
    )

    standalone_src = rf"""\documentclass[border=4pt]{{standalone}}
\usepackage{{booktabs}}
\begin{{document}}
{tabular_only}
\end{{document}}
"""
    build_dir = out_pdf.parent / "_tex_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    tmp_tex = build_dir / "table_standalone.tex"
    tmp_tex.write_text(standalone_src, encoding="utf-8")

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(build_dir), str(tmp_tex)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    shutil.copy2(build_dir / "table_standalone.pdf", out_pdf)
    shutil.rmtree(build_dir, ignore_errors=True)
    print(f"Saved cropped PDF: {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description="Convert eval_qa_results JSON to LaTeX and PDF")
    parser.add_argument("--qa-json", type=Path, default=None, help="Path to eval_qa_results(<model>).json")
    parser.add_argument("--ret-json", type=Path, default=RESULTS_DIR / "eval_retrieval_results.json")
    parser.add_argument("--no-retrieval", action="store_true", help="Omit R@2 and PairEM columns")
    parser.add_argument("--out-tex", type=Path, default=RESULTS_DIR / "qa_table.tex")
    parser.add_argument("--out-pdf", type=Path, default=RESULTS_DIR / "qa_table.pdf")
    parser.add_argument(
        "--caption",
        default="HotpotQA dev retrieval and downstream frozen-reader QA results across baselines and ablation variants.",
    )
    parser.add_argument("--label", default="tab:hotpotqa_results")
    args = parser.parse_args()

    qa_path = args.qa_json
    if qa_path is None:
        matches = sorted(glob.glob(str(RESULTS_DIR / "eval_qa_results*.json")))
        if not matches:
            raise FileNotFoundError(f"No eval_qa_results*.json found in {RESULTS_DIR}")
        qa_path = Path(matches[0])

    qa_metrics = load_qa_metrics(qa_path)
    ret_metrics = {} if args.no_retrieval else load_retrieval_metrics(args.ret_json)

    tex_code = build_latex_table(qa_metrics, ret_metrics, args.caption, args.label)
    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text(tex_code, encoding="utf-8")
    print(f"Saved LaTeX table: {args.out_tex}")

    compile_cropped_pdf(tex_code, args.out_pdf)


if __name__ == "__main__":
    main()