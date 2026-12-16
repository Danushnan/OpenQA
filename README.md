# Residual Hop Prediction and Determinantal Selection for Multi-Hop QA



This repository contains the implementation, local vector database (`./faiss_db/`), trained MLP checkpoints (`./artifacts/`), evaluation scripts, and pre-computed results (`./results/`) for our five-stage multi-hop retrieval-augmented generation (RAG) pipeline over the HotpotQA full-wiki development set ($N = 7{,}405$; `BAAI/bge-large-en-v1.5`, 509,315 deduplicated chunks).



> **Note for Markers (Pipeline Variants, Checkpoints, and Reproducibility):**

> - **Full Proposed Pipeline (`Row 5: + Closed-Form 2-DPP (Full)`):** Runs all five stages described in Section 3 of the report (Hybrid RRF, greedy $k$-DPP starters, residual hop-2 prediction, closed-form 2-DPP pair selection, and frozen LLM reading) via `--mode main`.

> - **Ablation Study (`Rows 1–5`):** Runs via `--mode ablation` to isolate each stage. As shown in Section 4, Stages 2–3 (`Row 3: + Residual Diff & Null-Hop` and `Row 4: + k-DPP Hop-1`) achieve the highest scores (`40.00%` PairEM / `36.45%` EM and `41.03%` bridge F1), whereas adding Stage 4's multiplicative $1 - \cos^2$ penalty in `Row 5` over-penalises topically connected bridge pairs (`24.40%` EM).

> - **Pre-Trained Weights and Variance:** Both trained MLP checkpoints (`artifacts/residual_hop2_mlp.pt` and `artifacts/concat_hop2_mlp.pt`) and the pre-computed report results (`./results/`) are included in this archive. Because MLP training on a sampled subset and hosted LLM inference (`ministral-3b-latest`) introduce minor run-to-run variance, retraining from scratch (`--force`) or re-running API calls yields closely similar rather than identical figures.



---



## 1. Prerequisites



- **Python 3.12+**

- **Conda** (Miniconda or Anaconda; tested with Conda)

- **NVIDIA GPU with CUDA 13.2** (tested with PyTorch CUDA 13.2; CPU execution works for small checks, but is slow over 509k chunks)

- **Mistral API Key** (`MISTRAL_API_KEY` set in `.env` or environment variables for `ministral-3b-latest`)



---



## 2. Environment Setup



Extract the archive, enter the project directory, create the `openqa` Conda environment from `environment.yml`, and install PyTorch for CUDA 13.2 (`cu132`):



```bash

cd OpenQA



# 1. Create and activate the Conda environment

conda env create -f environment.yml

conda activate openqa



# 2. Install PyTorch for CUDA 13.2

pip install torch --index-url https://download.pytorch.org/whl/cu132

```



### Verify Installation



```bash

python -c "import torch, faiss, sentence_transformers, mistralai; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| CUDA version:', torch.version.cuda)"

```



---



## 3. Included Vector Database (`./faiss_db/`) and MLP Checkpoints (`./artifacts/`)



Both the pre-computed vector store and the trained hop-2 predictor checkpoints are included in this submission so no external downloads or mandatory retraining are required:



- **`./faiss_db/`**: Contains the 509,315 deduplicated HotpotQA `train` and `validation` paragraphs encoded with `BAAI/bge-large-en-v1.5` (`hotpot.index`, `documents.db`, and `manifest.json`).

- **`./artifacts/residual_hop2_mlp.pt` and `./artifacts/concat_hop2_mlp.pt`**: Pre-trained weights for the difference-conditioned residual predictor (`Rows 3–5`) and concatenation baseline (`Row 2`).



To rebuild `./faiss_db/` or retrain the hop-2 MLPs from scratch, run:



```bash

# Optional: rebuild ./faiss_db/ from HotpotQA distractor splits

python build_db.py



# Optional: retrain residual_hop2_mlp.pt and concat_hop2_mlp.pt (requires populated ./artifacts/)

python pipeline/train_hop2.py

```



---



## 4. Running the Evaluation and Ablation Pipeline



Set `MISTRAL_API_KEY` in `.env` (or export it in your shell), then run `pipeline/evaluate.py` from the repository root. By default, the orchestrator reuses the included MLP checkpoints (`residual_hop2_mlp.pt` and `concat_hop2_mlp.pt`) and skips any preparation step whose required files already exist in `./artifacts/` unless `--force` is passed.



### Quick Start Commands



```bash

# 1. Run the full ablation suite using the included MLP weights (reproduces Table 1, Table 2, and Section 4.3)

python pipeline/evaluate.py --mode ablation --model ministral-3b-latest



# 2. Evaluate only the full proposed five-stage pipeline (Row 5: + Closed-Form 2-DPP Full)

python pipeline/evaluate.py --mode main --model ministral-3b-latest



# 3. Retrain the hop-2 MLPs from scratch and re-run the full ablation pipeline

python pipeline/evaluate.py --mode ablation --model ministral-3b-latest --force



# 4. Evaluate retrieval metrics only (skips downstream LLM QA)

python pipeline/evaluate.py --mode ablation --skip-qa

```



### Orchestrator CLI Flags (`pipeline/evaluate.py`)



| Flag | Description |

| --- | --- |

| `--mode {main,ablation}` | **(Required)** `main` runs the full five-stage pipeline (`Row 5: + Closed-Form 2-DPP (Full)`); `ablation` runs all baselines, the five-row ablation ladder (`Rows 1–5`), and `pipeline/eval_stages.py`. |

| `--model <name>` | Reader LLM identifier passed to `pipeline/eval_qa.py` (default: `ministral-3b-latest`). |

| `--workers <int>` | Number of worker threads passed to `pipeline/eval_qa.py` (default: `1`). |

| `--skip-qa` | Skips `pipeline/eval_qa.py` and evaluates upstream retrieval (`eval_retrieval_results.json`) and funnel retention (`funnel_retention.json`) only. |

| `--force` | Re-runs all stages from scratch (`prepare_artifacts.py`, `train_hop2.py`, `tune_alpha()`, and passes `--no-cache` to `eval_qa.py`). |



### Running Individual Scripts Standalone



Once `./artifacts/` is populated (either pre-included or generated via `pipeline/prepare_artifacts.py`), you can run the scripts inside `pipeline/` directly from the repository root:



```bash

# 1. Upstream retrieval evaluation across all baselines and Rows 1–5 (pass --only-main for Row 5 only)

python pipeline/eval_retrieval.py



# 2. Downstream frozen-reader QA across all systems (pass --only-main for Row 5 only)

python pipeline/eval_qa.py --model ministral-3b-latest



# 3. Stage-by-stage funnel retention audit (Table 2) and qualitative case studies (Section 4.3)

python pipeline/eval_stages.py

```



### Minimal Artifacts Needed Without `./faiss_db/`



- **To run via `pipeline/evaluate.py` without triggering `prepare_artifacts.py` (`./faiss_db/`):** `./artifacts/` must contain all 11 files in `REQ_ARTIFACTS` (`corpus_embs.pt`, `id2doc.json`, `dev_queries.json`, `dev_q_embs.pt`, `dev_hop1_rrf.npz`, `dev_500_ids.json`, `dev_pool_rows.json`, `train_queries.json`, `train_q_embs.pt`, `train_hop1_rrf.npz`, `train_val_500_ids.json`) plus the trained checkpoints (`residual_hop2_mlp.pt`, `concat_hop2_mlp.pt`).

- **To run standalone evaluation scripts (`eval_retrieval.py`, `eval_qa.py`, `eval_stages.py`) with dev artifacts only:** Only `corpus_embs.pt`, `dev_queries.json`, `dev_q_embs.pt`, `dev_hop1_rrf.npz`, `residual_hop2_mlp.pt`, `concat_hop2_mlp.pt`, and `id2doc.json` are required (`tuned_config.json` and `dev_500_ids.json` are optional; defaults to `alpha = 1.25` and full-dev metrics if omitted).



---



## 5. Evaluation Outputs and Report Mapping (`./results/`)



All pre-computed report results are stored in **`./results/`** and are overwritten when re-running the pipeline:



| Report Location | Repository File | Contents |

| --- | --- | --- |

| **Table 1** (Retrieval columns) | `results/eval_retrieval_results.json` | `R@2`, `PairEM`, and per-query retrieval overhead (`Stage2_3_ms`) across all baselines and Rows 1–5. |

| **Table 1** (QA and cost columns) | `results/eval_qa_results(ministral-3b-latest).json` | `EM`, `F1`, average tokens, API latency, and per-query answers across all splits. |

| **Table 1** (Official HotpotQA format) | `results/dev_official_*.json` | Official HotpotQA format (`"answer"` and `"sp"` title pairs) for every evaluated system. |

| **Table 2** (Funnel retention) | `results/funnel_retention.json` | Stage-wise gold-pair retention (`S1 Pool` to `S4 Top-2`) and drop-off rates (`S2/S3/S4 Miss`). |

| **Section 4.3** (Case studies) | `results/funnel_case_studies.json` | Qualitative examples for bridge pool recovery, comparison duplicate suppression, and 2-DPP over-penalisation. |



### Repository Structure



```text

OpenQA/

├── faiss_db/                # Included pre-computed FAISS index and SQLite document store (509,315 chunks)

├── pipeline/

│   ├── evaluate.py          # Main end-to-end orchestrator (artifacts -> train -> tune -> eval -> funnel)

│   ├── prepare_artifacts.py # Extracts embeddings and Stage-1 hybrid RRF pools from ./faiss_db/

│   ├── train_hop2.py        # Trains Concat (Row 2) and Residual + Null-Hop (Rows 3-5) MLPs

│   ├── retrieval.py         # Greedy k-DPP starter selection, batch hop-2 expansion, and 2-DPP scoring

│   ├── eval_retrieval.py    # Computes R@2, R@5, PairEM, and retrieval latency overhead

│   ├── eval_qa.py           # Runs frozen-reader QA (ministral-3b-latest) and official HotpotQA EM/F1

│   └── eval_stages.py       # Computes stage-wise retention funnel (Table 2) and case studies

├── results/                 # Final JSON metrics, official HotpotQA predictions, and LaTeX tables/figures

├── artifacts/               # Included MLP weights (.pt), RRF pools (.npz), and raw retrieval indices

├── build_db.py              # Optional script to rebuild ./faiss_db/ from HotpotQA distractor splits

└── environment.yml          # Conda environment specification

```