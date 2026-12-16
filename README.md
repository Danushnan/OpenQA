# OpenQA Multi-Hop 2-DPP RAG Pipeline



This repository contains the Multi-Hop 2-DPP (Determinantal Point Process) retrieval-augmented generation (RAG) pipeline and local FAISS + SQLite vector store over HotpotQA (`BAAI/bge-large-en-v1.5`, 509,315 chunks).



---



## 1. Prerequisites



- **Python 3.12+**

- **Conda** (Miniconda or Anaconda, environment setup was tested exclusively with Conda)

- **NVIDIA GPU with CUDA 13.2** (tested exclusively with PyTorch CUDA 13.2)

- **Hugging Face Account** with read access to `NLP-CW/OpenQA` (if downloading the pre-computed database)

- **API Key for Reader LLM** (set `MISTRAL_API_KEY` in `.env` or environment variables for the default `ministral-3b-latest` model) if running downstream QA evaluation



---



## 2. Environment Setup



Clone the repository, create the `openqa` Conda environment from `environment.yml`, and install PyTorch separately for CUDA 13.2 (`cu132`):



```bash

git clone <your-repo-url>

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



## 3. Build or Restore the Local Vector Database (`./faiss_db/`)



The pipeline requires `./faiss_db/` containing the 509,315 deduplicated HotpotQA `train` + `validation` context chunks encoded with `BAAI/bge-large-en-v1.5` (`hotpot.index`, `documents.db`, and `manifest.json`).



### Option A: Restore Pre-Computed Database from Hugging Face (Recommended)



1. Generate a **Read** access token from your [Hugging Face Token Settings](https://huggingface.co/settings/tokens) and authenticate:

   ```bash

   hf auth login

   ```

2. Download and restore `./faiss_db/`:

   ```bash

   python download_db.py

   ```

   *(Pass `--rebuild` if `./faiss_db` already exists and you want to overwrite it.)*



### Option B: Build `./faiss_db` Locally from Scratch (`build_db.py`)



If you prefer to embed the HotpotQA `train` + `validation` corpus locally without downloading from Hugging Face:



```bash

python build_db.py

```



`build_db.py` loads both HotpotQA `distractor` splits (`train` and `validation`), deduplicates all 509,315 context paragraphs, encodes them with `BAAI/bge-large-en-v1.5`, and saves `./faiss_db/`.



---



## 4. Running the Multi-Hop 2-DPP Evaluation & Ablation Pipeline



Once `./faiss_db/` is ready, run `pipeline/evaluate.py` from the repository root to orchestrate Stage-1 artifact preparation, Hop-2 MLP predictor training, `alpha` hyperparameter tuning, retrieval evaluation, downstream frozen-reader QA, and stage-by-stage funnel auditing.



The orchestrator automatically checks `./artifacts/` and skips any stage whose required files already exist unless `--force` is passed.



### Quick Start Commands



```bash

# 1. Evaluate ONLY the main method (Row 5: + Closed-Form 2-DPP Full) - Retrieval + Reader QA

python pipeline/evaluate.py --mode main --model ministral-3b-latest



# 2. Evaluate ONLY the main method - Retrieval metrics only (no LLM API calls)

python pipeline/evaluate.py --mode main --skip-qa



# 3. Run the full ablation suite (Dense/Hybrid baselines, Rows 1-5, LLM Decomp + RAG, Oracle QA, and eval_stages.py)

python pipeline/evaluate.py --mode ablation --model ministral-3b-latest

```



### Orchestrator CLI Flags (`pipeline/evaluate.py`)



| Flag | Description |

| --- | --- |

| `--mode {main,ablation}` | **(Required)** `main` runs only Row 5 (`+ Closed-Form 2-DPP (Full)`); `ablation` runs all baselines, the 5-row ablation ladder, and `pipeline/eval_stages.py`. |

| `--model <name>` | Reader LLM model identifier passed to `pipeline/eval_qa.py` (default: `ministral-3b-latest`). |

| `--workers <int>` | Number of worker threads passed to `pipeline/eval_qa.py` (default: `1`). |

| `--skip-qa` | Skips `pipeline/eval_qa.py` and evaluates upstream retrieval (`R@2`, `R@5`, `PairEM`, `Stage2_3_ms`) only. |

| `--force` | Re-runs all stages from scratch (`prepare_artifacts.py`, `train_hop2.py`, `tune_alpha()`, and passes `--no-cache` to `eval_qa.py`). |



### Running Individual Evaluation Scripts Standalone



If `./artifacts/` is already populated, you can invoke the scripts inside `pipeline/` directly from the repository root:



```bash

# Retrieval evaluation only (Row 5)

python pipeline/eval_retrieval.py --only-main



# Downstream QA evaluation only (Row 5)

python pipeline/eval_qa.py --only-main --model ministral-3b-latest



# Stage-by-stage funnel retention audit and qualitative case studies (requires ablation outputs)

python pipeline/eval_stages.py

```



### Minimal Artifacts Needed for `--mode main`



To evaluate only the main method (`--mode main`) on another machine without rebuilding from `./faiss_db/`, copy these files into `./artifacts/`:



- `corpus_embs.pt`, `dev_queries.json`, `dev_q_embs.pt`, `dev_hop1_rrf.npz`, `residual_hop2_mlp.pt`

- `id2doc.json` *(required only when running QA without `--skip-qa`)*

- `tuned_config.json`, `dev_500_ids.json` *(optional; defaults to `alpha = 0.85` and full-dev metrics if omitted)*



---



## 5. Where to Find Evaluation Outputs



Running `pipeline/evaluate.py` writes evaluation metrics and predictions to **`./results/`** and intermediate pipeline files/predictions to **`./artifacts/`**:



### Evaluation Results (`./results/`)



- **`results/eval_retrieval_results.json`** — Upstream retrieval metrics (`R@2`, `R@5`, `PairEM`, `Stage2_3_ms`) across `all`, `bridge`, and `comparison` splits for each evaluated system.

- **`results/eval_qa_results(<model>).json`** — Downstream Reader `EM`, `F1`, average token counts, API latency (`avg_api_latency_ms`), and per-query predicted answers (`full_dev_predictions`). *(Omitted when running with `--skip-qa`.)*

- **`results/dev_official_<tag>.json`** — HotpotQA-formatted official evaluation files containing `"answer"` and supporting-fact `"sp"` title pairs (`row5_2dpp` in `--mode main`; additionally `row1_hybrid`, `row2_concat`, `row3_residual`, `row4_kdpp`, `dense_only`, and `gold_oracle` in `--mode ablation`). *(Omitted when running with `--skip-qa`.)*

- **`results/funnel_retention.json`** — Stage-by-stage recall/retention breakdown (`S1_pool`, `S1_sd`, `S2_union`, `S3_top2`, conditional retention, and stage drop rates) across `all`, `bridge`, and `comparison` splits, generated by `pipeline/eval_stages.py` in `--mode ablation`.

- **`results/funnel_case_studies.json`** — Sampled qualitative examples for 2-DPP comparison wins, Stage-2 bridge rescues, and Stage-1/2/3 failure modes, generated by `pipeline/eval_stages.py` in `--mode ablation`.



### Intermediate Artifacts & Raw Predictions (`./artifacts/`)



- **`artifacts/dev_ablation_preds.json`** — Raw top-$k$ retrieved document row indices per query (`0` to `509314`) for every evaluated retriever configuration.

- **`artifacts/tuned_config.json`** — Tuned $\alpha$ hyperparameter selected by `tune_alpha()`.

- **`artifacts/residual_hop2_mlp.pt` & `artifacts/concat_hop2_mlp.pt`** — Trained Hop-2 query-predictor MLP checkpoints.

- **`artifacts/corpus_embs.pt`, `artifacts/id2doc.json`, `artifacts/dev_queries.json`, `artifacts/dev_q_embs.pt`, `artifacts/dev_hop1_rrf.npz`** — Unpacked corpus/query embeddings, row-to-document metadata, and Stage-1 hybrid RRF candidate pools.