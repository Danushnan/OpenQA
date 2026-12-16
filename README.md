# Residual Hop Prediction and Determinantal Selection for Multi-Hop QA



This repository contains the implementation, trained checkpoints, evaluation scripts, and pre-computed results for our five-stage multi-hop retrieval-augmented generation (RAG) pipeline over the HotpotQA full-wiki development set ($N = 7{,}405$; `BAAI/bge-large-en-v1.5`, 509,315 deduplicated chunks).



> **Note for Markers (Full Proposed Pipeline vs. Ablation Ladder):**

> - **Full Proposed Pipeline (`Row 5: + Closed-Form 2-DPP (Full)`):** Runs all five stages described in Section 3 of the report (Hybrid RRF $\to$ Greedy $k$-DPP Starters $\to$ Residual Hop-2 Prediction $\to$ Closed-Form 2-DPP Pair Selection $\to$ Frozen Reader) and is executed via `--mode main`.

> - **Ablation Study (`Rows 1–5`):** Executed via `--mode ablation`, this isolates each stage to evaluate its contribution. As analysed in Section 4, Stages 2–3 (`Row 3: + Residual Diff & Null-Hop` and `Row 4: + k-DPP Hop-1`) achieve the highest empirical scores (`40.00%` PairEM / `36.45%` EM and `41.03%` bridge F1), whereas adding Stage 4's multiplicative $1 - \cos^2$ pruning in `Row 5` over-penalises topically connected bridge pairs (`24.40%` EM).

> - **Reproducibility & Variance:** Because MLP training on a sampled subset and hosted LLM inference (`ministral-3b-latest`) exhibit minor run-to-run variance, re-running training or API calls from scratch produces closely similar rather than bit-identical figures. All exact numbers reported in Tables 1 and 2 of the report are preserved in `./results/` and `./artifacts/`.



---



## 1. Quick Verification for Markers (No GPU / No API Key Needed)



All final evaluation metrics, official HotpotQA prediction files, and stage-wise funnel audit logs from the report are already saved in **`./results/`**:



| Report Location | Repository File | Contents |

| --- | --- | --- |

| **Table 1** (Retrieval columns) | `results/eval_retrieval_results.json` | `R@2`, `PairEM`, and per-query retrieval overhead (`Stage2_3_ms`) across all baselines and Rows 1–5. |

| **Table 1** (QA & Cost columns) | `results/eval_qa_results(ministral-3b-latest).json` | `EM`, `F1`, average tokens, API latency, and per-query answers across all splits. |

| **Table 1** (Official HotpotQA format) | `results/dev_official_*.json` | Official HotpotQA format (`"answer"` and `"sp"` title pairs) for every evaluated system. |

| **Table 2** (Funnel retention) | `results/funnel_retention.json` | Stage-wise gold-pair retention (`S1 Pool` to `S4 Top-2`) and drop-off rates (`S2/S3/S4 Miss`). |

| **Section 4.3** (Case studies) | `results/funnel_case_studies.json` | Qualitative examples for bridge pool recovery, comparison duplicate suppression, and 2-DPP over-penalisation. |



If you have the saved checkpoints in `./artifacts/` (`corpus_embs.pt`, `dev_queries.json`, `dev_q_embs.pt`, `dev_hop1_rrf.npz`, `residual_hop2_mlp.pt`, `id2doc.json`), you can reproduce all **retrieval and funnel metrics** (Tables 1 and 2) without making any LLM API calls:



```bash

python pipeline/evaluate.py --mode ablation --skip-qa

```



---



## 2. Prerequisites (For Full Reproduction)



- **Python 3.12+**

- **Conda** (Miniconda or Anaconda; environment setup was tested with Conda)

- **NVIDIA GPU with CUDA 13.2** (tested with PyTorch CUDA 13.2; CPU execution works for small checks but is slow over 509k chunks)

- **Hugging Face Account** with read access to `NLP-CW/OpenQA` (only if downloading the pre-computed FAISS database)

- **Mistral API Key** (`MISTRAL_API_KEY` set in `.env` or environment variables for `ministral-3b-latest`) — **only required if re-running downstream QA (`--skip-qa` omits all API calls)**



---



## 3. Environment Setup



Clone the repository, create the `openqa` Conda environment from `environment.yml`, and install PyTorch for CUDA 13.2 (`cu132`):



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



## 4. Build or Restore the Local Vector Database (`./faiss_db/`)



*(Skip this step if `./artifacts/` is already populated and you only want to run evaluation.)*



To rebuild `./artifacts/` from scratch, the pipeline requires `./faiss_db/` containing the 509,315 deduplicated HotpotQA `train` + `validation` context chunks encoded with `BAAI/bge-large-en-v1.5` (`hotpot.index`, `documents.db`, and `manifest.json`).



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



```bash

python build_db.py

```



`build_db.py` loads both HotpotQA `distractor` splits (`train` and `validation`), deduplicates all 509,315 context paragraphs, encodes them with `BAAI/bge-large-en-v1.5`, and saves `./faiss_db/`.



---



## 5. Running the Evaluation & Ablation Pipeline



Run `pipeline/evaluate.py` from the repository root to orchestrate Stage-1 artifact preparation, Hop-2 MLP predictor training, `alpha` hyperparameter tuning, retrieval evaluation, downstream frozen-reader QA, and stage-by-stage funnel auditing.



The orchestrator automatically checks `./artifacts/` and skips any stage whose required files already exist unless `--force` is passed.



### Quick Start Commands



```bash

# 1. Evaluate ONLY the full proposed 5-stage pipeline (Row 5: + Closed-Form 2-DPP Full) - Retrieval + Reader QA

python pipeline/evaluate.py --mode main --model ministral-3b-latest



# 2. Evaluate ONLY the full proposed 5-stage pipeline (Row 5) - Retrieval metrics only (no LLM API calls)

python pipeline/evaluate.py --mode main --skip-qa



# 3. Run the full ablation suite (Dense/Hybrid baselines, Rows 1-5, LLM Decomp + RAG, Oracle QA, and eval_stages.py)

python pipeline/evaluate.py --mode ablation --model ministral-3b-latest

```



### Orchestrator CLI Flags (`pipeline/evaluate.py`)



| Flag | Description |

| --- | --- |

| `--mode {main,ablation}` | **(Required)** `main` runs the full proposed 5-stage pipeline (`Row 5: + Closed-Form 2-DPP (Full)`); `ablation` runs all baselines, the 5-row ablation ladder (`Rows 1–5`), and `pipeline/eval_stages.py`. |

| `--model <name>` | Reader LLM model identifier passed to `pipeline/eval_qa.py` (default: `ministral-3b-latest`). |

| `--workers <int>` | Number of worker threads passed to `pipeline/eval_qa.py` (default: `1`). |

| `--skip-qa` | Skips `pipeline/eval_qa.py` and evaluates upstream retrieval (`R@2`, `R@5`, `PairEM`, `Stage2_3_ms`) and funnel retention only. |

| `--force` | Re-runs all stages from scratch (`prepare_artifacts.py`, `train_hop2.py`, `tune_alpha()`, and passes `--no-cache` to `eval_qa.py`). |



### Running Individual Scripts Standalone



If `./artifacts/` is already populated, you can invoke the scripts inside `pipeline/` directly from the repository root:



```bash

# Retrieval evaluation only (Row 5)

python pipeline/eval_retrieval.py --only-main



# Downstream QA evaluation only (Row 5; requires MISTRAL_API_KEY)

python pipeline/eval_qa.py --only-main --model ministral-3b-latest



# Stage-by-stage funnel retention audit (Table 2) and qualitative case studies (Section 4.3; requires ablation outputs)

python pipeline/eval_stages.py

```



### Minimal Artifacts Needed for `--mode main`



To evaluate only the full proposed pipeline (`--mode main`) on another machine without rebuilding from `./faiss_db/`, copy these files into `./artifacts/`:



- `corpus_embs.pt`, `dev_queries.json`, `dev_q_embs.pt`, `dev_hop1_rrf.npz`, `residual_hop2_mlp.pt`

- `id2doc.json` *(required only when running QA without `--skip-qa`)*

- `tuned_config.json`, `dev_500_ids.json` *(optional; defaults to `alpha = 1.25` and full-dev metrics if omitted)*



---



## 6. Repository & Output Structure



```text

OpenQA/

├── pipeline/

│   ├── evaluate.py          # Main end-to-end orchestrator (artifacts -> train -> tune -> eval -> funnel)

│   ├── prepare_artifacts.py # Extracts embeddings and Stage-1 hybrid RRF pools from ./faiss_db/

│   ├── train_hop2.py        # Trains Concat (Row 2) and Residual + Null-Hop (Rows 3-5) MLPs

│   ├── retrieval.py         # Greedy k-DPP starter selection, batch hop-2 expansion, and 2-DPP scoring

│   ├── eval_retrieval.py    # Computes R@2, R@5, PairEM, and retrieval latency overhead

│   ├── eval_qa.py           # Runs frozen-reader QA (ministral-3b-latest) and official HotpotQA EM/F1

│   └── eval_stages.py       # Computes stage-wise retention funnel (Table 2) and case studies

├── results/                 # Final JSON metrics, official HotpotQA predictions, and LaTeX tables/figures

├── artifacts/               # Saved model checkpoints (.pt), RRF pools (.npz), and raw retrieval indices

├── build_db.py              # Builds local FAISS + SQLite corpus from HotpotQA distractor splits

├── download_db.py           # Downloads pre-computed ./faiss_db/ from Hugging Face

└── environment.yml          # Conda environment specification