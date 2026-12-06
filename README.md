# OpenQA RAG Pipeline

This repository contains the retrieval-augmented generation (RAG) pipeline and local vector database tooling built on FAISS (vectors) + SQLite (documents) and HotpotQA embeddings (`BAAI/bge-large-en-v1.5`).

---

## 1. Prerequisites

- **Python 3.12+** (`dataset.py` uses 3.12 f-string syntax)
- **Hugging Face Account** with access to the `NLP-CW/OpenQA` dataset repository
- *(Optional)* **CUDA-capable GPU** if you plan to generate new embeddings locally

---

## 2. Environment Setup

Clone the repository and create a virtual environment:

```bash
git clone <your-repo-url>
cd OpenQA

# Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## 3. Hugging Face Authentication

Because the pre-computed vector dataset is hosted privately on Hugging Face, you need to authenticate locally before downloading it.

1. Generate a **Read** access token from your [Hugging Face Token Settings](https://huggingface.co/settings/tokens).
2. Log in via your terminal:

```bash
hf auth login
```
*(Paste your `hf_...` token when prompted).*

---

## 4. Restore the Local Vector Database

Instead of re-embedding all 500,000+ chunks from scratch, pull the pre-computed Parquet shards from Hugging Face (read-only token is enough) and build the local FAISS store:

```bash
# Optional smoke test first (streams 1,000 rows, never touches ./faiss_db)
python download_db.py --limit 1000 --output-dir faiss_db_smoke

# Full restore into ./faiss_db (pins and records the dataset revision it used)
python download_db.py
```

This creates `./faiss_db/`:

| File | Contents |
| --- | --- |
| `hotpot.index` | `faiss.IndexFlatIP` over L2-normalised embeddings (exact cosine search) |
| `documents.db` | SQLite: FAISS position → original id, document text, metadata |
| `manifest.json` | dimension, metric, row count, dataset repo + revision; written last |

The build is written to `faiss_db.staging/`, validated, then published. If `./faiss_db` already exists the script refuses; `--rebuild` replaces it and moves the old store to `faiss_db.old-<timestamp>/` (delete it yourself once happy). Other options: `--batch-size` (default 5000), `--revision <commit>`.

Measured on the full corpus (509,315 chunks): ~1.3 GB download plus ~2.2 GB Hugging Face cache, 2.3 GB `./faiss_db` on disk, ~75 s total on an M4 Max, and 6–7 GB peak RAM during the restore. A query process holds the ~2 GB index plus the embedding model.

`VectorDB` (`vectordb.py`) opens `./faiss_db` and refuses to serve an incomplete or inconsistent store. `query_db()` returns the same `[{"id", "distances", "documents"}]` list as before, where `distances` is cosine distance (`1 - cosine similarity`), lower is better.

**Notes**

- Search is exact (brute force), whereas ChromaDB used approximate HNSW, so the top-k can differ slightly from older ChromaDB runs.
- macOS needs one extra step, see **macOS: OpenMP** below.
- If no store exists, `VectorDB` creates an empty one and the pipeline falls back to embedding every chunk locally (slow). Run `download_db.py` first.

Tests (offline, no Hugging Face / model / Mistral needed):

```bash
python -m unittest discover tests
```

### macOS: OpenMP

The macOS `faiss-cpu`, `torch` and `scikit-learn` wheels each bundle their own copy of the OpenMP runtime (`libomp.dylib`), and `sentence-transformers` loads all three. Recommended: launch Python so that every library shares torch's copy:

```bash
export DYLD_LIBRARY_PATH="$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
python main.py
```

With this, FAISS searches use all cores (about 10 ms per query on the full corpus on an M4 Max, versus about 30 ms single-threaded). Set it in the same shell, after activating the venv. It is ignored by macOS's own `/usr/bin/python3`, so use a Homebrew, python.org or pyenv Python for the venv.

Without it, the pipeline still runs on the fallback: scikit-learn already sets `KMP_DUPLICATE_LIB_OK=True` on import (this was true before the FAISS migration too). `faiss_store.py` detects the duplicate runtime and limits FAISS to one thread for every search, because multi-threaded FAISS next to a second runtime crashes. OpenMP itself calls duplicate runtimes unsupported. Correctness was checked against NumPy on the full corpus, but prefer the shared runtime. If two runtimes are loaded and `KMP_DUPLICATE_LIB_OK` is not set, searches raise a clear error instead of crashing. `download_db.py` does not load torch and is unaffected.

---

## 5. Updating & Uploading New Vectors (Maintainers Only)

If you add new chunks to your local `./faiss_db` store and want to sync the updated collection with the team:

1. Ensure you are logged in with a **Write** access token (`hf auth login`).
2. Run the batched export and upload script:

```bash
python upload_db.py
```

This exports `./faiss_db` into sharded Parquet files (same `id`, `document`, `embedding`, `metadata` schema as before) in `hf_dataset_export/` and pushes them to the `data/` directory of `NLP-CW/OpenQA`. Exported embeddings are the stored L2-normalised vectors.
