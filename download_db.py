"""Restore the precomputed HF embeddings into a local FAISS + SQLite store"""

import argparse
import ast
import os
import shutil
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

from faiss_store import FaissStore

REPO_ID = "NLP-CW/OpenQA"
DEFAULT_DB_PATH = "faiss_db"


def build(batches, output_dir, rebuild=False, expected_rows=None, **manifest_extra) -> Path:
    """Build a store from batches of {"id", "document", "embedding", "metadata"} columns"""
    output = Path(output_dir)
    if output.exists() and not rebuild:
        raise FileExistsError(f"{output} already exists. pass --rebuild to replace it (the old copy is kept)")
    staging = output.with_name(output.name + ".staging")
    if staging.exists():
        print(f"Removing leftover incomplete build {staging}")
        shutil.rmtree(staging)

    start = time.perf_counter()
    store, rows_read = None, 0
    try:
        for batch in batches:
            if store is None:
                store = FaissStore.create(staging, len(batch["embedding"][0]))
            metadatas = [ast.literal_eval(m) if isinstance(m, str) else m for m in batch["metadata"]]
            store.add_batch(batch["id"], batch["document"], batch["embedding"], metadatas)
            rows_read += len(batch["id"])
            print(f"Processed {rows_read} rows ({store.count()} indexed)")
        if store is None:
            raise ValueError("dataset is empty; nothing to build")
        if expected_rows is not None and rows_read != expected_rows:
            raise ValueError(f"read {rows_read} rows but the dataset has {expected_rows}")
        store.save(
            **manifest_extra,
            rows_read=rows_read,
            skipped_duplicates=store.skipped_duplicates,
            build_seconds=round(time.perf_counter() - start, 1),
        )
    finally:
        if store is not None:
            store.close()

    # Reload from disk and check a stored vector finds itself first.
    with FaissStore.open(staging) as check:
        ids, _, vectors, _ = next(check.iter_batches(1))
        if check.search(vectors[0], 1)[0]["id"] != ids[0]:
            raise RuntimeError(f"{staging}: self-search check failed; not publishing")
        print(f"Validated {check.count()} vectors "
              f"({store.skipped_duplicates} identical duplicate rows skipped)")

    if output.exists():
        backup = output.with_name(f"{output.name}.old-{time.strftime('%Y%m%d-%H%M%S')}")
        os.rename(output, backup)
        print(f"Previous store moved to {backup}")
    os.rename(staging, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=DEFAULT_DB_PATH)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--limit", type=int, help="only import the first N rows (smoke test)")
    parser.add_argument("--revision", help="dataset commit to restore (default: latest)")
    parser.add_argument("--rebuild", action="store_true", help="replace an existing store")
    args = parser.parse_args()
    if args.limit is not None and Path(args.output_dir).resolve() == Path(DEFAULT_DB_PATH).resolve():
        parser.error("--limit builds must use a separate --output-dir")
    if Path(args.output_dir).exists() and not args.rebuild:  # fail before downloading
        parser.error(f"{args.output_dir} already exists; pass --rebuild to replace it (the old copy is kept)")

    revision = args.revision or HfApi().dataset_info(REPO_ID).sha
    print(f"Loading {REPO_ID} @ {revision} from Hugging Face.")
    if args.limit is None:
        dataset = load_dataset(REPO_ID, split="train", revision=revision)
        expected = len(dataset)
    else:  
        dataset = load_dataset(REPO_ID, split="train", revision=revision, streaming=True).take(args.limit)
        expected = None

    path = build(
        dataset.iter(batch_size=args.batch_size),
        args.output_dir,
        rebuild=args.rebuild,
        expected_rows=expected,
        dataset_repo=REPO_ID,
        dataset_revision=revision,
        embedding_model="BAAI/bge-large-en-v1.5",
    )
    print(f"Successfully restored into {path}")


if __name__ == "__main__":
    main()
