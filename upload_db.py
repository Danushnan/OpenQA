import os
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from faiss_store import FaissStore

BATCH_SIZE = 5000
OUTPUT_DIR = "hf_dataset_export"


def export_parquet(store: FaissStore, output_dir: str = OUTPUT_DIR, batch_size: int = BATCH_SIZE) -> list[str]:
    """Write the store as Parquet shards with the same schema download_db.py reads"""
    os.makedirs(output_dir, exist_ok=True)
    total_records = store.count()
    total_batches = (total_records // batch_size) + 1
    print(f"Exporting {total_records} chunks from {store.path} in batches of {batch_size}...")

    parquet_files = []
    for file_index, (ids, documents, embeddings, metadatas) in enumerate(store.iter_batches(batch_size)):
        table = pa.table({
            "id": pa.array(ids, type=pa.string()),
            "document": pa.array(documents, type=pa.string()),
            "embedding": pa.array(embeddings.tolist(), type=pa.list_(pa.float32())),
            "metadata": pa.array([str(m) if m else "{}" for m in metadatas], type=pa.string()),
        })
        file_name = f"train-{file_index:05d}-of-{total_batches:05d}.parquet"
        file_path = os.path.join(output_dir, file_name)
        pq.write_table(table, file_path)
        parquet_files.append(file_path)
        print(f"Exported batch file: {file_name} ({file_index * batch_size + len(ids)}/{total_records})")
    return parquet_files


if __name__ == "__main__":
    with FaissStore.open("faiss_db") as store:
        parquet_files = export_parquet(store)

    print("Uploading files to Hugging Face")
    api = HfApi()

    for file_path in parquet_files:
        file_name = os.path.basename(file_path)
        api.upload_file(
            path_or_fileobj=file_path,
            path_in_repo=f"data/{file_name}",
            repo_id="NLP-CW/OpenQA",
            repo_type="dataset"
        )
        print(f"Uploaded: {file_name}")

    print("Successfully uploaded all chunks")
