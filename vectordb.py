import gc
import time
import os
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from faiss_store import FaissStore

class VectorDB:
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", db_path: str = "faiss_db"):
        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name,
            device="cuda" if torch.cuda.is_available() else "cpu",
            model_kwargs={"torch_dtype": torch.float16},
        )
        if os.path.exists(db_path):
            self.store = FaissStore.open(db_path)
        else:
            print(f"WARNING: no vector store at {db_path}; creating an empty one. "
                  "Run `python download_db.py` to restore the precomputed embeddings instead.")
            self.store = FaissStore.create(db_path, self.model.get_sentence_embedding_dimension())
            self.store.save()

    def count(self) -> int:
        return self.store.count()

    def add_chunks(
        self,
        chunks: list[dict],
        gpu_batch_size: int = 128,
        db_batch_size: int = 5000,
    ) -> None:
        start = time.perf_counter()

        # Sort indices by text length to eliminate GPU padding waste
        sorted_indices = sorted(
            range(len(chunks)),
            key=lambda idx: len(chunks[idx]["title"])
            + sum(map(len, chunks[idx]["sentences"])),
        )

        progress_bar = tqdm(
            total=len(sorted_indices),
            desc="Indexing HotpotQA",
            unit="chunks",
        )

        for i in range(0, len(sorted_indices), db_batch_size):
            batch_idx = sorted_indices[i : i + db_batch_size]
            candidate_ids = [str(chunks[idx]["id"]) for idx in batch_idx]

            existing_ids = self.store.existing_ids(candidate_ids)
            filtered_idx = [
                idx
                for idx in batch_idx
                if str(chunks[idx]["id"]) not in existing_ids
            ]

            if not filtered_idx:
                progress_bar.update(len(batch_idx))
                continue

            ids = [str(chunks[idx]["id"]) for idx in filtered_idx]
            documents = [
                f"Title: {chunks[idx]['title']}\nSentences: {' '.join(chunks[idx]['sentences'])}"
                for idx in filtered_idx
            ]
            metadatas = [{"title": chunks[idx]["title"]} for idx in filtered_idx]

            with torch.inference_mode():
                embeddings = self.model.encode(
                    documents,
                    batch_size=gpu_batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )

            torch.cuda.empty_cache()

            self.store.add_batch(ids, documents, embeddings, metadatas)

            del ids, documents, metadatas, embeddings
            progress_bar.update(len(batch_idx))

        progress_bar.close()
        self.store.save()
        gc.collect()
        elapsed = time.perf_counter() - start
        print(
            f"Done! Total collection count: {self.count()} (took {elapsed:.2f}s)"
        )

    def query_db(
        self,
        query: str,
        n_results: int = 3
    ) -> list[dict]:
        
        with torch.inference_mode():
            embedding = self.model.encode(
                query,
                normalize_embeddings=True
            )

        torch.cuda.empty_cache()

        return [
            {"id": hit["id"], "distances": hit["distance"], "documents": hit["document"]}
            for hit in self.store.search(embedding, n_results)
        ]