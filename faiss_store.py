"""FAISS (vectors) + SQLite (documents/metadata) store. No embedding model here"""

import ctypes
import json
import os
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np

SCHEMA_VERSION = 1
INDEX_FILE = "hotpot.index"
DB_FILE = "documents.db"
MANIFEST_FILE = "manifest.json"

_duplicate_openmp_seen = False


def _guard_openmp() -> None:
    """macOS: the faiss-cpu and torch wheels each bundle libomp. Two loaded copies abort the
    process (OMP Error #15) on faiss's first parallel region, so check before searching.
    See README "macOS: OpenMP" for the supported single-runtime setup."""
    global _duplicate_openmp_seen
    if sys.platform != "darwin":
        return
    if not _duplicate_openmp_seen:  # copies are never unloaded, so True is final
        dyld = ctypes.CDLL(None)
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        names = (dyld._dyld_get_image_name(i) for i in range(dyld._dyld_image_count()))
        _duplicate_openmp_seen = len({n for n in names if n and n.endswith(b"/libomp.dylib")}) > 1
    if not _duplicate_openmp_seen:
        return
    if os.environ.get("KMP_DUPLICATE_LIB_OK", "").upper() != "TRUE":
        raise RuntimeError(
            "Two OpenMP runtimes are loaded (faiss-cpu's and torch's); searching would crash. "
            "Launch with torch's runtime shared, e.g.\n"
            '  DYLD_LIBRARY_PATH="$(python -c \'import torch, os; '
            'print(os.path.join(os.path.dirname(torch.__file__), "lib"))\')" python main.py\n'
            "or opt in to the unsupported KMP_DUPLICATE_LIB_OK=TRUE fallback. See README."
        )
    faiss.omp_set_num_threads(1)


class FaissStore:
    def __init__(self, path: Path, index, conn: sqlite3.Connection, manifest: dict):
        self.path = path
        self.index = index
        self.conn = conn
        self.manifest = manifest
        self.dimension = index.d
        self.skipped_duplicates = 0

    @classmethod
    def create(cls, path, dimension: int) -> "FaissStore":
        """Start a new, empty store. Nothing is valid on disk until save()."""
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(f"{path} already exists and is not empty")
        path.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path / DB_FILE, check_same_thread=False)
        conn.execute(
            """CREATE TABLE documents (
                vector_id INTEGER PRIMARY KEY,
                original_id TEXT NOT NULL UNIQUE,
                document TEXT NOT NULL,
                metadata_json TEXT
            )"""
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "dimension": dimension,
            "metric": "inner_product",
            "normalized": True,
            "count": 0,
        }
        return cls(path, faiss.IndexFlatIP(dimension), conn, manifest)

    @classmethod
    def open(cls, path) -> "FaissStore":
        """Load an existing store, refusing anything incomplete or inconsistent."""
        path = Path(path)
        for name in (MANIFEST_FILE, INDEX_FILE, DB_FILE):
            if not (path / name).is_file():
                raise FileNotFoundError(
                    f"{path / name} is missing; the store is incomplete. "
                    "Rebuild it with: python download_db.py --rebuild"
                )
        manifest = json.loads((path / MANIFEST_FILE).read_text())
        if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("metric") != "inner_product":
            raise ValueError(f"{path}: unsupported manifest {manifest}")

        index = faiss.read_index(str(path / INDEX_FILE))
        if index.d != manifest["dimension"] or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError(f"{path}: index dimension/metric does not match manifest")

        conn = sqlite3.connect(path / DB_FILE, check_same_thread=False)
        n, lo, hi = conn.execute(
            "SELECT COUNT(*), MIN(vector_id), MAX(vector_id) FROM documents"
        ).fetchone()
        if not (n == index.ntotal == manifest["count"]) or (n and (lo, hi) != (0, n - 1)):
            conn.close()
            raise ValueError(
                f"{path}: inconsistent store (index={index.ntotal}, sqlite={n}, "
                f"manifest={manifest['count']}, ids={lo}..{hi}). "
                "Rebuild it with: python download_db.py --rebuild"
            )
        return cls(path, index, conn, manifest)

    def _prepare(self, embeddings) -> np.ndarray:
        x = np.array(embeddings, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dimension:
            raise ValueError(f"expected embeddings of shape (n, {self.dimension}), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("embeddings contain NaN or Inf")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("embeddings contain a zero-norm vector")
        return np.ascontiguousarray(x / norms)

    def _rows_by_original_id(self, ids) -> dict:
        ids = list(ids)
        if not ids:
            return {}
        rows = self.conn.execute(
            f"SELECT original_id, document, metadata_json FROM documents "
            f"WHERE original_id IN ({','.join('?' * len(ids))})",
            ids,
        )
        return {r[0]: (r[1], r[2]) for r in rows}

    def existing_ids(self, ids) -> set:
        return set(self._rows_by_original_id(ids))

    def add_batch(self, ids, documents, embeddings, metadatas) -> int:
        """Append a batch. Returns how many rows were added."""
        ids, documents, metadatas = list(ids), list(documents), list(metadatas)
        if not (len(ids) == len(documents) == len(metadatas) == len(embeddings)):
            raise ValueError("ids, documents, embeddings and metadatas must have the same length")
        if not ids:
            return 0
        if not all(isinstance(i, str) for i in ids):
            raise TypeError("ids must be strings")
        vectors = self._prepare(embeddings)

        seen = self._rows_by_original_id(ids)
        keep, rows = [], []
        for i, (id_, doc, meta) in enumerate(zip(ids, documents, metadatas)):
            meta_json = None if meta is None else json.dumps(meta, sort_keys=True)
            if id_ in seen:
                if seen[id_] != (doc, meta_json):
                    raise ValueError(f"conflicting duplicate id {id_!r}: different document or metadata")
                self.skipped_duplicates += 1
                continue
            seen[id_] = (doc, meta_json)
            rows.append((self.index.ntotal + len(keep), id_, doc, meta_json))
            keep.append(i)

        if keep:
            if not self.conn.in_transaction:
                self.conn.execute("BEGIN")  
            self.conn.execute("SAVEPOINT add_batch")
            try:
                self.conn.executemany("INSERT INTO documents VALUES (?, ?, ?, ?)", rows)
                self.index.add(vectors[keep])
            except BaseException:
                self.conn.execute("ROLLBACK TO add_batch")
                raise
            finally:
                self.conn.execute("RELEASE add_batch")
        return len(keep)

    def search(self, query_embedding, k: int) -> list[dict]:
        """Top-k by cosine similarity, best first. distance = 1 - cosine (Chroma's cosine space)."""
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        query = self._prepare(np.atleast_2d(query_embedding))
        if query.shape[0] != 1:
            raise ValueError("search takes a single query embedding")
        k = min(k, self.index.ntotal)
        if k == 0:
            return []

        _guard_openmp()
        sims, vids = self.index.search(query, k)
        hits = [(int(v), float(s)) for v, s in zip(vids[0], sims[0]) if v != -1]
        rows = {
            r[0]: r
            for r in self.conn.execute(
                f"SELECT vector_id, original_id, document, metadata_json FROM documents "
                f"WHERE vector_id IN ({','.join('?' * len(hits))})",
                [v for v, _ in hits],
            )
        }
        results = []
        for v, sim in hits:  
            if v not in rows:
                raise RuntimeError(f"{self.path}: FAISS position {v} has no SQLite row")
            _, original_id, document, meta_json = rows[v]
            results.append({
                "id": original_id,
                "document": document,
                "metadata": None if meta_json is None else json.loads(meta_json),
                "distance": 1.0 - sim,
            })
        return results

    def count(self) -> int:
        return self.index.ntotal

    def iter_batches(self, batch_size: int = 5000):
        """Yield (ids, documents, embeddings, metadatas) in vector_id order"""
        for start in range(0, self.index.ntotal, batch_size):
            rows = self.conn.execute(
                "SELECT original_id, document, metadata_json FROM documents "
                "WHERE vector_id >= ? AND vector_id < ? ORDER BY vector_id",
                (start, start + batch_size),
            ).fetchall()
            yield (
                [r[0] for r in rows],
                [r[1] for r in rows],
                self.index.reconstruct_n(start, len(rows)),
                [None if r[2] is None else json.loads(r[2]) for r in rows],
            )

    def save(self, **manifest_extra) -> None:
        """Persist index, then commit SQLite, then write the manifest"""
        self.manifest.update(manifest_extra, count=self.index.ntotal)
        tmp = self.path / (INDEX_FILE + ".tmp")
        faiss.write_index(self.index, str(tmp))
        os.replace(tmp, self.path / INDEX_FILE)
        self.conn.commit()
        tmp = self.path / (MANIFEST_FILE + ".tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2))
        os.replace(tmp, self.path / MANIFEST_FILE)

    def close(self) -> None:
        self.conn.close()  

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
