"""Offline tests: no Hugging Face, model downloads or Mistral. Run: python -m unittest discover tests"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from faiss_store import FaissStore  # noqa: E402


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def new_store(self, dim=3):
        s = FaissStore.create(Path(self.tmp.name) / "store", dim)
        self.addCleanup(s.close)
        return s

    def test_cosine_ranking_and_distances(self):
        s = self.new_store()
        s.add_batch(["same", "orth", "opp"], ["a", "b", "c"],
                    [[1, 0, 0], [0, 1, 0], [-1, 0, 0]], [None, None, None])
        hits = s.search([1, 0, 0], 3)
        self.assertEqual([h["id"] for h in hits], ["same", "orth", "opp"])
        np.testing.assert_allclose([h["distance"] for h in hits], [0, 1, 2], atol=1e-6)

    def test_non_unit_vectors_are_normalised(self):
        s = self.new_store()
        s.add_batch(["near", "far"], ["a", "b"], [[10, 1, 0], [0.1, 0.5, 0]], [None, None])
        hits = s.search([5, 0, 0], 2)
        self.assertEqual([h["id"] for h in hits], ["near", "far"])
        cos = 10 / np.linalg.norm([10, 1, 0])
        self.assertAlmostEqual(hits[0]["distance"], 1 - cos, places=6)

    def test_validation_errors(self):
        s = self.new_store()
        for bad in ([[1, 0]], [[np.nan, 0, 0]], [[np.inf, 0, 0]], [[0, 0, 0]]):
            with self.assertRaises(ValueError):
                s.add_batch(["x"], ["d"], bad, [None])
        with self.assertRaises(ValueError):
            s.add_batch(["x", "y"], ["d"], [[1, 0, 0]], [None])
        self.assertEqual(s.count(), 0)  # nothing written by failed batches
        with self.assertRaises(ValueError):
            s.search([1, 0], 1)

    def test_k_edge_cases(self):
        s = self.new_store()
        self.assertEqual(s.search([1, 0, 0], 5), [])  # empty index
        s.add_batch(["a"], ["d"], [[1, 0, 0]], [None])
        for k in (0, -1):
            with self.assertRaises(ValueError):
                s.search([1, 0, 0], k)
        self.assertEqual(len(s.search([1, 0, 0], 10)), 1)  # k > corpus

    def test_batch_alignment_and_metadata_round_trip(self):
        s = self.new_store(dim=8)
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(50, 8))
        for start in range(0, 50, 7):
            idx = range(start, min(start + 7, 50))
            s.add_batch([f"id{i}" for i in idx], [f"doc{i}" for i in idx],
                        vecs[list(idx)], [{"title": f"t{i}"} for i in idx])
        for i in (0, 13, 49):
            hit = s.search(vecs[i] * 3, 1)[0]
            self.assertEqual((hit["id"], hit["document"], hit["metadata"]),
                             (f"id{i}", f"doc{i}", {"title": f"t{i}"}))
            self.assertAlmostEqual(hit["distance"], 0, places=5)

    def test_duplicates(self):
        s = self.new_store()
        s.add_batch(["a"], ["doc"], [[1, 0, 0]], [{"t": 1}])
        # identical repeat, across and within batches: skipped and counted
        self.assertEqual(s.add_batch(["a", "b", "b"], ["doc", "x", "x"],
                                     [[1, 0, 0], [0, 1, 0], [0, 1, 0]], [{"t": 1}, None, None]), 1)
        self.assertEqual((s.count(), s.skipped_duplicates), (2, 2))
        with self.assertRaises(ValueError):
            s.add_batch(["a"], ["different"], [[1, 0, 0]], [{"t": 1}])
        with self.assertRaises(ValueError):
            s.add_batch(["c", "c"], ["x", "y"], [[1, 0, 0], [0, 1, 0]], [None, None])
        self.assertEqual(s.count(), 2)
        self.assertEqual(s.existing_ids(["a", "b", "zzz"]), {"a", "b"})

    def test_failed_batch_write_leaves_store_aligned(self):
        s = self.new_store()
        s.add_batch(["a"], ["d"], [[1, 0, 0]], [None])
        real_index = s.index
        s.index = mock.Mock(ntotal=1, add=mock.Mock(side_effect=MemoryError("simulated")))
        try:
            with self.assertRaises(MemoryError):
                s.add_batch(["b", "c"], ["e", "f"], [[0, 1, 0], [0, 0, 1]], [None, None])
        finally:
            s.index = real_index
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 1)
        s.add_batch(["b"], ["e"], [[0, 1, 0]], [None])  # positions still line up
        s.save()
        s.close()
        with FaissStore.open(s.path) as r:
            self.assertEqual([h["id"] for h in r.search([0, 1, 0], 2)], ["b", "a"])

    def test_search_from_worker_thread(self):
        import threading
        s = self.new_store()
        s.add_batch(["a"], ["d"], [[1, 0, 0]], [None])
        out = []
        t = threading.Thread(target=lambda: out.append(s.search([1, 0, 0], 1)[0]["id"]))
        t.start()
        t.join()
        self.assertEqual(out, ["a"])

    def test_save_reload_same_results(self):
        s = self.new_store(dim=8)
        rng = np.random.default_rng(1)
        vecs = rng.normal(size=(30, 8))
        s.add_batch([str(i) for i in range(30)], [f"d{i}" for i in range(30)], vecs, [None] * 30)
        q = rng.normal(size=8)
        before = s.search(q, 5)
        s.save(dataset_revision="abc")
        s.close()
        with FaissStore.open(s.path) as r:
            after = r.search(q, 5)
            self.assertEqual(r.manifest["dataset_revision"], "abc")
        self.assertEqual([h["id"] for h in before], [h["id"] for h in after])
        np.testing.assert_allclose([h["distance"] for h in before], [h["distance"] for h in after], atol=1e-6)

    def test_unsaved_rows_are_not_persisted(self):
        s = self.new_store()
        s.add_batch(["a"], ["d"], [[1, 0, 0]], [None])
        s.save()
        s.add_batch(["b"], ["d"], [[0, 1, 0]], [None])
        s.close()  # no save: simulated crash
        with FaissStore.open(s.path) as r:
            self.assertEqual(r.count(), 1)

    def test_missing_and_inconsistent_files_fail(self):
        s = self.new_store()
        with self.assertRaises(FileNotFoundError):  # created but never saved
            FaissStore.open(s.path)
        s.add_batch(["a", "b"], ["d", "e"], [[1, 0, 0], [0, 1, 0]], [None, None])
        s.save()
        s.close()
        manifest = s.path / "manifest.json"
        good = manifest.read_text()
        manifest.write_text(json.dumps({**json.loads(good), "count": 5}))
        with self.assertRaises(ValueError):
            FaissStore.open(s.path)
        manifest.write_text(json.dumps({**json.loads(good), "dimension": 4}))
        with self.assertRaises(ValueError):
            FaissStore.open(s.path)
        manifest.write_text(good)
        (s.path / "documents.db").unlink()
        with self.assertRaises(FileNotFoundError):
            FaissStore.open(s.path)
        with self.assertRaises(FileNotFoundError):
            FaissStore.open(Path(self.tmp.name) / "nope")

    def test_create_refuses_non_empty_dir(self):
        s = self.new_store()
        s.save()
        with self.assertRaises(FileExistsError):
            FaissStore.create(s.path, 3)

    def test_iter_batches(self):
        s = self.new_store()
        s.add_batch(["a", "b", "c"], ["x", "y", "z"], [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
                    [{"t": "A"}, None, {"t": "C"}])
        batches = list(s.iter_batches(2))
        self.assertEqual([b[0] for b in batches], [["a", "b"], ["c"]])
        self.assertEqual(batches[0][3], [{"t": "A"}, None])
        np.testing.assert_allclose(batches[0][2][0], [1, 0, 0])  # normalised



def hf_batches(n=10, dim=4, batch=4, fail_after=None):
    """Synthetic batches shaped like the HF dataset (metadata as str(dict))."""
    rng = np.random.default_rng(2)
    for start in range(0, n, batch):
        if fail_after is not None and start >= fail_after:
            raise RuntimeError("simulated network failure")
        idx = range(start, min(start + batch, n))
        yield {"id": [str(i) for i in idx], "document": [f"doc{i}" for i in idx],
               "embedding": rng.normal(size=(len(idx), dim)).tolist(),
               "metadata": [str({"title": f"t{i}"}) for i in idx]}


class BuildTests(unittest.TestCase):
    def setUp(self):
        from download_db import build
        self.build = build
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "faiss_db"

    def test_build_round_trip(self):
        self.build(hf_batches(), self.out, expected_rows=10, dataset_revision="r1")
        with FaissStore.open(self.out) as s:
            self.assertEqual(s.count(), 10)
            self.assertEqual(s.manifest["dataset_revision"], "r1")
            ids, docs, _, metas = next(s.iter_batches(10))
            self.assertEqual(ids, [str(i) for i in range(10)])
            self.assertEqual(metas[3], {"title": "t3"})
        self.assertFalse(self.out.with_name("faiss_db.staging").exists())

    def test_repeated_restore_is_refused_and_existing_build_protected(self):
        self.build(hf_batches(), self.out)
        with self.assertRaises(FileExistsError):
            self.build(hf_batches(n=3), self.out)
        with FaissStore.open(self.out) as s:
            self.assertEqual(s.count(), 10)

    def test_interrupted_build_keeps_previous(self):
        self.build(hf_batches(), self.out)
        with self.assertRaises(RuntimeError):
            self.build(hf_batches(n=20, fail_after=8), self.out, rebuild=True)
        with FaissStore.open(self.out) as s:
            self.assertEqual(s.count(), 10)
        with self.assertRaises(FileNotFoundError):  # half-built staging is never servable
            FaissStore.open(self.out.with_name("faiss_db.staging"))

    def test_row_count_mismatch_not_published(self):
        with self.assertRaises(ValueError):
            self.build(hf_batches(), self.out, expected_rows=11)
        self.assertFalse(self.out.exists())

    def test_rebuild_keeps_old_copy(self):
        self.build(hf_batches(), self.out)
        self.build(hf_batches(n=5), self.out, rebuild=True)
        with FaissStore.open(self.out) as s:
            self.assertEqual(s.count(), 5)
        backups = list(Path(self.tmp.name).glob("faiss_db.old-*"))
        self.assertEqual(len(backups), 1)
        with FaissStore.open(backups[0]) as s:
            self.assertEqual(s.count(), 10)



class ExportTests(unittest.TestCase):
    def test_export_round_trip_offline(self):
        from download_db import build
        from upload_db import export_parquet
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            src = list(hf_batches(n=10))
            build(iter(src), Path(tmp) / "a")
            with FaissStore.open(Path(tmp) / "a") as s:
                files = export_parquet(s, str(Path(tmp) / "export"), batch_size=4)
            self.assertEqual([Path(f).name for f in files],
                             [f"train-0000{i}-of-00003.parquet" for i in range(3)])
            table = pq.read_table(str(Path(tmp) / "export"))
            self.assertEqual(table.column_names, ["id", "document", "embedding", "metadata"])
            self.assertEqual(table.column("metadata")[0].as_py(), "{'title': 't0'}")
            # exported shards restore into an equivalent store
            rows = table.to_pydict()
            build(iter([rows]), Path(tmp) / "b")
            with FaissStore.open(Path(tmp) / "a") as a, FaissStore.open(Path(tmp) / "b") as b:
                q = np.array(src[0]["embedding"][1])
                self.assertEqual([h["id"] for h in a.search(q, 10)], [h["id"] for h in b.search(q, 10)])
                np.testing.assert_allclose([h["distance"] for h in a.search(q, 10)],
                                           [h["distance"] for h in b.search(q, 10)], atol=1e-6)


class FakeModel:
    """Stands in for SentenceTransformer: 'query X' embeds onto axis X."""
    def __init__(self, *args, **kwargs):
        pass

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, text, **kwargs):
        texts = [text] if isinstance(text, str) else text
        out = np.array([[1.0, 0.1, 0.0] if "alpha" in t else [0.0, 1.0, 0.1] for t in texts], dtype=np.float32)
        return out[0] if isinstance(text, str) else out


class VectorDBTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("MISTRAL_API_KEY", "offline-test")  # settings.py requires it at import
        # On macOS, importing vectordb loads torch's and sklearn's libomp next to faiss's, which earlier
        # tests already started. FakeModel never runs torch compute, so the opt-in fallback is safe here.
        # Set before the import: sklearn initialises its runtime at import time.
        env = mock.patch.dict(os.environ, {"KMP_DUPLICATE_LIB_OK": "TRUE"})
        env.start()
        self.addCleanup(env.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "faiss_db")
        patcher = mock.patch("vectordb.SentenceTransformer", FakeModel)
        import vectordb  # noqa: F401  (import before patching its attribute)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_db(self):
        from vectordb import VectorDB
        db = VectorDB(db_path=self.path)
        self.addCleanup(db.store.close)
        return db

    def test_add_chunks_then_query_db_contract(self):
        db = self.make_db()  # missing store -> empty one, like Chroma get_or_create
        self.assertEqual(db.count(), 0)
        chunks = [{"id": 0, "title": "alpha", "sentences": ["A1.", "A2."]},
                  {"id": 1, "title": "beta", "sentences": ["B1."]}]
        db.add_chunks(chunks)
        db.add_chunks(chunks)  # existing ids are skipped, as before
        self.assertEqual(db.count(), 2)

        hits = db.query_db(query="alpha?", n_results=5)  # n_results > corpus no longer crashes
        self.assertEqual([h["id"] for h in hits], ["0", "1"])
        self.assertEqual(set(hits[0]), {"id", "distances", "documents"})
        self.assertIsInstance(hits[0]["distances"], float)
        self.assertEqual(hits[0]["documents"], "Title: alpha\nSentences: A1. A2.")
        self.assertAlmostEqual(hits[0]["distances"], 0, places=5)
        self.assertLess(hits[0]["distances"], hits[1]["distances"])

        db.store.close()  # persisted: reopen in a fresh VectorDB
        self.assertEqual(self.make_db().query_db("beta", 1)[0]["id"], "1")

    def test_standard_rag_end_to_end_with_mock_llm(self):
        import pandas as pd
        from rag import StandardRAG
        db = self.make_db()
        db.add_chunks([{"id": 0, "title": "alpha", "sentences": ["Alpha is red."]},
                       {"id": 1, "title": "beta", "sentences": ["Beta is blue."]}])
        dataset = SimpleNamespace(df_test=pd.DataFrame(
            {"id": ["q1"], "question": ["What colour is alpha?"], "answer": ["red"]}))
        llm = mock.Mock(model="mock-llm")
        llm.response.return_value = SimpleNamespace(answer="red")

        exp = StandardRAG(dataset=dataset, vectordb=db, llm=llm, top_k=1).run(sample_size=1)

        prompt = llm.response.call_args[0][0]
        self.assertIn("Document 1:\nTitle: alpha\nSentences: Alpha is red.", prompt)
        self.assertEqual(exp["configuration"], {"strategy_name": "StandardRAG", "top_k": 1,
                                                "retrieval_model": "BAAI/bge-large-en-v1.5",
                                                "llm_model": "mock-llm"})
        run = exp["runs"][0]
        self.assertEqual((run["response"], run["retrieved_documents"][0]["id"]), ("red", "0"))
        json.dumps(exp)  # still serialisable by tracking.save_run



@unittest.skipUnless(sys.platform == "darwin", "macOS OpenMP guard")
class OpenMPGuardTests(unittest.TestCase):
    def setUp(self):
        import faiss_store
        self.fs = faiss_store
        patcher = mock.patch.object(faiss_store, "_duplicate_openmp_seen", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_duplicate_runtime_without_opt_in_raises_before_search(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KMP_DUPLICATE_LIB_OK", None)
            with self.assertRaisesRegex(RuntimeError, "Two OpenMP runtimes"):
                self.fs._guard_openmp()

    def test_opt_in_pins_every_searching_thread(self):
        import threading
        import faiss
        seen = []
        def worker():
            self.fs._guard_openmp()
            seen.append(faiss.omp_get_max_threads())
        with mock.patch.dict(os.environ, {"KMP_DUPLICATE_LIB_OK": "TRUE"}):
            t = threading.Thread(target=worker)
            t.start()
            t.join()
        self.assertEqual(seen, [1])


if __name__ == "__main__":
    unittest.main()
