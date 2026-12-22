import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import faiss

from store_checks import validate_alignment


class StoreTests(unittest.TestCase):
    def test_shipped_index(self):
        folder = Path(__file__).resolve().parents[1] / "embeddings"
        index = faiss.read_index(str(folder / "wiki_faiss.index"))
        docs = json.loads((folder / "doc_store.json").read_text(encoding="utf-8"))
        validate_alignment(index, docs)
        self.assertGreater(index.ntotal, 0)

    def test_misaligned_store(self):
        for docs in [{}, {"1": {"text": "wrong ID"}}, {"0": {}}]:
            with self.assertRaises(ValueError):
                validate_alignment(SimpleNamespace(d=384, ntotal=1), docs)
