import json
import unittest
from pathlib import Path

from rag.ingest.clean_chunks import clean_and_chunk_sources
from rag.ingest.scrape_sources import load_curated_sources

ROOT = Path(__file__).resolve().parents[1]


class ProjectDataTests(unittest.TestCase):
    def test_corpus_matches_curated_sources(self):
        chunks = clean_and_chunk_sources(load_curated_sources())
        corpus = (ROOT / "rag/knowledge_chunks.jsonl").read_text(encoding="utf-8")
        self.assertTrue(chunks)
        self.assertEqual(len({item["id"] for item in chunks}), len(chunks))
        self.assertEqual(chunks, [json.loads(line) for line in corpus.splitlines()])

    def test_sample_scenarios(self):
        examples = json.loads((ROOT / "experiments/scenarios.json").read_text(encoding="utf-8"))
        self.assertEqual({item["context"] for item in examples}, {"mobility", "energy", "digital"})
        for item in examples:
            with self.subTest(example=item):
                profile = item["profile"]
                self.assertTrue(profile["location"].strip())
                self.assertGreaterEqual(profile["commute_distance_km"], 0)
                self.assertIsInstance(profile["mobility_aid"], bool)
