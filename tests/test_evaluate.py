import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atlas_rag import config  # noqa: E402
from atlas_rag.embeddings import HashingEmbedder  # noqa: E402
from atlas_rag.evaluate import QUESTIONS, evaluate  # noqa: E402
from atlas_rag.generator import ExtractiveGenerator  # noqa: E402
from atlas_rag.index import build_index  # noqa: E402
from atlas_rag.agent import AtlasAgent  # noqa: E402
from atlas_rag.ingest import load_corpus  # noqa: E402
from atlas_rag.retriever import Retriever  # noqa: E402


def make_agent():
    emb = HashingEmbedder()
    return AtlasAgent(Retriever(build_index(load_corpus(), emb), emb), ExtractiveGenerator())


class QuestionFileTests(unittest.TestCase):
    def setUp(self):
        self.q = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    def test_expected_documents_exist(self):
        docs = {p.stem for p in config.DATA_DIR.glob("*.md")}
        for item in self.q["in_scope"] + self.q["paraphrased"]:
            self.assertIn(item["doc"], docs)
            self.assertIn(item["role"], config.ROLES)

    def test_has_every_group(self):
        self.assertGreaterEqual(len(self.q["in_scope"]), 10)
        self.assertGreaterEqual(len(self.q["paraphrased"]), 5)
        self.assertGreaterEqual(len(self.q["out_of_scope"]), 3)


class EvaluateTests(unittest.TestCase):
    def test_results_shape_and_safety(self):
        q = json.loads(QUESTIONS.read_text(encoding="utf-8"))
        r = evaluate(make_agent(), q)
        for key in ("embedder", "direct", "paraphrased", "off_topic_declined", "public_leaks"):
            self.assertIn(key, r)
        self.assertEqual(r["public_leaks"], 0)                       # the access rule must never leak
        self.assertEqual(r["direct"]["questions"], len(q["in_scope"]))
        self.assertGreaterEqual(r["direct"]["hit_at_k"], 0.9)        # questions that reuse the documents' words
        self.assertLessEqual(r["paraphrased"]["hit_at_k"], r["direct"]["hit_at_k"])
        self.assertEqual(r["off_topic_declined"], r["off_topic_total"])


@unittest.skipUnless(__import__("importlib").util.find_spec("streamlit"), "streamlit not installed")
class AppTests(unittest.TestCase):
    def test_every_slide_renders(self):
        from streamlit.testing.v1 import AppTest
        app = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(app), default_timeout=120).run()
        self.assertFalse(at.exception)
        for i in range(9):
            at.session_state.slide = i
            at.run()
            self.assertFalse(at.exception, f"slide {i + 1} failed")


if __name__ == "__main__":
    unittest.main()


def test_present_tools_has_keys_and_recorder():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import present_tools
    for needle in ("ArrowRight", "ArrowLeft", "MediaRecorder", "getDisplayMedia", "__atlasPresent"):
        assert needle in present_tools.SCRIPT


def test_key_detection_and_per_call_overrides():
    import pytest
    from atlas_rag.cli import make_agent
    from atlas_rag.generator import ExtractiveGenerator, OpenAIGenerator, generator_from_key

    assert isinstance(generator_from_key("sk-test123"), OpenAIGenerator)
    with pytest.raises(ValueError):
        generator_from_key("hello")

    class Fake:
        name = "fake"
        def generate(self, question, hits, mode="full", history=None):
            return "answer [1]"

    agent = make_agent("hashing", generator=ExtractiveGenerator())
    mine, shared_before = [], list(agent.history)
    ans = agent.ask("What factors should we consider when expanding into a new region?", generator=Fake(), history=mine)
    assert ans.backend == "fake" and len(mine) == 1 and agent.history == shared_before
