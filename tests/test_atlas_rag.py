import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atlas_rag import config  # noqa: E402
from atlas_rag.agent import AtlasAgent  # noqa: E402
from atlas_rag.embeddings import HashingEmbedder  # noqa: E402
from atlas_rag.generator import ClaudeGenerator, ExtractiveGenerator, classify, section_kind  # noqa: E402
from atlas_rag.index import VectorIndex, build_index  # noqa: E402
from atlas_rag.ingest import chunk_document, clean, load_corpus, parse_document, split_words  # noqa: E402
from atlas_rag.retriever import Retriever  # noqa: E402


def make_agent(generator=None, log_dir=None):
    emb = HashingEmbedder()
    index = build_index(load_corpus(), emb)
    return AtlasAgent(Retriever(index, emb), generator or ExtractiveGenerator(), log_dir=log_dir)


class IngestTests(unittest.TestCase):
    def test_frontmatter_and_clean(self):
        meta, body = parse_document("---\ntitle: T\nvisibility: public\n---\nHello   world\n\n\n\nBye")
        self.assertEqual(meta["title"], "T")
        self.assertEqual(body, "Hello world\n\nBye")

    def test_window_overlap(self):
        text = " ".join(str(i) for i in range(100))
        parts = split_words(text, 40, 10)
        self.assertTrue(all(len(p.split()) <= 40 for p in parts))
        self.assertEqual(parts[0].split()[30:], parts[1].split()[:10])
        self.assertEqual(" ".join(parts[-1].split()[-1:]), "99")

    def test_missing_visibility_defaults_to_internal(self):
        chunks = chunk_document("x", "---\ntitle: X\n---\n# A\nSome text here.")
        self.assertEqual(chunks[0].visibility, "internal")

    def test_corpus_loads_with_both_visibilities(self):
        chunks = load_corpus()
        self.assertGreater(len(chunks), 20)
        self.assertEqual({c.visibility for c in chunks}, {"public", "internal"})
        self.assertTrue(all(c.section for c in chunks))


class IndexTests(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        emb = HashingEmbedder()
        idx = build_index(load_corpus(), emb)
        with tempfile.TemporaryDirectory() as d:
            idx.save(Path(d))
            again = VectorIndex.load(Path(d))
        self.assertEqual(len(again.chunks), len(idx.chunks))
        emb2 = HashingEmbedder()
        r1 = Retriever(idx, emb).search("outsourcing dealer support", 2)
        r2 = Retriever(again, emb2).search("outsourcing dealer support", 2)
        self.assertEqual([h.chunk.id for h in r1], [h.chunk.id for h in r2])

    def test_stale_index_is_rebuilt(self):
        import atlas_rag.cli as cli
        from atlas_rag import config as cfg
        with tempfile.TemporaryDirectory() as d:
            old = cfg.INDEX_DIR
            cfg.INDEX_DIR = Path(d)
            try:
                emb = HashingEmbedder()
                idx = build_index(load_corpus()[:5], emb)  # an index built from different content
                idx.save(Path(d))
                orig = cli.get_embedder
                cli.get_embedder = lambda name="auto": HashingEmbedder()
                try:
                    agent = cli.make_agent("hashing", ExtractiveGenerator())
                finally:
                    cli.get_embedder = orig
                self.assertEqual(len(agent.retriever.index.chunks), len(load_corpus()))
            finally:
                cfg.INDEX_DIR = old

    def test_embedder_mismatch_is_refused(self):
        emb = HashingEmbedder()
        idx = build_index(load_corpus(), emb)
        other = HashingEmbedder()
        other.name = "something-else"
        with self.assertRaises(ValueError):
            Retriever(idx, other)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.agent = make_agent()
        self.r = self.agent.retriever

    def test_relevant_document_ranks_first(self):
        top = self.r.search("Should we add an AI assistant for dealers?", 1)[0]
        self.assertEqual(top.chunk.doc, "ai-assistant-rollout-review")
        top = self.r.search("What strategies work for product launches in emerging markets?", 1)[0]
        self.assertEqual(top.chunk.doc, "emerging-market-launch-review")

    def test_public_role_never_sees_internal(self):
        for q in ("What are the dealer pricing tiers?", "outsourcing IT operations", "Tier A discount"):
            hits = self.r.search(q, 10, "public")
            self.assertTrue(hits)
            self.assertTrue(all(h.chunk.visibility == "public" for h in hits), q)

    def test_internal_role_sees_internal(self):
        top = self.r.search("What are the dealer pricing tiers?", 1, "internal")[0]
        self.assertEqual(top.chunk.doc, "dealer-pricing-and-pitch-notes")
        self.assertEqual(top.chunk.visibility, "internal")

    def test_unknown_role_rejected(self):
        with self.assertRaises(ValueError):
            self.r.search("anything", 1, "admin")


class AgentTests(unittest.TestCase):
    def test_answer_has_sources_confidence_and_review_note(self):
        ans = make_agent().ask("Should we add an AI assistant for dealers?")
        self.assertFalse(ans.refused)
        self.assertTrue(ans.sources)
        self.assertIn("[1]", ans.text)
        self.assertIn(ans.confidence, ("High", "Medium", "Low"))
        self.assertIn("person to review", ans.text)

    def test_summary_mode_structure(self):
        ans = make_agent().ask("What are the pros and cons of outsourcing dealer support?", mode="summary")
        for heading in ("**Key factors**", "**Recommended actions**", "**Uncertainty**"):
            self.assertIn(heading, ans.text)

    def test_full_mode_structure(self):
        ans = make_agent().ask("What are the pros and cons of outsourcing dealer support?", mode="full")
        self.assertIn("**Trade-offs and risks**", ans.text)
        self.assertIn("**Recommendation**", ans.text)

    def test_off_topic_is_refused_and_logged(self):
        with tempfile.TemporaryDirectory() as d:
            agent = make_agent(log_dir=d)
            ans = agent.ask("What is the capital of France?")
            self.assertTrue(ans.refused)
            self.assertEqual(ans.sources, [])
            rec = json.loads((Path(d) / "unanswered.jsonl").read_text().splitlines()[0])
            self.assertEqual(rec["question"], "What is the capital of France?")

    def test_internal_question_refused_for_public_but_answered_for_internal(self):
        agent = make_agent()
        self.assertTrue(agent.ask("What are the dealer pricing tiers?", role="public").refused)
        agent.reset()
        ans = agent.ask("What are the dealer pricing tiers?", role="internal")
        self.assertFalse(ans.refused)
        self.assertEqual(ans.sources[0].visibility, "internal")

    def test_followup_uses_previous_question(self):
        agent = make_agent()
        agent.ask("What are the pros and cons of outsourcing dealer support?")
        ans = agent.ask("What are the risks?")
        self.assertTrue(ans.followup)
        self.assertEqual(ans.sources[0].doc, "dealer-support-outsourcing-review")

    def test_standalone_question_is_not_treated_as_followup(self):
        agent = make_agent()
        agent.ask("What are the pros and cons of outsourcing dealer support?")
        ans = agent.ask("Should we add an AI assistant for dealers?")
        self.assertFalse(ans.followup)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            make_agent().ask("hi", mode="poem")


class GeneratorTests(unittest.TestCase):
    class _Block:
        def __init__(self, text):
            self.text = text

    class _Resp:
        def __init__(self, text):
            self.content = [GeneratorTests._Block(text)]

    class FakeClient:
        def __init__(self, fail=False):
            self.fail = fail
            self.calls = []
            self.messages = self

        def create(self, **kw):
            self.calls.append(kw)
            if self.fail:
                raise RuntimeError("api down")
            return GeneratorTests._Resp("**Summary**\nUse a hybrid model [1].")

    def test_claude_generator_gets_only_retrieved_context(self):
        fake = self.FakeClient()
        agent = make_agent(ClaudeGenerator(client=fake, model="test-model"))
        ans = agent.ask("What are the pros and cons of outsourcing dealer support?", role="public")
        self.assertIn("hybrid model", ans.text)
        sent = fake.calls[0]["messages"][0]["content"]
        self.assertIn("Dealer Support Outsourcing Review", sent)
        self.assertNotIn("Tier A", sent)  # internal pricing never reaches the model for the public role
        self.assertIn("ONLY from the numbered context", fake.calls[0]["system"])

    def test_api_failure_falls_back_to_extractive(self):
        agent = make_agent(ClaudeGenerator(client=self.FakeClient(fail=True)))
        ans = agent.ask("What are the pros and cons of outsourcing dealer support?")
        self.assertFalse(ans.refused)
        self.assertIn("fallback", ans.backend)
        self.assertIn("**Trade-offs and risks**", ans.text)

    def test_section_headings_drive_grouping(self):
        self.assertEqual(section_kind("Drawbacks"), "con")
        self.assertEqual(section_kind("Advantages"), "pro")
        self.assertEqual(section_kind("Recommendation"), "rec")
        self.assertEqual(section_kind("Factors to weigh"), "factor")
        self.assertIsNone(section_kind("Background"))

    def test_classify(self):
        self.assertEqual(classify("Outsourcing cut support costs by 22 percent."), "pro")
        self.assertEqual(classify("Handing data to a vendor created security and compliance risk."), "con")
        self.assertEqual(classify("The review recommends a hybrid model."), "rec")
        self.assertEqual(classify("Expansion decisions should weigh dealer density."), "factor")


if __name__ == "__main__":
    unittest.main()
