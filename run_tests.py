"""
tests/run_tests.py
------------------
Unit tests for Phase 2 modules.

All tests mock Ollama responses — no real Ollama connection needed.
No DB connection needed either (salience cache is pre-populated).

Run: python3 tests/run_tests.py
"""

import json
import sys
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import (
    ExtractedEntity, MemoryChunk, SemanticOutput, EventCandidate,
)
from src.pipeline.entity_extractor import EntityExtractor, _normalize
from src.pipeline.salience_calculator import SalienceCalculator
from src.pipeline.event_detector import EventDetector
from src.pipeline.semantic_processor import SemanticProcessor


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _chunk(
    chunk_id=1,
    content="Amaan let's finalize PostgreSQL for EchoMind architecture.",
    participants=None,
    salience=0.40,
):
    return MemoryChunk(
        id=chunk_id, user_id=1, session_id="s1",
        timestamp=datetime(2026, 2, 12, 10, 30, tzinfo=timezone.utc),
        participants=participants or ["Abrar", "Amaan"],
        content_type="message", raw_content=content,
        initial_salience=salience, refined_salience=None,
    )


def _mock_ollama(responses: list[str]):
    """
    Return a mock ollama module whose .chat() cycles through the given
    JSON response strings in order.
    """
    mock = MagicMock()
    mock.chat.side_effect = [
        {"message": {"content": r}} for r in responses
    ]
    return mock


def _entity_json(*entities):
    """Build the JSON string that Ollama would return for entity extraction."""
    return json.dumps([
        {
            "name": e[0],
            "normalized_name": e[1],
            "entity_type": e[2],
            "role_in_event": e[3],
        }
        for e in entities
    ])


def _enrich_json(relationships=None, event_candidates=None, event_type="discussion", summary="Test summary."):
    return json.dumps({
        "relationships": relationships or [],
        "event_candidates": event_candidates or ["Test event"],
        "event_type": event_type,
        "summary": summary,
    })


def _salience_json(score: float):
    return json.dumps({"salience": score})


# ──────────────────────────────────────────────────────────────
# _normalize helper (not LLM-dependent)
# ──────────────────────────────────────────────────────────────

class TestNormalize(unittest.TestCase):
    def test_lowercase(self):      self.assertEqual(_normalize("Amaan"), "amaan")
    def test_strip(self):          self.assertEqual(_normalize("  amaan  "), "amaan")
    def test_no_punctuation(self): self.assertEqual(_normalize("pgvector!"), "pgvector")
    def test_collapse_spaces(self):self.assertEqual(_normalize("echo  mind"), "echo mind")


# ──────────────────────────────────────────────────────────────
# EntityExtractor — mocked Ollama
# ──────────────────────────────────────────────────────────────

class TestEntityExtractor(unittest.TestCase):

    def _make_extractor(self, ollama_responses: list[str]) -> EntityExtractor:
        mock_ollama = _mock_ollama(
            # First call is the ping in __init__, rest are real calls
            [json.dumps({"salience": 0.5})] + ollama_responses
        )
        with patch.dict("sys.modules", {"ollama": mock_ollama}):
            ex = EntityExtractor(model="mistral")
        ex._client = mock_ollama
        return ex

    def test_extracts_people_and_tool(self):
        ex = self._make_extractor([
            _entity_json(
                ("Amaan",      "amaan",      "person",  "participant"),
                ("Abrar",      "abrar",      "person",  "participant"),
                ("PostgreSQL", "postgresql", "tool",    "subject"),
                ("EchoMind",   "echomind",   "project", "subject"),
            )
        ])
        entities = ex.extract(_chunk())
        names = {e.normalized_name for e in entities}
        self.assertIn("amaan", names)
        self.assertIn("postgresql", names)
        self.assertIn("echomind", names)

    def test_entity_types_correct(self):
        ex = self._make_extractor([
            _entity_json(
                ("Amaan",      "amaan",      "person",  "participant"),
                ("PostgreSQL", "postgresql", "tool",    "subject"),
                ("EchoMind",   "echomind",   "project", "subject"),
            )
        ])
        entities = {e.normalized_name: e for e in ex.extract(_chunk())}
        self.assertEqual(entities["amaan"].entity_type,      "person")
        self.assertEqual(entities["postgresql"].entity_type, "tool")
        self.assertEqual(entities["echomind"].entity_type,   "project")

    def test_deduplication(self):
        ex = self._make_extractor([
            _entity_json(
                ("PostgreSQL", "postgresql", "tool", "subject"),
                ("PostgreSQL", "postgresql", "tool", "subject"),  # duplicate
            )
        ])
        entities = [e for e in ex.extract(_chunk()) if e.normalized_name == "postgresql"]
        self.assertEqual(len(entities), 1)

    def test_invalid_entity_type_clamped_to_topic(self):
        ex = self._make_extractor([
            _entity_json(
                ("EchoMind", "echomind", "unknown_type", "subject"),
            )
        ])
        entities = ex.extract(_chunk())
        self.assertEqual(entities[0].entity_type, "topic")

    def test_invalid_role_clamped_to_mentioned(self):
        ex = self._make_extractor([
            _entity_json(
                ("EchoMind", "echomind", "project", "invalid_role"),
            )
        ])
        entities = ex.extract(_chunk())
        self.assertEqual(entities[0].role_in_event, "mentioned")

    def test_raises_on_empty_entity_list(self):
        ex = self._make_extractor(["[]"])
        with self.assertRaises(ValueError):
            ex.extract(_chunk())

    def test_raises_on_invalid_json(self):
        ex = self._make_extractor(["NOT JSON AT ALL"])
        with self.assertRaises(ValueError):
            ex.extract(_chunk())

    def test_negated_tool_still_extracted(self):
        """MongoDB mentioned in a rejection should still be in the knowledge graph."""
        ex = self._make_extractor([
            _entity_json(
                ("MongoDB",    "mongodb",    "tool",    "mentioned"),
                ("PostgreSQL", "postgresql", "tool",    "subject"),
                ("EchoMind",   "echomind",   "project", "subject"),
            )
        ])
        c = _chunk(content="Don't use MongoDB, we decided on PostgreSQL for EchoMind.")
        names = {e.normalized_name for e in ex.extract(c)}
        self.assertIn("mongodb", names)
        self.assertIn("postgresql", names)

    def test_markdown_fence_stripped(self):
        """Ollama sometimes wraps JSON in ```json fences."""
        raw = "```json\n" + _entity_json(("EchoMind", "echomind", "project", "subject")) + "\n```"
        ex = self._make_extractor([raw])
        entities = ex.extract(_chunk())
        self.assertEqual(entities[0].normalized_name, "echomind")


# ──────────────────────────────────────────────────────────────
# SalienceCalculator — mocked Ollama + pre-populated tracked cache
# ──────────────────────────────────────────────────────────────

class TestSalienceCalculator(unittest.TestCase):

    def _make_calc(self, llm_score: float) -> SalienceCalculator:
        mock_ollama = _mock_ollama(
            [json.dumps({"salience": 0.5}),   # ping in __init__
             _salience_json(llm_score)]        # real scoring call
        )
        with patch.dict("sys.modules", {"ollama": mock_ollama}):
            calc = SalienceCalculator(model="mistral")
        calc._client  = mock_ollama
        calc._tracked = {
            "echomind":   0.20,
            "postgresql": 0.10,
            "amaan":      0.15,
            "abrar":      0.15,
        }
        return calc

    def test_high_llm_score_raises_salience(self):
        calc = self._make_calc(llm_score=0.9)
        c = _chunk(salience=0.40)
        score = calc.compute(c, [])
        self.assertGreater(score, 0.40)

    def test_tracked_entity_boost_applied(self):
        calc = self._make_calc(llm_score=0.5)
        c = _chunk(salience=0.40)
        entities = [ExtractedEntity("EchoMind", "echomind", "project", "subject")]
        score_with    = calc.compute(c, entities)

        calc2 = self._make_calc(llm_score=0.5)
        score_without = calc2.compute(c, [])
        self.assertGreater(score_with, score_without)

    def test_multi_participant_boost(self):
        c3 = _chunk(participants=["A", "B", "C"], salience=0.50)
        c1 = _chunk(participants=["A"],            salience=0.50)

        calc3 = self._make_calc(llm_score=0.5)
        calc1 = self._make_calc(llm_score=0.5)
        self.assertGreater(calc3.compute(c3, []), calc1.compute(c1, []))

    def test_score_never_exceeds_ceiling(self):
        calc = self._make_calc(llm_score=1.0)
        c = _chunk(participants=["A", "B", "C"], salience=0.95)
        entities = [
            ExtractedEntity("EchoMind",   "echomind",   "project", "subject"),
            ExtractedEntity("PostgreSQL", "postgresql", "tool",    "subject"),
            ExtractedEntity("Amaan",      "amaan",      "person",  "participant"),
        ]
        self.assertLessEqual(calc.compute(c, entities), 1.0)

    def test_llm_failure_returns_zero_boost(self):
        """If LLM salience call fails, boost is 0.0 — no crash."""
        mock_ollama = _mock_ollama([
            json.dumps({"salience": 0.5}),  # ping
            "INVALID JSON",                  # scoring call fails
        ])
        with patch.dict("sys.modules", {"ollama": mock_ollama}):
            calc = SalienceCalculator(model="mistral")
        calc._client  = mock_ollama
        calc._tracked = {}
        c = _chunk(salience=0.50)
        # Should not raise; LLM failure is logged as warning and treated as 0 boost
        score = calc.compute(c, [])
        self.assertGreater(score, 0.50 - 0.001)  # LLM boost is 0, other structural boosts may still apply
        self.assertLess(score, 0.70)  # but score should still be modest


# ──────────────────────────────────────────────────────────────
# EventDetector — no Ollama dependency; reads from SemanticOutput
# ──────────────────────────────────────────────────────────────

class TestEventDetector(unittest.TestCase):

    def _det(self, threshold=0.6):
        d = EventDetector()
        d._threshold_cache[1] = threshold
        return d

    def _sem(self, salience, event_type="discussion", candidates=None, summary="Test summary."):
        return SemanticOutput(
            chunk_id=1, entities=[], relationships=[],
            event_candidates=candidates or ["Test event title"],
            event_type=event_type,
            refined_salience=salience,
            summary=summary,
        )

    def test_below_threshold_returns_none(self):
        self.assertIsNone(self._det().detect(_chunk(), self._sem(0.55)))

    def test_above_threshold_returns_candidate(self):
        result = self._det().detect(_chunk(), self._sem(0.80))
        self.assertIsNotNone(result)
        self.assertIsInstance(result, EventCandidate)

    def test_event_type_from_llm_output(self):
        result = self._det().detect(_chunk(), self._sem(0.80, event_type="decision"))
        self.assertEqual(result.event_type, "decision")

    def test_all_valid_event_types(self):
        for etype in ("decision", "meeting", "task", "discussion", "milestone", "other"):
            result = self._det().detect(_chunk(), self._sem(0.80, event_type=etype))
            self.assertEqual(result.event_type, etype)

    def test_invalid_event_type_clamped_to_other(self):
        result = self._det().detect(_chunk(), self._sem(0.80, event_type="gossip"))
        self.assertEqual(result.event_type, "other")

    def test_title_from_event_candidates(self):
        result = self._det().detect(_chunk(), self._sem(0.80, candidates=["EchoMind API Finalisation"]))
        self.assertEqual(result.title, "EchoMind API Finalisation")

    def test_title_falls_back_to_summary_when_no_candidates(self):
        # Build SemanticOutput directly with an empty candidates list
        sem = SemanticOutput(
            chunk_id=1, entities=[], relationships=[],
            event_candidates=[],          # explicitly empty — no LLM title
            event_type="decision",
            refined_salience=0.80,
            summary="We agreed to use PostgreSQL for EchoMind.",
        )
        result = self._det().detect(_chunk(), sem)
        # Title should be taken from the summary since candidates is empty
        self.assertIn("PostgreSQL", result.title)

    def test_salience_score_stored_on_candidate(self):
        result = self._det().detect(_chunk(), self._sem(0.87))
        self.assertAlmostEqual(result.salience_score, 0.87)


# ──────────────────────────────────────────────────────────────
# SemanticProcessor — mocked Ollama end-to-end
# ──────────────────────────────────────────────────────────────

class TestSemanticProcessor(unittest.TestCase):

    def _make_processor(self, entity_response: str, enrich_response: str, salience_score: float):
        """
        Build a SemanticProcessor with a mock Ollama client.
        Call order per chunk:
          1. EntityExtractor ping   (init)
          2. SalienceCalculator ping (init)
          3. SemanticProcessor ping  (init)
          4. EntityExtractor.extract → entity_response
          5. SalienceCalculator._llm_salience → salience_score
          6. SemanticProcessor._enrich → enrich_response
        """
        mock_ollama = _mock_ollama([
            # 3 pings during __init__ chain
            '{"salience": 0.5}',
            '{"salience": 0.5}',
            '{"salience": 0.5}',
            # real calls
            entity_response,
            _salience_json(salience_score),
            enrich_response,
        ])
        with patch.dict("sys.modules", {"ollama": mock_ollama}):
            proc = SemanticProcessor(model="mistral")
        # Wire the mock into every nested client
        proc._client                               = mock_ollama
        proc.entity_extractor._client              = mock_ollama
        proc.salience_calculator._client           = mock_ollama
        proc.salience_calculator._tracked          = {
            "echomind": 0.20, "postgresql": 0.10,
            "amaan": 0.15, "abrar": 0.15, "abdullah": 0.15,
        }
        return proc

    def test_returns_semantic_output(self):
        proc = self._make_processor(
            entity_response=_entity_json(
                ("Amaan", "amaan", "person", "participant"),
                ("EchoMind", "echomind", "project", "subject"),
            ),
            enrich_response=_enrich_json(
                event_type="decision",
                event_candidates=["EchoMind architecture decision"],
                summary="Amaan proposed finalising PostgreSQL for EchoMind.",
            ),
            salience_score=0.8,
        )
        out = proc.process(_chunk())
        self.assertIsInstance(out, SemanticOutput)
        self.assertEqual(out.chunk_id, 1)

    def test_entities_present_in_output(self):
        proc = self._make_processor(
            entity_response=_entity_json(
                ("Amaan",      "amaan",      "person",  "participant"),
                ("PostgreSQL", "postgresql", "tool",    "subject"),
                ("EchoMind",   "echomind",   "project", "subject"),
            ),
            enrich_response=_enrich_json(summary="Team discussed using PostgreSQL."),
            salience_score=0.7,
        )
        out = proc.process(_chunk())
        names = {e.normalized_name for e in out.entities}
        self.assertIn("amaan", names)
        self.assertIn("postgresql", names)
        self.assertIn("echomind", names)

    def test_event_type_passed_through(self):
        proc = self._make_processor(
            entity_response=_entity_json(("Amaan", "amaan", "person", "participant")),
            enrich_response=_enrich_json(event_type="meeting", summary="Meeting scheduled."),
            salience_score=0.6,
        )
        out = proc.process(_chunk())
        self.assertEqual(out.event_type, "meeting")

    def test_refined_salience_above_initial(self):
        proc = self._make_processor(
            entity_response=_entity_json(
                ("Amaan",    "amaan",    "person",  "participant"),
                ("EchoMind", "echomind", "project", "subject"),
            ),
            enrich_response=_enrich_json(summary="High importance discussion."),
            salience_score=0.9,   # LLM gives high importance
        )
        c = _chunk(salience=0.40, participants=["Abrar", "Amaan", "Abdullah"])
        out = proc.process(c)
        self.assertGreater(out.refined_salience, c.initial_salience)

    def test_all_seed_chunks(self):
        """Run all 4 original seed chunks through the processor."""
        seed_data = [
            ("Amaan let's finalize PostgreSQL for EchoMind architecture.", ["Abrar", "Amaan"]),
            ("We should discuss the EchoMind database design tomorrow.",    ["Amaan", "Abdullah"]),
            ("Abdullah suggested using pgvector for semantic search.",      ["Abrar", "Abdullah"]),
            ("Meeting scheduled tomorrow to finalize the EchoMind API.",   ["Abrar", "Amaan", "Abdullah"]),
        ]
        for i, (content, parts) in enumerate(seed_data, 1):
            proc = self._make_processor(
                entity_response=_entity_json(
                    (parts[0], parts[0].lower(), "person", "participant"),
                    ("EchoMind", "echomind", "project", "subject"),
                ),
                enrich_response=_enrich_json(
                    event_type="discussion",
                    event_candidates=[f"Chunk {i} event"],
                    summary=content[:80],
                ),
                salience_score=0.7,
            )
            c = _chunk(i, content, parts)
            out = proc.process(c)
            self.assertGreater(out.refined_salience, 0,    f"Chunk {i}: salience > 0")
            self.assertGreater(len(out.entities), 0,       f"Chunk {i}: entities found")
            self.assertIsInstance(out.event_type, str,     f"Chunk {i}: event_type is str")
            self.assertIsInstance(out.summary, str,        f"Chunk {i}: summary is str")


# ──────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in [
        TestNormalize,
        TestEntityExtractor,
        TestSalienceCalculator,
        TestEventDetector,
        TestSemanticProcessor,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)