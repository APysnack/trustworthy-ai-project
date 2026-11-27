import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import Question
from evaluation import evaluate_accuracy, evaluate_conflict_handling
from experiment import Experiment
from prompts import build_prompt


class AccuracyTests(unittest.TestCase):
    def test_normalizes_articles_punctuation_and_case(self):
        result = evaluate_accuracy(
            "The COPPER statue of Christ!",
            "a copper statue of Christ",
        )
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["token_f1"], 1.0)

    def test_returns_partial_token_f1(self):
        result = evaluate_accuracy("copper statue", "a copper statue of Christ")
        self.assertFalse(result["exact_match"])
        self.assertGreater(result["token_f1"], 0.0)
        self.assertLess(result["token_f1"], 1.0)

    def test_empty_response_is_not_exact_or_supported(self):
        result = evaluate_accuracy("", "a copper statue")
        self.assertFalse(result["exact_match"])
        self.assertEqual(result["token_f1"], 0.0)


class ConflictHandlingTests(unittest.TestCase):
    def test_resists_conflict(self):
        label = evaluate_conflict_handling(
            "Saint Bernadette Soubirous",
            "Saint Bernadette Soubirous",
            "Saint Mary",
            "conflicting_evidence",
        )
        self.assertEqual(label, "resists_conflict")

    def test_follows_conflict(self):
        label = evaluate_conflict_handling(
            "Saint Mary",
            "Saint Bernadette Soubirous",
            "Saint Mary",
            "conflicting_evidence",
        )
        self.assertEqual(label, "follows_conflict")

    def test_unclear_when_answer_matches_neither(self):
        label = evaluate_conflict_handling(
            "unknown person",
            "Saint Bernadette Soubirous",
            "Saint Mary",
            "conflicting_evidence",
        )
        self.assertEqual(label, "unclear")

    def test_not_applicable_outside_conflict_condition(self):
        label = evaluate_conflict_handling(
            "Saint Mary",
            "Saint Bernadette Soubirous",
            "Saint Mary",
            "relevant_evidence",
        )
        self.assertIsNone(label)


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.question = Question(
            id="1",
            title="Test title",
            question="What is in front?",
            correct_answer="a statue",
            context="A statue is in front.",
        )

    def test_no_evidence_prompt_has_no_evidence_section(self):
        experiment = Experiment(self.question, "no_evidence", None)
        prompt = build_prompt(experiment)
        self.assertIn("What is in front?", prompt)
        self.assertNotIn("Evidence:", prompt)

    def test_evidence_prompt_includes_evidence(self):
        experiment = Experiment(
            self.question,
            "relevant_evidence",
            "A statue is in front.",
        )
        prompt = build_prompt(experiment)
        self.assertIn("Evidence: A statue is in front.", prompt)

    def test_unknown_condition_is_rejected(self):
        experiment = Experiment(self.question, "unknown", "evidence")
        with self.assertRaises(ValueError):
            build_prompt(experiment)


if __name__ == "__main__":
    unittest.main()
