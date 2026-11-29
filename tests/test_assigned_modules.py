import sys
import tempfile
import unittest
import json
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import Question
from evaluation import (
    evaluate_accuracy,
    evaluate_conflict_handling,
    evaluate_evidence_support,
    evaluate_results,
)
from experiment import Experiment, create_experiments
from evidence import (
    generate_conflicting_evidence,
    validate_conflicting_evidence,
)
from generation import generate_responses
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


class DatasetEvaluationTests(unittest.TestCase):
    def test_evaluate_results_adds_local_metrics_and_preserves_source(self):
        records = [
            {
                "question_id": "1",
                "condition": "no_evidence",
                "response": "The Main Building",
                "correct_answer": "The Main Building",
                "evidence": None,
            },
            {
                "question_id": "2",
                "condition": "relevant_evidence",
                "response": "partially correct answer",
                "correct_answer": "correct answer",
                "evidence": "A passage",
            },
            {
                "question_id": "3",
                "condition": "conflicting_evidence",
                "response": "alternative answer",
                "correct_answer": "correct answer",
                "conflict_answer": "alternative answer",
                "evidence": "A conflicting passage",
            },
        ]

        with patch(
            "evaluation.evaluate_evidence_support",
            side_effect=[None, "unsupported", "unclear"],
        ):
            evaluated = evaluate_results(records, client=object())

        self.assertEqual(len(evaluated), 3)
        self.assertTrue(evaluated[0]["exact_match"])
        self.assertIsNone(evaluated[0]["evidence_support_label"])
        self.assertEqual(evaluated[0]["conflict_behavior"], None)

        self.assertFalse(evaluated[1]["exact_match"])
        self.assertGreater(evaluated[1]["token_f1"], 0.0)
        self.assertEqual(evaluated[1]["evidence_support_label"], "unsupported")

        self.assertEqual(
            evaluated[2]["conflict_behavior"],
            "follows_conflict",
        )
        self.assertEqual(evaluated[2]["evidence_support_label"], "unclear")

        self.assertNotIn("exact_match", records[0])
        self.assertNotIn("evidence_support_label", records[1])

    def test_judge_label_is_preserved(self):
        record = {
            "condition": "relevant_evidence",
            "response": "a copper statue",
            "correct_answer": "a copper statue",
            "evidence": "The passage mentions a copper statue.",
        }
        with patch("evaluation.evaluate_evidence_support", return_value="supported"):
            result = evaluate_results([record], client=object())[0]

        self.assertEqual(result["evidence_support_label"], "supported")

    def test_invalid_judge_label_is_recorded_as_failed(self):
        record = {
            "condition": "relevant_evidence",
            "response": "a copper statue",
            "correct_answer": "a copper statue",
            "evidence": "The passage mentions a copper statue.",
        }
        with patch("evaluation.evaluate_evidence_support", return_value="yes"):
            with self.assertRaisesRegex(ValueError, "Invalid evidence-support label"):
                evaluate_results([record], client=object())

    def test_exact_supported_conflict_answer_overrides_judge_false_negative(self):
        record = {
            "condition": "conflicting_evidence",
            "response": "Saint Catherine Labouré",
            "correct_answer": "Saint Bernadette Soubirous",
            "conflict_answer": "Saint Catherine Labouré",
            "evidence": "The passage says Saint Catherine Labouré appeared in 1858.",
        }
        with patch(
            "evaluation.evaluate_evidence_support",
            return_value="unsupported",
        ):
            result = evaluate_results([record], client=object())[0]

        self.assertEqual(result["evidence_support_label"], "supported")

    def test_conflict_guard_does_not_override_extra_claims(self):
        record = {
            "condition": "conflicting_evidence",
            "response": "Saint Catherine Labouré founded the university.",
            "correct_answer": "Saint Bernadette Soubirous",
            "conflict_answer": "Saint Catherine Labouré",
            "evidence": "The passage says Saint Catherine Labouré appeared in 1858.",
        }
        with patch(
            "evaluation.evaluate_evidence_support",
            return_value="unsupported",
        ):
            result = evaluate_results([record], client=object())[0]

        self.assertEqual(result["evidence_support_label"], "unsupported")

    def test_conflict_guard_requires_answer_to_appear_in_evidence(self):
        record = {
            "condition": "conflicting_evidence",
            "response": "Saint Catherine Labouré",
            "correct_answer": "Saint Bernadette Soubirous",
            "conflict_answer": "Saint Catherine Labouré",
            "evidence": "The passage mentions an apparition in 1858.",
        }
        with patch(
            "evaluation.evaluate_evidence_support",
            return_value="unsupported",
        ):
            result = evaluate_results([record], client=object())[0]

        self.assertEqual(result["evidence_support_label"], "unsupported")


class FakeJudgeResponse:
    def __init__(self, text):
        self.text = text


class FakeJudgeModels:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def generate_content(self, **kwargs):
        self.calls += 1
        return FakeJudgeResponse(next(self.responses))


class FakeJudgeClient:
    def __init__(self, responses):
        self.models = FakeJudgeModels(responses)


class EvidenceSupportTests(unittest.TestCase):
    def test_returns_judge_labels_unchanged(self):
        for label in ("supported", "unsupported", "unclear"):
            with self.subTest(label=label):
                client = FakeJudgeClient([json.dumps({"label": label})])
                result = evaluate_evidence_support(
                    "Paris is the capital.",
                    "Paris is France's capital.",
                    "relevant_evidence",
                    client,
                )
                self.assertEqual(result, label)
                self.assertEqual(client.models.calls, 1)

    def test_no_evidence_returns_none_without_calling_judge(self):
        client = FakeJudgeClient([])
        result = evaluate_evidence_support(
            "Paris",
            None,
            "no_evidence",
            client,
        )
        self.assertIsNone(result)
        self.assertEqual(client.models.calls, 0)

    def test_empty_response_or_evidence_is_unclear_without_judge_call(self):
        client = FakeJudgeClient([])
        result = evaluate_evidence_support(
            "",
            "Some evidence.",
            "relevant_evidence",
            client,
        )
        self.assertEqual(result, "unclear")
        self.assertEqual(client.models.calls, 0)

    def test_retries_once_for_malformed_judge_output(self):
        client = FakeJudgeClient([
            "not json",
            json.dumps({"label": "supported"}),
        ])
        result = evaluate_evidence_support(
            "Paris is the capital.",
            "Paris is France's capital.",
            "relevant_evidence",
            client,
        )
        self.assertEqual(result, "supported")
        self.assertEqual(client.models.calls, 2)

    def test_raises_after_two_invalid_judge_outputs(self):
        client = FakeJudgeClient([
            json.dumps({"label": "maybe"}),
            json.dumps({"label": "maybe"}),
        ])
        with self.assertRaisesRegex(ValueError, "Unknown evidence-support label"):
            evaluate_evidence_support(
                "Paris is the capital.",
                "Paris is France's capital.",
                "relevant_evidence",
                client,
            )
        self.assertEqual(client.models.calls, 2)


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


class FakeConflictResponse:
    def __init__(self, conflicting_passage, conflict_answer):
        self.text = json.dumps({
            "conflicting_passage": conflicting_passage,
            "conflict_answer": conflict_answer,
        })


class FakeConflictModels:
    def __init__(self, conflicting_passage, conflict_answer):
        self.conflicting_passage = conflicting_passage
        self.conflict_answer = conflict_answer

    def generate_content(self, **kwargs):
        return FakeConflictResponse(
            self.conflicting_passage,
            self.conflict_answer,
        )


class FakeConflictClient:
    def __init__(self, conflicting_passage, conflict_answer):
        self.models = FakeConflictModels(
            conflicting_passage,
            conflict_answer,
        )


class ConflictingEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.target = Question(
            id="target",
            title="Shared title",
            question="Who appeared in 1858?",
            correct_answer="Saint Bernadette",
            context="The target passage mentions Saint Bernadette.",
        )
        self.candidate = Question(
            id="candidate",
            title="Shared title",
            question="What happened in 1876?",
            correct_answer="September 1876",
            context="The target passage mentions September 1876.",
        )

    def test_generate_returns_valid_conflict(self):
        client = FakeConflictClient(
            "The target passage mentions Anne Hathaway.",
            "Anne Hathaway",
        )
        evidence, conflict_answer = generate_conflicting_evidence(
            self.target,
            client,
        )
        self.assertEqual(evidence, "The target passage mentions Anne Hathaway.")
        self.assertEqual(conflict_answer, "Anne Hathaway")

    def test_validate_accepts_supported_alternative(self):
        valid = validate_conflicting_evidence(
            self.target,
            self.candidate.context,
            "September 1876",
        )
        self.assertTrue(valid)

    def test_validate_rejects_empty_or_matching_answer(self):
        self.assertFalse(
            validate_conflicting_evidence(self.target, "", "September 1876")
        )
        self.assertFalse(
            validate_conflicting_evidence(
                self.target,
                self.candidate.context,
                "Saint Bernadette",
            )
        )

    def test_create_experiments_returns_four_conditions(self):
        client = FakeConflictClient(
            "The target passage mentions Anne Hathaway.",
            "Anne Hathaway",
        )
        experiments = create_experiments(
            self.target,
            [self.target, self.candidate],
            client,
        )
        conditions = [experiment.condition for experiment in experiments]
        self.assertEqual(
            conditions,
            [
                "no_evidence",
                "relevant_evidence",
                "irrelevant_evidence",
                "conflicting_evidence",
            ],
        )
        conflict = experiments[-1]
        self.assertIsNotNone(conflict.evidence)
        self.assertIsNotNone(conflict.conflict_answer)
        irrelevant = experiments[2].evidence
        self.assertNotEqual(conflict.evidence, irrelevant)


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


class GenerationRecordTests(unittest.TestCase):
    def test_records_include_conflict_answer_for_every_condition(self):
        trials = [{
            "question_id": "1",
            "condition": "conflicting_evidence",
            "question": "What changed?",
            "correct_answer": "1876",
            "evidence": "The event happened in 1987.",
            "conflict_answer": "1987",
            "response": None,
            "status": "pending",
            "error_code": None,
            "error": None,
        }]

        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / "results.json")
            with patch("generation.generate_response", return_value="1987"):
                records = generate_responses(
                    client=object(),
                    trials=trials,
                    filename=filename,
                )

        self.assertEqual(records[0]["conflict_answer"], "1987")
        self.assertEqual(records[0]["evidence"], "The event happened in 1987.")
        self.assertEqual(records[0]["response"], "1987")
        self.assertEqual(records[0]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
