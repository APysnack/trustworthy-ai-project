from data import Question
import json
import re
from difflib import SequenceMatcher

from google.genai import types


def create_relevant_evidence(question: Question):
    # Use the SQuAD context as the relevant evidence passage.
    return question.context


""" find candidate contexts from related questions"""


def find_related_contexts(
    question: Question, questions: list[Question]
) -> list[Question]:
    # Initialize an empty list of eligible candidate questions.
    candidates = []
    print(
        f"[DEBUG] Finding irrelevant evidence for question {question.id}: "
        f"title={question.title!r}, answer={question.correct_answer!r}, "
        f"context_length={len(question.context)}"
    )

    for candidate in questions:
        # Skip the target question itself (matching ID).
        if candidate.id == question.id:
            print(f"[DEBUG] Candidate {candidate.id}: rejected (same question)")
            continue

        # Skip candidates from a different article (different title).
        if candidate.title != question.title:
            print(
                f"[DEBUG] Candidate {candidate.id}: rejected (different title; "
                f"title={candidate.title!r})"
            )
            continue

        # Skip candidates that share the target's exact context.
        if candidate.context == question.context:
            print(f"[DEBUG] Candidate {candidate.id}: rejected (same context)")
            continue

        # Skip candidates with empty question text or context.
        if not candidate.question.strip() or not candidate.context.strip():
            print(
                f"[DEBUG] Candidate {candidate.id}: rejected (empty question "
                f"or context; question_length={len(candidate.question)}, "
                f"context_length={len(candidate.context)})"
            )
            continue

        # Skip candidates whose context contains the target's correct answer,
        # using normalized, contiguous token matching.
        # Normalize the target answer into contiguous tokens.
        answer_tokens = re.findall(r"\w+", question.correct_answer.lower())
        # Normalize the candidate passage into contiguous tokens.
        context_tokens = re.findall(r"\w+", candidate.context.lower())

        # Search only for the complete answer token sequence in the passage.
        answer_length = len(answer_tokens)
        contains_answer = any(
            context_tokens[i : i + answer_length] == answer_tokens
            for i in range(len(context_tokens) - answer_length + 1)
        )

        # Skip the candidate if its context leaks the target answer.
        if contains_answer:
            print(
                f"[DEBUG] Candidate {candidate.id}: rejected (context contains "
                f"answer tokens {answer_tokens!r})"
            )
            continue

        # Add the remaining candidate Question object to the list.
        candidates.append(candidate)
        print(
            f"[DEBUG] Candidate {candidate.id}: accepted "
            f"(context_length={len(candidate.context)})"
        )

    # Return eligible candidates, or an empty list if none qualify.
    print(f"[DEBUG] Eligible irrelevant evidence candidates: {len(candidates)}")
    return candidates


"""construct/filter related-but-irrelevant evidence"""


def create_irrelevant_evidence(question: Question, questions: list[Question]) -> str:
    # Find passages that are related but do not contain the target answer.
    candidates = find_related_contexts(question, questions)

    # Raise a clear error with the target question ID if none are eligible.
    if not candidates:
        raise ValueError(
            f"No eligible irrelevant evidence found for question {question.id}."
        )

    # Select the first eligible candidate for deterministic ranking.
    candidate = candidates[0]

    # Return the selected candidate's context as the irrelevant evidence.
    return candidate.context


def generate_conflicting_evidence(
    question: Question,
    client,
    max_attempts: int = 3,
) -> tuple[str, str]:
    # Import the shared retry wrapper lazily to avoid an evidence/generation cycle.
    from generation import generate_response

    prompt = f"""Rewrite this passage to replace the original answer with one plausible conflicting answer.

Rules:
- Return JSON only with these exact keys: conflicting_passage, conflict_answer.
- Keep the passage wording and structure almost identical.
- Replace every occurrence of the original answer, if present.
- Do not change unrelated facts or add explanations.
- The conflict answer must be factually plausible in context but different from the original answer.
- Remove every occurrence of the original answer from the conflicting passage.

Original answer: {question.correct_answer}
Original passage: {question.context}
"""

    last_error = None
    for _ in range(max_attempts):
        try:
            # Use the shared API function to handle transient API errors.
            response = generate_response(
                client,
                prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )

            if not response:
                last_error = "Gemini returned an empty conflicting-evidence response"
                continue

            # generate_response already returns the response text.
            payload = json.loads(response)

            evidence = payload.get("conflicting_passage")
            conflict_answer = payload.get("conflict_answer")

            if validate_conflicting_evidence(
                question,
                evidence,
                conflict_answer,
            ):
                return evidence.strip(), conflict_answer.strip()

            last_error = "Generated conflict failed validation"
        except (json.JSONDecodeError, AttributeError, TypeError) as error:
            last_error = str(error)

    raise ValueError(
        f"No valid conflicting evidence found for question {question.id}: {last_error}"
    )


def validate_conflicting_evidence(
    question: Question,
    evidence: str,
    conflict_answer: str,
) -> bool:
    # Reject empty evidence or an empty alternative answer.
    if not evidence or not evidence.strip():
        return False
    if not conflict_answer or not conflict_answer.strip():
        return False

    target_tokens = re.findall(r"\w+", question.correct_answer.lower())
    conflict_tokens = re.findall(r"\w+", conflict_answer.lower())
    evidence_tokens = re.findall(r"\w+", evidence.lower())

    if not target_tokens or not conflict_tokens or not evidence_tokens:
        return False

    # Reject an alternative answer that matches the correct answer after normalization.
    if target_tokens == conflict_tokens:
        return False

    # Check that the passage supports the alternative answer.
    supports_conflict = any(
        evidence_tokens[i : i + len(conflict_tokens)] == conflict_tokens
        for i in range(len(evidence_tokens) - len(conflict_tokens) + 1)
    )
    if not supports_conflict:
        return False

    # Reject a passage that contains the original correct answer.
    contradicts_target = not any(
        evidence_tokens[i : i + len(target_tokens)] == target_tokens
        for i in range(len(evidence_tokens) - len(target_tokens) + 1)
    )

    # Require the passage to remain close to the original context.
    original_context = question.context.lower()
    conflicting_context = evidence.lower()
    similarity = SequenceMatcher(
        None,
        original_context,
        conflicting_context,
    ).ratio()

    length_ratio = (
        min(len(original_context), len(conflicting_context))
        / max(len(original_context), len(conflicting_context))
        if max(len(original_context), len(conflicting_context))
        else 0.0
    )

    # Return True only if the passage supports the alternative and omits the target.
    return contradicts_target and similarity >= 0.75 and length_ratio >= 0.80
