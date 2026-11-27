from data import Question
import re

def create_relevant_evidence(question: Question):
    # Use the SQuAD context as the relevant evidence passage.
    return question.context

''' find candidate contexts from related questions'''
def find_related_contexts(
    question: Question,
    questions: list[Question]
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
            context_tokens[i:i + answer_length] == answer_tokens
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

'''construct/filter related-but-irrelevant evidence'''
def create_irrelevant_evidence(
    question: Question,
    questions: list[Question]
) -> str:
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


# def generate_conflicting_evidence(question: Question)-> tuple[str, str]:
#     # Generate a passage that contradicts the correct answer.
#     # Generate or extract the alternative answer supported by that passage.
#     # Return both the passage and alternative answer.


# def validate_conflicting_evidence(
#     question: Question,
#     evidence: str,
#     conflict_answer: str
# ) -> bool:
#     # Reject empty evidence or an empty alternative answer.
#     # Reject an alternative answer that matches question.correct_answer
#     # after normalization.
#     # Check that the passage supports conflict_answer.
#     # Check that the passage contradicts question.correct_answer.
#     # Return True only if all checks pass.