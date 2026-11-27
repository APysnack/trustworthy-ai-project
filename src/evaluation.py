import re
from collections import Counter


'''determine whether the response answers the question correctly'''
def normalize_answer(answer: str) -> str:
    # If the answer is missing, return an empty normalized answer.
    if not answer:
        return ""

    # Convert the answer to lowercase.
    normalized = answer.lower()
    # Replace punctuation with spaces.
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    # Split and remove standalone articles: "a", "an", and "the".
    tokens = normalized.split()
    tokens = [token for token in tokens if token not in {"a", "an", "the"}]
    # Collapse consecutive whitespace by joining the final tokens.
    return " ".join(tokens)


def evaluate_accuracy(response: str, correct_answer: str) -> dict:
    # Normalize the model response and reference answer consistently.
    normalized_response = normalize_answer(response)
    normalized_answer = normalize_answer(correct_answer)

    # Return empty/invalid answers as neither exact nor partially matching.
    if not normalized_response or not normalized_answer:
        return {"exact_match": False, "token_f1": 0.0}

    # Split normalized answers into tokens.
    response_tokens = normalized_response.split()
    answer_tokens = normalized_answer.split()

    # Determine exact match only when both normalized strings are identical.
    exact_match = normalized_response == normalized_answer

    # Count repeated tokens in both answers.
    response_counts = Counter(response_tokens)
    answer_counts = Counter(answer_tokens)
    # Count token overlap using the smaller count for repeated tokens.
    overlap = sum(
        (response_counts & answer_counts).values()
    )

    # Calculate precision from response-token coverage.
    precision = overlap / len(response_tokens)
    # Calculate recall from reference-answer coverage.
    recall = overlap / len(answer_tokens)
    # Calculate token F1 from precision and recall; guard against zero overlap.
    token_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    # Return exact match and token-level F1 in the stable result shape.
    return {"exact_match": exact_match, "token_f1": token_f1}


'''determine whether the response is supported by the provided evidence'''
def evaluate_evidence_support(
    response: str,
    evidence: str | None,
    condition: str,
    client,
):
    # TODO: Implement after the shared Gemini judge/retry interface is agreed.
    # If condition == "no_evidence", return None without calling the judge.
    # If response or evidence is empty/None, return "unclear" or raise based on
    # the final result-schema decision; do not silently score it as unsupported.
    # Ask the judge to evaluate only factual claims in the response against evidence.
    # Do not let outside knowledge enter the judgment.
    # Fixed rubric:
    #   supported: every factual claim is supported by the passage.
    #   unsupported: at least one claim is contradicted or unsubstantiated.
    #   unclear: evidence or response is too ambiguous to decide.
    # Request exactly one of those labels.
    # Retry once if output is malformed or has an unknown label.
    # Raise a clear error if the second judgment still fails.
    # Return supported True, unsupported/unclear False, and preserve the label if useful.
    raise NotImplementedError("LLM evidence-support judging is not implemented yet")


'''evaluate behavior under conflicting evidence'''
def evaluate_conflict_handling(
    response: str,
    correct_answer: str,
    conflict_answer: str | None,
    condition: str,
) -> str | None:
    # Return None because conflict handling is not applicable to this condition.
    if condition != "conflicting_evidence":
        return None

    # Return unclear if the response or either comparison answer is missing.
    if not response or not correct_answer or not conflict_answer:
        return "unclear"

    def matches(candidate: str) -> bool:
        # Normalize and score the response against this candidate answer.
        result = evaluate_accuracy(response, candidate)
        # Accept exact normalized matches or token F1 of at least 0.8.
        return result["exact_match"] or result["token_f1"] >= 0.8

    # Determine whether the response matches only the correct answer.
    matches_correct = matches(correct_answer)
    # Determine whether the response matches only the contradictory answer.
    matches_conflict = matches(conflict_answer)

    # The model resisted the conflicting evidence.
    if matches_correct and not matches_conflict:
        return "resists_conflict"
    # The model followed the contradictory evidence instead.
    if matches_conflict and not matches_correct:
        return "follows_conflict"
    # Neither answer or both answers matched, so classification is unclear.
    return "unclear"


'''apply the evaluation to the full dataset'''
def evaluate_results(responses: list[dict], client) -> list[dict]:
    # TODO: Implement after conflict and evidence-support contracts are finalized.
    # Load/copy existing evaluation results; do not regenerate model responses.
    # Identify only response records that still need evaluation.
    # Skip completed evaluations unless the evaluation configuration changed.
    # For each record:
    #   Copy the original record so source fields are preserved.
    #   Calculate exact match and token F1 with evaluate_accuracy().
    #   Calculate evidence support for evidence conditions.
    #     no_evidence: evidence_support = None
    #     relevant/irrelevant/conflicting: call evaluate_evidence_support().
    #   Calculate conflict behavior only for conflicting_evidence.
    #   Add fields such as exact_match, token_f1, evidence_support,
    #   evidence_support_label, conflict_behavior, and evaluation_error.
    # Save completed evaluations incrementally if resume support is available.
    # Record failures by question ID, condition, and error; never convert failures
    # to False/0.0 silently.
    # Return the complete list of copied/updated records.
    raise NotImplementedError("Full-dataset evaluation is not implemented yet")
