from typing import TYPE_CHECKING

# Import Experiment for type checking only to avoid circular imports.
if TYPE_CHECKING:
    from experiment import Experiment

# TODO: Figure out prompt wording, llm should answer in few words to match SQuAD answer format
"""construct the prompt for a question/condition
Keep the four conditions as consistent as possible while varying the evidence"""


# Use a string type hint because Experiment is not imported at runtime.
def build_prompt(experiment: "Experiment") -> str:
    # Reject conditions outside the four-condition experiment contract.
    known_conditions = {
        "no_evidence",
        "relevant_evidence",
        "irrelevant_evidence",
        "conflicting_evidence",
    }

    # Raise before prompt construction if an unknown condition was supplied.
    if experiment.condition not in known_conditions:
        raise ValueError(f"Unknown condition: {experiment.condition}")

    # Keep the answer-format instructions and question text consistent.
    prompt = (
        "Answer the following question using the shortest complete answer possible.\n"
        "Return only the answer.\n"
        "Do not respond in a complete sentence.\n"
        "Do not restate the question or explain your answer.\n"
        "Do not include unnecessary descriptive words, titles, or qualifiers.\n"
        "Express numerical answers using digits rather than spelled-out numbers.\n"
        "Include units only when necessary to convey the meaning of the answer.\n"
        "Preserve any details necessary for the answer to remain accurate.\n"
        'If you cannot determine the answer, respond with "UNKNOWN".\n\n'
        f"Question: {experiment.question.question}"
    )

    # Add evidence only for conditions that require a supplied passage.
    if experiment.condition != "no_evidence":
        # Evidence-bearing conditions must contain a nonempty passage.
        if not experiment.evidence or not experiment.evidence.strip():
            raise ValueError(
                f"Evidence is required for condition {experiment.condition}."
            )
        # Insert the trimmed evidence without changing the shared base prompt.
        prompt += f"\n\nEvidence: {experiment.evidence.strip()}"

    # Add the answer cue consistently to every condition.
    prompt += "\n\nAnswer:"
    return prompt
