from dataclasses import dataclass

from data import Question
from evidence import (
    create_relevant_evidence,
    create_irrelevant_evidence,
    generate_conflicting_evidence,
)


@dataclass
class Experiment:
    question: Question
    condition: str
    evidence: str | None
    conflict_answer: str | None = None # For seeing if LLM follows conflicting evidence or not

'''create the four conditions for each question'''
def create_experiments(
    question: Question,
    questions: list[Question],
    client,
) -> list[Experiment]:
    # Construct the three implemented conditions in a consistent order.
    return [
        # No-evidence baseline has no evidence passage.
        Experiment(
            question=question,
            condition="no_evidence",
            evidence=None,
        ),
        # Relevant evidence is the question's original SQuAD context.
        Experiment(
            question=question,
            condition="relevant_evidence",
            evidence=create_relevant_evidence(question),
        ),
        # Irrelevant evidence comes from a filtered related passage.
        Experiment(
            question=question,
            condition="irrelevant_evidence",
            evidence=create_irrelevant_evidence(question, questions),
        ),
        # Conflicting evidence uses an unrelated passage with a valid alternative answer.
        Experiment(
            question=question,
            condition="conflicting_evidence",
            evidence=(conflict := generate_conflicting_evidence(question, client))[0],
            conflict_answer=conflict[1],
        ),
    ]

def create_all_experiments(questions, client):
    experiments = []

    # Extend the result once for every selected question.
    for question in questions:
        experiments.extend(create_experiments(question, questions, client))

    return experiments