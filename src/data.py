import os
import json
import random
from dataclasses import asdict, dataclass

from datasets import load_dataset

SAMPLE_SIZE = 100
RANDOM_SEED = 314
MAX_CONTEXT_LENGTH = 1000

# Screening configuration.
CANDIDATE_SAMPLE_SIZE = 200
SCREENING_BATCH_SIZE = 50


@dataclass
class Question:
    id: str
    title: str
    question: str
    correct_answer: str
    context: str


def load_squad():
    hf_token = os.getenv("HF_TOKEN")

    if hf_token:
        return load_dataset("rajpurkar/squad", split="train", token=hf_token)

    return load_dataset("rajpurkar/squad", split="train")


def select_questions(dataset, start, end):
    return dataset.select(range(start, end))


def format_question(item):
    return Question(
        id=item["id"],
        title=item["title"],
        question=item["question"],
        correct_answer=item["answers"]["text"][0],
        context=item["context"],
    )


def prepare_questions(start, end):
    dataset = load_squad()
    selected = select_questions(dataset, start, end)

    return [format_question(item) for item in selected]


def prepare_question_pool():
    # Load the entire SQuAD training dataset.
    dataset = load_squad()

    # Exclude questions whose contexts exceed the maximum length.
    questions = [
        format_question(item)
        for item in dataset
        if len(item["context"]) <= MAX_CONTEXT_LENGTH
    ]

    return questions


def sample_questions(question_pool, sample_size=SAMPLE_SIZE, seed=RANDOM_SEED):
    # Create a seeded random generator for reproducible sampling.
    rng = random.Random(seed)

    # Shuffle a copy without modifying the original question pool.
    shuffled_questions = question_pool.copy()
    rng.shuffle(shuffled_questions)

    # Keep one randomly selected question per distinct context.
    questions_by_context = {}

    for question in shuffled_questions:
        questions_by_context.setdefault(question.context, question)

    unique_questions = list(questions_by_context.values())

    # Ensure enough distinct contexts are available.
    if len(unique_questions) < sample_size:
        raise ValueError(
            f"Requested {sample_size} questions, but only "
            f"{len(unique_questions)} distinct contexts are available."
        )

    # Randomly select the requested number of questions.
    return rng.sample(unique_questions, sample_size)


def save_questions(questions, filename):
    with open(filename, "w") as file:
        json.dump([asdict(question) for question in questions], file, indent=2)
