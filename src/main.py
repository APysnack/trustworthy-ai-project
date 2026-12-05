import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors

from data import prepare_question_pool
from screening import select_screened_questions
from experiment import create_experiments
from generation import generate_responses, handle_api_error, NETWORK_ERRORS
from results import save_results, load_results
from evaluation import evaluate_results

RAW_RESULTS_FILE = "results/raw_results.json"
EVALUATED_RESULTS_FILE = "results/evaluated_results.json"

EXPECTED_CONDITIONS = {
    "no_evidence",
    "relevant_evidence",
    "irrelevant_evidence",
    "conflicting_evidence",
}


def evaluate_with_checkpoints(responses, client):
    # Load previously saved evaluations.
    saved_evaluations = load_results(EVALUATED_RESULTS_FILE)

    # Index saved evaluations by question ID and condition.
    saved_by_trial = {
        (result["question_id"], result["condition"]): result
        for result in saved_evaluations
    }

    evaluated_results = []

    # Reuse saved evaluations only when the original trial data matches.
    for response in responses:
        key = (response["question_id"], response["condition"])
        saved = saved_by_trial.get(key)

        if saved is not None and all(
            saved.get(field) == value for field, value in response.items()
        ):
            evaluated_results.append(saved)

    # Identify trials that have already been evaluated.
    evaluated_keys = {
        (result["question_id"], result["condition"]) for result in evaluated_results
    }

    print(
        f"[EVALUATION] Resuming with "
        f"{len(evaluated_results)}/{len(responses)} completed evaluations."
    )

    # Save only evaluations belonging to the current responses.
    save_results(evaluated_results, EVALUATED_RESULTS_FILE)

    for response in responses:
        key = (response["question_id"], response["condition"])

        # Skip previously evaluated responses.
        if key in evaluated_keys:
            continue

        # Evaluate a single response using the existing evaluation function.
        result = evaluate_results([response], client)[0]

        # Add the completed evaluation to the results.
        evaluated_results.append(result)
        evaluated_keys.add(key)

        # Save immediately after each successful evaluation.
        save_results(evaluated_results, EVALUATED_RESULTS_FILE)

        print(
            f"[EVALUATION] "
            f"{len(evaluated_results)}/{len(responses)} responses evaluated."
        )

    return evaluated_results


def main():
    load_dotenv()  # Load environment variables from .env file

    # Read either supported environment variable name for the Gemini API key.
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    # Stop before experiment setup if credentials are missing.
    if not google_api_key:
        raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY")

    # Create the shared Gemini client once for the whole run.
    client = genai.Client(api_key=google_api_key)

    # Load all questions that satisfy the context length restriction.
    question_pool = prepare_question_pool()

    print(f"[DATA] Loaded {len(question_pool)} eligible questions.")

    # Randomly sample and screen questions for standalone eligibility.
    questions = select_screened_questions(question_pool, client)

    print(f"[DATA] Selected {len(questions)} questions for the experiment.")

    if len(questions) < 2:
        raise ValueError("The sample needs at least two distinct contexts.")

    # Load previously saved trials.
    trials = load_results(RAW_RESULTS_FILE)

    # Ensure saved trials belong to the current question selection.
    selected_question_ids = {question.id for question in questions}

    if any(trial["question_id"] not in selected_question_ids for trial in trials):
        raise ValueError(
            "Saved trials belong to a different question selection. "
            "Archive raw_results.json before starting a new experiment."
        )

    # Ensure each previously prepared question has all four conditions.
    trials_by_question = {}

    for trial in trials:
        trials_by_question.setdefault(
            trial["question_id"],
            [],
        ).append(trial["condition"])

    for question_id, conditions in trials_by_question.items():
        if (
            len(conditions) != len(EXPECTED_CONDITIONS)
            or set(conditions) != EXPECTED_CONDITIONS
        ):
            raise ValueError(
                f"Question {question_id} has incomplete or duplicate "
                "saved experimental conditions."
            )

    # Identify questions whose experiments have already been prepared.
    prepared_question_ids = set(trials_by_question)

    # Prepare experiments only for questions that have not been processed.
    for question in questions:
        if question.id in prepared_question_ids:
            print(f"[CHECKPOINT] Skipping prepared question {question.id}")
            continue

        # Expand the question into its four experimental conditions.
        # Use the entire filtered question pool to source irrelevant evidence.
        try:
            experiments = create_experiments(question, question_pool, client)

        except (errors.APIError, *NETWORK_ERRORS) as error:
            # Stop execution for non-retryable API errors.
            if not handle_api_error(error):
                raise

            # Skip questions that failed preparation after exhausting retries.
            print(
                f"[ERROR] Failed to prepare question {question.id}: "
                f"{error}. Skipping..."
            )

            continue

        except ValueError as error:
            # Only skip known evidence preparation failures.
            if not str(error).startswith(
                (
                    "No eligible irrelevant evidence found",
                    "No valid conflicting evidence found",
                )
            ):
                raise

            print(
                f"[ERROR] Failed to prepare question {question.id}: "
                f"{error}. Skipping..."
            )

            continue

        # Verify that experiment creation produced all four conditions.
        conditions = [experiment.condition for experiment in experiments]

        if (
            len(conditions) != len(EXPECTED_CONDITIONS)
            or set(conditions) != EXPECTED_CONDITIONS
        ):
            raise ValueError(
                f"Question {question.id} did not produce "
                "all four experimental conditions."
            )

        # Convert each Experiment into a trial dictionary.
        for experiment in experiments:
            trials.append(
                {
                    "question_id": experiment.question.id,
                    "condition": experiment.condition,
                    "question": experiment.question.question,
                    "correct_answer": experiment.question.correct_answer,
                    "evidence": experiment.evidence,
                    "conflict_answer": experiment.conflict_answer,
                    "response": None,
                    "status": "pending",
                    "error_code": None,
                    "error": None,
                }
            )

        prepared_question_ids.add(question.id)

        # Save prepared trials after each question.
        save_results(trials, RAW_RESULTS_FILE)

        print(f"[CHECKPOINT] Saved trials for question {question.id}")

    # Continue with successfully prepared questions.
    missing_question_ids = selected_question_ids - prepared_question_ids

    if missing_question_ids:
        print(
            f"[WARNING] Only {len(prepared_question_ids)}/{len(questions)} "
            "questions were successfully prepared. "
            "Continuing with the successfully prepared questions."
        )

        print(f"[WARNING] Excluded question IDs: " f"{sorted(missing_question_ids)}")

    if not prepared_question_ids:
        raise RuntimeError("No questions were successfully prepared.")

    # Generate model responses for every unfinished trial.
    responses = generate_responses(client, trials, RAW_RESULTS_FILE)

    print(f"Generated {len(responses)} completed responses.")

    # Evaluate completed raw responses and save the separate evaluated dataset.
    evaluated_results = evaluate_with_checkpoints(responses, client)

    print(f"Evaluated {len(evaluated_results)} completed responses.")

    expected_trial_count = len(prepared_question_ids) * len(EXPECTED_CONDITIONS)

    if len(evaluated_results) < expected_trial_count:
        print(
            f"[WARNING] Only {len(evaluated_results)}/"
            f"{expected_trial_count} trials have been completed. "
            "Run the program again to retry unfinished trials."
        )
    else:
        print(
            f"[COMPLETE] All {expected_trial_count} "
            "experimental trials have been evaluated."
        )

    # for result in evaluated_results:
    #     print(f"Condition: {result['condition']}")
    #     print(f"Question: {result['question']}")
    #     print(f"Correct answer: {result['correct_answer']}")
    #     print(f"Model response: {result['response']}")
    #     print(f"Correct: {result['correct']}")
    #     print()


if __name__ == "__main__":
    main()
