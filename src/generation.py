import time
import httpx

from google.genai import types, errors
from prompts import build_prompt
from results import save_results

MODEL = "gemini-3.1-flash-lite"
MAX_ATTEMPTS = 6
INITIAL_RETRY_DELAY = 5
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
NETWORK_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def generate_response(client, prompt, config=None):
    if config is None:
        config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level="low")
        )

    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=config,
            )

            return response.text

        except (errors.APIError, *NETWORK_ERRORS) as error:
            is_retryable = handle_api_error(error)

            if not is_retryable or attempt == MAX_ATTEMPTS - 1:
                raise

            delay = INITIAL_RETRY_DELAY * (2**attempt)

            print(
                f"[WARNING] {type(error).__name__}: {error}. "
                f"Attempt {attempt + 1}/{MAX_ATTEMPTS} failed. "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)


def generate_responses(client, trials, filename):
    # Import locally to avoid circular dependencies.
    from data import Question
    from experiment import Experiment

    for index, trial in enumerate(trials):
        # Skip trials that already have a completed response.
        if trial["status"] == "completed":
            print(
                f"[CHECKPOINT] Skipping completed trial "
                f"{trial['question_id']} ({trial['condition']})"
            )
            continue

        # Reconstruct the Experiment expected by build_prompt().
        question = Question(
            id=trial["question_id"],
            title="",
            question=trial["question"],
            correct_answer=trial["correct_answer"],
            context="",
        )

        experiment = Experiment(
            question=question,
            condition=trial["condition"],
            evidence=trial["evidence"],
            conflict_answer=trial["conflict_answer"],
        )

        prompt = build_prompt(experiment)

        try:
            response = generate_response(client, prompt)

            # Treat missing or empty responses as failed trials.
            if not response or not response.strip():
                trial["response"] = None
                trial["status"] = "failed"
                trial["error_code"] = None
                trial["error"] = "Gemini returned an empty response."
            else:
                # Update the successful trial.
                trial["response"] = response
                trial["status"] = "completed"
                trial["error_code"] = None
                trial["error"] = None

        except (errors.APIError, *NETWORK_ERRORS) as error:
            # Record the failed trial.
            trial["response"] = None
            trial["status"] = "failed"
            trial["error_code"] = getattr(error, "code", None)
            trial["error"] = str(error)

            # Stop execution for non-retryable API errors.
            if not handle_api_error(error):
                save_results(trials, filename)
                raise

            print(
                f"[ERROR] Trial failed for question "
                f"{trial['question_id']} "
                f"({trial['condition']}). Skipping..."
            )

        # Save the updated trials after each attempt.
        save_results(trials, filename)

        print(
            f"[PROGRESS] {index + 1}/{len(trials)} trials processed. "
            f"Status: {trial['status']}"
        )

    # Return only completed trials for evaluation.
    return [trial for trial in trials if trial["status"] == "completed"]


def handle_api_error(error):
    # Temporary network errors are retryable.
    if isinstance(error, NETWORK_ERRORS):
        return True

    # Only retry API errors with supported status codes.
    if isinstance(error, errors.APIError):
        return error.code in RETRYABLE_STATUS_CODES

    return False
