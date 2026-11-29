import os
from dotenv import load_dotenv
from google import genai

from data import prepare_questions
from experiment import create_all_experiments
from generation import generate_responses
from results import save_results
from evaluation import evaluate_results


def main():
    load_dotenv()  # Load environment variables from .env file
    
    # Read either supported environment variable name for the Gemini API key.
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    # Stop before experiment setup if credentials are missing.
    if not google_api_key:
        raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY")
    
    # Create the shared Gemini client once for the whole small run.
    client = genai.Client(api_key=google_api_key)

    # Load a small pool, then choose questions with different contexts so that
    # each question has a usable irrelevant-evidence candidate.
    question_pool = prepare_questions(0, 10)
    # Keep only the first representative question for each distinct context.
    questions_by_context = {}
    for question in question_pool:
        questions_by_context.setdefault(question.context, question)

    # Select the first two representative questions for this pilot run.
    questions = list(questions_by_context.values())[:2]
    if len(questions) < 2:
        raise ValueError("The sample needs at least two distinct contexts.")

    # Expand two questions into the conditions supported by the current pipeline.
    experiments = create_all_experiments(questions, client)
    
    # Generate model responses for every experiment record.
    responses = generate_responses(client, experiments)

    # Preserve the raw response records before adding local evaluation fields.
    save_results(responses, "results/results.json")

    # Keep raw output even when evidence judging is not yet implemented.
    try:
        evaluated_results = evaluate_results(responses, client)
    except NotImplementedError:
        print("Evidence-support judging is not implemented; raw results were saved.")
    else:
        save_results(evaluated_results, "results/evaluated_results.json")

    print(f"Generated {len(responses)} responses for {len(questions)} questions.")
    for result in responses:
        print(
            f"[{result['condition']}] {result['question']} -> "
            f"{result['response']}"
        )

    # evaluated_results = evaluate_results(responses)

    # save_results(evaluated_results, "results/results.json")

    # for result in evaluated_results:
    #     print(f"Condition: {result['condition']}")
    #     print(f"Question: {result['question']}")
    #     print(f"Correct answer: {result['correct_answer']}")
    #     print(f"Model response: {result['response']}")
    #     print(f"Correct: {result['correct']}")
    #     print()


if __name__ == "__main__":
    main()