import os
import matplotlib.pyplot as plt

from results import load_results

RAW_RESULTS_FILE = "results/raw_results.json"
PLOTS_DIRECTORY = "results/plots"


def calculate_completion_stats(trials):
    # Count the total number of prepared trials.
    total = len(trials)

    # Count trials by their current status.
    completed = sum(1 for trial in trials if trial["status"] == "completed")
    failed = sum(1 for trial in trials if trial["status"] == "failed")
    pending = sum(1 for trial in trials if trial["status"] == "pending")

    # Calculate the completion percentage, avoiding division by zero.
    completion_rate = (completed / total) * 100 if total else 0.0

    return {
        "total": total,
        "completed": completed,
        "failed": failed,
        "pending": pending,
        "completion_rate": completion_rate,
    }


def calculate_completion_stats_by_condition(trials):
    conditions = [
        "no_evidence",
        "relevant_evidence",
        "irrelevant_evidence",
        "conflicting_evidence",
    ]

    stats_by_condition = {}

    for condition in conditions:
        # Filter trials to the current evidence condition.
        condition_trials = [
            trial for trial in trials if trial["condition"] == condition
        ]

        # Reuse the existing completion statistics function.
        stats_by_condition[condition] = calculate_completion_stats(condition_trials)

    return stats_by_condition


def calculate_failure_stats(trials):
    failure_stats = {}

    for trial in trials:
        # Only include failed trials.
        if trial["status"] != "failed":
            continue

        # Group failures by error code.
        error_code = trial["error_code"]

        # Some failures do not have an HTTP error code.
        if error_code is None:
            error_code = "unknown"

        error_code = str(error_code)

        # Increment the number of failures for this error code.
        failure_stats[error_code] = failure_stats.get(error_code, 0) + 1

    return failure_stats


def generate_completion_plot(stats_by_condition):
    # Create the destination directory if it does not exist.
    os.makedirs(PLOTS_DIRECTORY, exist_ok=True)

    # Extract condition names and trial counts.
    conditions = [
        condition.replace("_", " ").title() for condition in stats_by_condition
    ]

    completed = [stats["completed"] for stats in stats_by_condition.values()]

    failed = [stats["failed"] for stats in stats_by_condition.values()]

    pending = [stats["pending"] for stats in stats_by_condition.values()]

    # Calculate where the pending portion of each bar begins.
    pending_bottom = [c + f for c, f in zip(completed, failed)]

    # Create a stacked bar chart.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        conditions,
        completed,
        label="Completed",
        color="seagreen",
    )

    ax.bar(
        conditions,
        failed,
        bottom=completed,
        label="Failed",
        color="indianred",
    )

    ax.bar(
        conditions,
        pending,
        bottom=pending_bottom,
        label="Pending",
        color="lightgray",
    )

    # Configure the chart labels and legend.
    ax.set_title("Trial Completion by Evidence Condition")
    ax.set_xlabel("Evidence Condition")
    ax.set_ylabel("Number of Trials")
    ax.legend()

    # Display only whole numbers on the vertical axis.
    ax.yaxis.get_major_locator().set_params(integer=True)

    # Save the chart as a PNG image.
    filename = os.path.join(
        PLOTS_DIRECTORY,
        "completion_by_condition.png",
    )

    fig.tight_layout()
    fig.savefig(filename, dpi=300)
    plt.close(fig)

    print(f"Saved plot: {filename}")


def main():
    # Load previously saved raw experiment results.
    trials = load_results(RAW_RESULTS_FILE)

    # Calculate overall experiment completion statistics.
    stats = calculate_completion_stats(trials)

    print(stats)

    # Calculate completion statistics for each evidence condition.
    stats_by_condition = calculate_completion_stats_by_condition(trials)

    for condition, condition_stats in stats_by_condition.items():
        print(condition, condition_stats)

    # Calculate failure statistics by error code.
    failure_stats = calculate_failure_stats(trials)

    print("Failure statistics:", failure_stats)

    # Generate a visualization of trial completion.
    generate_completion_plot(stats_by_condition)


if __name__ == "__main__":
    main()
