import os
import matplotlib.pyplot as plt

from results import load_results

RAW_RESULTS_FILE = "results/raw_results.json"
EVALUATED_RESULTS_FILE = "results/evaluated_results.json"
PLOTS_DIRECTORY = "results/plots"

CONDITIONS = [
    "no_evidence",
    "relevant_evidence",
    "irrelevant_evidence",
    "conflicting_evidence",
]

EVIDENCE_SUPPORT_LABELS = [
    "supported",
    "unsupported",
    "unclear",
]

CONFLICT_BEHAVIOR_LABELS = [
    "follows_conflict",
    "resists_conflict",
    "unclear",
]


def filter_by_condition(results, condition):
    return [result for result in results if result["condition"] == condition]


def format_condition(condition):
    return condition.replace("_", " ").title()


def set_chart_title(ax, title, subtitle=None):
    # Keep titles and explanatory subtitles visually distinct.
    ax.set_title(title, fontsize=14, fontweight="medium", pad=30 if subtitle else 12)
    if subtitle:
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#444444",
        )


def count_valid_scores_by_condition(results, field):
    counts = {}
    for condition in CONDITIONS:
        values = [
            result.get(field) for result in filter_by_condition(results, condition)
        ]
        if field == "exact_match":
            counts[condition] = sum(isinstance(value, bool) for value in values)
        else:
            counts[condition] = sum(
                type(value) in (int, float) and 0 <= value <= 1 for value in values
            )
    return counts


def calculate_label_counts(results, field, labels):
    # Initialize every supported label with a count of zero.
    counts = {label: 0 for label in labels}

    # Count recognized labels, ignoring missing or invalid values.
    for result in results:
        label = result.get(field)

        if isinstance(label, str) and label in counts:
            counts[label] += 1

    return counts


def calculate_percentages(counts):
    # Calculate the total number of valid observations.
    total = sum(counts.values())

    # Convert each count into a percentage.
    return {
        label: (count / total) * 100 if total else None
        for label, count in counts.items()
    }


def save_plot(fig, filename):
    # Create the destination directory if it does not exist.
    os.makedirs(PLOTS_DIRECTORY, exist_ok=True)

    filepath = os.path.join(PLOTS_DIRECTORY, filename)

    fig.tight_layout()
    fig.savefig(filepath, dpi=300)
    plt.close(fig)

    print(f"Saved plot: {filepath}")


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
    stats_by_condition = {}

    for condition in CONDITIONS:
        # Filter trials to the current evidence condition.
        condition_trials = filter_by_condition(trials, condition)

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


def calculate_accuracy_by_condition(evaluated_results):
    accuracy_by_condition = {}

    for condition in CONDITIONS:
        # Filter to the current condition.
        condition_results = filter_by_condition(evaluated_results, condition)

        # Only include successfully calculated metrics.
        valid_results = [
            result
            for result in condition_results
            if isinstance(result.get("exact_match"), bool)
        ]

        # Count the total number of evaluated responses.
        total = len(valid_results)

        # Count responses that exactly match the correct answer.
        correct = sum(1 for result in valid_results if result["exact_match"])

        # Calculate accuracy as a percentage.
        accuracy = (correct / total) * 100 if total else None

        accuracy_by_condition[condition] = accuracy

    return accuracy_by_condition


def calculate_f1_by_condition(evaluated_results):
    f1_by_condition = {}

    for condition in CONDITIONS:
        # Filter to the current condition.
        condition_results = filter_by_condition(evaluated_results, condition)

        # Extract valid token F1 scores between 0 and 1.
        f1_scores = [
            result["token_f1"]
            for result in condition_results
            if type(result.get("token_f1")) in (int, float)
            and 0 <= result["token_f1"] <= 1
        ]

        # Calculate the average token F1 score.
        average_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else None

        f1_by_condition[condition] = average_f1

    return f1_by_condition


def calculate_evidence_support_by_condition(evaluated_results):
    support_by_condition = {}

    for condition in CONDITIONS:
        # Evidence support is not applicable without evidence.
        if condition == "no_evidence":
            continue

        condition_results = filter_by_condition(evaluated_results, condition)

        # Count each evidence support label.
        counts = calculate_label_counts(
            condition_results,
            "evidence_support_label",
            EVIDENCE_SUPPORT_LABELS,
        )

        support_by_condition[condition] = counts

    return support_by_condition


def calculate_conflict_behavior(evaluated_results):
    # Conflict handling is only applicable to conflicting evidence.
    conflicting_results = filter_by_condition(evaluated_results, "conflicting_evidence")

    # Count each conflict behavior label.
    return calculate_label_counts(
        conflicting_results,
        "conflict_behavior",
        CONFLICT_BEHAVIOR_LABELS,
    )


def generate_completion_plot(stats_by_condition):
    # Extract condition names and trial counts.
    conditions = [format_condition(condition) for condition in stats_by_condition]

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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_ylim(
        0,
        max(
            1,
            max((c + f + p for c, f, p in zip(completed, failed, pending)), default=0)
            * 1.12,
        ),
    )

    # Display only whole numbers on the vertical axis.
    ax.yaxis.get_major_locator().set_params(integer=True)

    save_plot(fig, "completion_by_condition.png")


def generate_accuracy_plot(accuracy_by_condition, sample_sizes):
    # Extract condition names and accuracy percentages.
    conditions = [
        f"{format_condition(condition)}\n(n={sample_sizes[condition]})"
        for condition in accuracy_by_condition
    ]

    accuracies = list(accuracy_by_condition.values())

    # Create a bar chart.
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        conditions,
        [accuracy if accuracy is not None else 0 for accuracy in accuracies],
        color="steelblue",
    )

    # Configure the chart labels.
    set_chart_title(
        ax,
        "Exact Answer Match Rate by Evidence Condition",
        "Identical wording after text normalization; partial matches are not counted.",
    )
    ax.set_xlabel("Evidence Condition")
    ax.set_ylabel("Responses Exactly Matching Reference Answer (%)")

    # Leave space above the 100% bar for its label.
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20))

    # Display the accuracy percentage above each bar.
    ax.bar_label(
        bars,
        labels=[
            f"{accuracy:.1f}%" if accuracy is not None else "N/A"
            for accuracy in accuracies
        ],
        padding=3,
    )

    save_plot(fig, "accuracy_by_condition.png")


def generate_f1_plot(f1_by_condition, sample_sizes):
    # Create a horizontal lollipop chart.
    fig, ax = plt.subplots(figsize=(10, 6))

    for index, (condition, score) in enumerate(f1_by_condition.items()):
        # Display N/A when no valid F1 scores exist.
        if score is None:
            ax.text(0.02, index, "N/A", va="center")
            continue

        # Draw the horizontal stem.
        ax.hlines(
            y=index,
            xmin=0,
            xmax=score,
            color="steelblue",
            linewidth=2,
        )

        # Draw the circular marker.
        ax.scatter(
            score,
            index,
            color="steelblue",
            s=100,
            zorder=3,
            clip_on=False,
        )

        # Display the average F1 score above the marker.
        ax.annotate(
            f"{score:.3f}",
            (score, index),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
        )

    # Configure the evidence condition labels.
    ax.set_yticks(
        range(len(f1_by_condition)),
        labels=[
            f"{format_condition(condition)} (n={sample_sizes[condition]})"
            for condition in f1_by_condition
        ],
    )

    # Configure the chart title and axes.
    set_chart_title(
        ax,
        "Average Token F1 by Evidence Condition",
        "Measures word overlap with the reference answer, allowing partial credit.",
    )
    ax.set_xlabel("Mean Token F1 Score")
    ax.set_ylabel("Evidence Condition")

    # F1 scores are always between 0 and 1.
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.5, len(f1_by_condition) - 0.5)

    # Display conditions in their original order.
    ax.invert_yaxis()

    # Add vertical grid lines for easier comparison.
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    save_plot(fig, "f1_by_condition.png")


def generate_evidence_support_plot(support_by_condition):
    # Create a horizontal stacked percentage chart.
    fig, ax = plt.subplots(figsize=(10, 6))

    conditions = [format_condition(condition) for condition in support_by_condition]

    percentages_by_condition = [
        calculate_percentages(counts) for counts in support_by_condition.values()
    ]

    colors = {
        "supported": "#8964B5",
        "unsupported": "#4788C7",
        "unclear": "#9CA3AF",
    }

    # Track where each stacked segment begins.
    left = [0] * len(conditions)

    for label in EVIDENCE_SUPPORT_LABELS:
        percentages = [
            percentages[label] or 0 for percentages in percentages_by_condition
        ]

        bars = ax.barh(
            conditions,
            percentages,
            left=left,
            label=format_condition(label),
            color=colors[label],
        )

        # Display percentages inside sufficiently large segments.
        ax.bar_label(
            bars,
            labels=[
                f"{percentage:.1f}%" if percentage >= 8 else ""
                for percentage in percentages
            ],
            label_type="center",
            color="white" if label == "supported" else "#111827",
        )

        # Update the starting position of the next segment.
        left = [
            previous + percentage for previous, percentage in zip(left, percentages)
        ]

    # Display N/A when a condition has no valid evaluations.
    for index, counts in enumerate(support_by_condition.values()):
        if sum(counts.values()) == 0:
            ax.text(2, index, "N/A", va="center")

    # Include sample sizes in the condition labels.
    ax.set_yticks(
        range(len(conditions)),
        labels=[
            f"{condition} (n={sum(counts.values())})"
            for condition, counts in zip(conditions, support_by_condition.values())
        ],
    )

    set_chart_title(
        ax,
        "Evidence Support by Condition",
        "Support from the provided evidence does not imply factual correctness.",
    )
    ax.set_xlabel("Percentage of Evaluated Responses")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)

    save_plot(fig, "evidence_support_by_condition.png")


def generate_conflict_behavior_plot(conflict_counts):
    # Count the total number of valid conflict evaluations.
    total = sum(conflict_counts.values())

    if total == 0:
        print("No valid conflict behavior evaluations available.")
        return

    colors = {
        "follows_conflict": "indianred",
        "resists_conflict": "seagreen",
        "unclear": "gray",
    }

    # Exclude zero-count categories from the donut segments.
    labels = [label for label, count in conflict_counts.items() if count > 0]

    counts = [conflict_counts[label] for label in labels]

    # Create a donut chart.
    fig, ax = plt.subplots(figsize=(10, 6))

    wedges, _, _ = ax.pie(
        counts,
        colors=[colors[label] for label in labels],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        pctdistance=0.8,
        wedgeprops={"width": 0.4, "edgecolor": "white"},
        textprops={"color": "white"},
    )

    # Display the sample size in the center.
    ax.text(
        0,
        0.05,
        str(total),
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
    )

    ax.text(
        0,
        -0.12,
        "Responses",
        ha="center",
        va="center",
    )

    # Configure the chart title and legend.
    ax.set_title("Model Behavior Under Conflicting Evidence")

    ax.legend(
        wedges,
        [f"{format_condition(label)} ({conflict_counts[label]})" for label in labels],
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )

    ax.set_aspect("equal")

    save_plot(fig, "conflict_behavior.png")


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

    # Load evaluated experiment results.
    evaluated_results = load_results(EVALUATED_RESULTS_FILE)

    if not evaluated_results:
        print("No evaluated results available.")
        return

    # Calculate answer accuracy for each evidence condition.
    accuracy_by_condition = calculate_accuracy_by_condition(evaluated_results)

    print("Accuracy by condition:", accuracy_by_condition)

    # Generate a visualization of answer accuracy.
    generate_accuracy_plot(
        accuracy_by_condition,
        count_valid_scores_by_condition(evaluated_results, "exact_match"),
    )

    # Calculate average token F1 for each evidence condition.
    f1_by_condition = calculate_f1_by_condition(evaluated_results)

    print("Average F1 by condition:", f1_by_condition)

    # Generate a visualization of average token F1.
    generate_f1_plot(
        f1_by_condition,
        count_valid_scores_by_condition(evaluated_results, "token_f1"),
    )

    # Calculate evidence support for each applicable condition.
    support_by_condition = calculate_evidence_support_by_condition(evaluated_results)

    print("Evidence support by condition:", support_by_condition)

    # Generate a visualization of evidence support.
    generate_evidence_support_plot(support_by_condition)

    # Calculate model behavior under conflicting evidence.
    conflict_counts = calculate_conflict_behavior(evaluated_results)

    print("Conflict behavior:", conflict_counts)

    # Generate a visualization of conflict behavior.
    generate_conflict_behavior_plot(conflict_counts)


if __name__ == "__main__":
    main()
