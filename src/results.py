import json
import os


def save_results(results, filename):
    # Create the destination directory if it does not exist.
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

    # Write to a temporary file to avoid corrupting existing results.
    temp_filename = f"{filename}.tmp"

    with open(temp_filename, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    # Replace the existing file after the new file is successfully written.
    os.replace(temp_filename, filename)


def load_results(filename):
    # Return an empty array if no results have been saved yet.
    if not os.path.exists(filename):
        return []

    # Load previously saved results.
    with open(filename, "r", encoding="utf-8") as file:
        return json.load(file)
