
import argparse
import subprocess
import sys
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation on every JSON experiment in a folder."
    )

    parser.add_argument("folder", help="Folder containing experiment JSON files")
    parser.add_argument("--bleurt", action="store_true", help="Calculate BLEURT")
    parser.add_argument("--bert", action="store_true", help="Calculate BERTScore")

    args = parser.parse_args()

    folder = Path(args.folder)
    script = Path(__file__).parent / "evaluation.py"

    if not folder.is_dir():
        print(f"Error: Folder not found: {folder}")
        sys.exit(1)

    if not script.is_file():
        print(f"Error: evaluate.py not found: {script}")
        sys.exit(1)

    json_files = sorted(folder.glob("*.json"))

    if not json_files:
        print("No JSON files found.")
        return

    extra_args = []

    if args.bleurt:
        extra_args.append("--bleurt")

    if args.bert:
        extra_args.append("--bert")

    print(f"Found {len(json_files)} experiment files.\n")

    total_start = time.perf_counter()
    successful = 0
    failed = []

    for i, json_file in enumerate(json_files, 1):
        print(f"\n{'=' * 60}")
        print(f"[{i}/{len(json_files)}] Evaluating: {json_file.name}")
        print(f"{'=' * 60}")

        start = time.perf_counter()

        result = subprocess.run(
            [sys.executable, str(script), str(json_file), *extra_args]
        )

        elapsed = time.perf_counter() - start

        if result.returncode == 0:
            successful += 1
            print(f"\nCompleted in {elapsed:.2f}s")
        else:
            failed.append(json_file.name)
            print(f"\nFailed (exit code {result.returncode})")

    total_elapsed = time.perf_counter() - total_start

    print(f"\n{'=' * 60}")
    print("FOLDER EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total files: {len(json_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Total time: {total_elapsed:.2f}s")

    if failed:
        print("\nFailed files:")
        for filename in failed:
            print(f"  - {filename}")


if __name__ == "__main__":
    main()
