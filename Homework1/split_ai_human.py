"""Split a labelled essays CSV into ai.csv (1) and human.csv (0)."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_CSV = Path(__file__).resolve().parent / "datasets" / "ai_text" / "AI_Human.csv"


def split_dataset(csv_path, output_dir=None):
    """Stream CSV records, keeping essay text and all columns intact."""
    csv_path = Path(csv_path)
    output_dir = Path(output_dir) if output_dir is not None else csv_path.parent
    if csv_path.resolve() in {(output_dir / name).resolve() for name in ("ai.csv", "human.csv")}:
        raise ValueError("The input must not be one of the output files")
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"ai.csv": 0, "human.csv": 0}
    labels = {"1": ("ai.csv", "1"), "1.0": ("ai.csv", "1"),
              "0": ("human.csv", "0"), "0.0": ("human.csv", "0")}
    # Some datasets contain long essays exceeding csv's default field limit.
    csv.field_size_limit(1_000_000_000)

    # Only publish completed files, so an invalid input leaves existing outputs intact.
    with TemporaryDirectory(prefix=".split_ai_human_", dir=output_dir) as temporary:
        temporary = Path(temporary)
        with csv_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader, None)
            if not header or not {"text", "generated"}.issubset(header):
                raise ValueError("CSV must contain 'text' and 'generated' columns")
            label_index = header.index("generated")
            with (temporary / "ai.csv").open("w", encoding="utf-8", newline="") as ai_file, \
                 (temporary / "human.csv").open("w", encoding="utf-8", newline="") as human_file:
                writers = {"ai.csv": csv.writer(ai_file), "human.csv": csv.writer(human_file)}
                for writer in writers.values():
                    writer.writerow(header)
                for record_number, row in enumerate(reader, start=2):
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(f"CSV record {record_number}: incorrect number of columns")
                    label = row[label_index].strip()
                    if label not in labels:
                        raise ValueError(f"CSV record {record_number}: expected label 0 or 1, got {label!r}")
                    filename, normalized_label = labels[label]
                    row[label_index] = normalized_label
                    writers[filename].writerow(row)
                    counts[filename] += 1
        for filename in counts:
            (temporary / filename).replace(output_dir / filename)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Source labelled CSV")
    parser.add_argument("--output-dir", type=Path, help="Destination folder (default: alongside source CSV)")
    args = parser.parse_args()
    try:
        counts = split_dataset(args.csv, args.output_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    destination = args.output_dir if args.output_dir is not None else args.csv.parent
    for filename, count in counts.items():
        print(f"{destination / filename}: {count:,} documents")
    print(f"Total: {sum(counts.values()):,} documents")


if __name__ == "__main__":
    main()
