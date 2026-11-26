import csv
from itertools import product
from pathlib import Path
from time import perf_counter
import matplotlib.pyplot as plt

from Shingling import *
from CompareSets import *
from MinHashing import *
from CompareSignatures import *
from LSH import *


def validate_parameters(s, k, num_hashes, num_bands):
    if not 0 <= s <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if k < 1 or num_hashes < 1 or num_bands < 1:
        raise ValueError("k, num_hashes, and num_bands must be positive")
    if num_hashes % num_bands != 0:
        raise ValueError("num_hashes must be divisible by num_bands")


def print_parameters(s, k, num_hashes, num_bands):
    rows_per_band = num_hashes // num_bands
    print(
        f"Settings: k={k}, {num_hashes} hashes, "
        f"{num_bands} bands of {rows_per_band} rows"
    )
    print(f"Similarity threshold: {s:g}")


def find_similar_documents(documents, s, k, num_hashes, num_bands, split_index=None):
    validate_parameters(s, k, num_hashes, num_bands)
    start = perf_counter()
    ####### Shingling ######
    shingling = Shingling(k)
    
    shingle_sets = []
    for doc in documents:
         hashed_shingles = shingling.get_hashed_shingles(doc)
         shingle_set = set(hashed_shingles)
         shingle_sets.append(shingle_set)
         
    after_shingling = perf_counter()

    ####### MinHashing ######
    minhash = MinHashing(num_hashes)
    signatures = []
    for shingle_set in shingle_sets:
        signature = minhash.compute_minhash_signature(shingle_set)
        signatures.append(signature)
        
    after_minhash = perf_counter()

    ####### LSH ######
    candidates = LSH(num_bands).get_candidate_pairs(signatures, split_index=split_index)
    after_lsh = perf_counter()

    candidate_pairs = []
    similar_pairs = []
    for i, j in sorted(candidates):
        exact = CompareSets(shingle_sets[i], shingle_sets[j]).jaccard_similarity()
        estimate = CompareSignatures.similarity(signatures[i], signatures[j])
        pair = (i, j, exact, estimate)
        candidate_pairs.append(pair)
        if exact >= s:
            similar_pairs.append(pair)
    end = perf_counter()

    return {
        "sets": shingle_sets,
        "signatures": signatures,
        "candidates": candidates,
        "candidate_pairs": candidate_pairs,
        "similar_pairs": similar_pairs,
        "times": (after_shingling - start, after_minhash - after_shingling,after_lsh - after_minhash, end - after_lsh, end - start),
    }


def compare_documents(file_paths, corpus_size, s, k, num_hashes, num_bands, top_n):

    if corpus_size < 1:
        raise ValueError("corpus_size must be positive")
    if len(file_paths) != 2:
        raise ValueError("Provide the AI and human CSV paths")
    if top_n < 1:
        raise ValueError("top_n must be positive")
    validate_parameters(s, k, num_hashes, num_bands)
    documents = []
    names = []
    counts = []
    csv.field_size_limit(1_000_000_000)
    for index, file_path in enumerate(file_paths):
        target = (corpus_size + 1) // 2 if index == 0 else corpus_size // 2
        loaded = 0
        if target:
            with Path(file_path).open(encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                if "text" not in (reader.fieldnames or []):
                    raise ValueError(f"{file_path}: CSV must contain a 'text' column")
                for record, row in enumerate(reader, start=1):
                    text = row.get("text")
                    if text and text.strip():
                        documents.append(text)
                        names.append(f"{file_path} record {record}")
                        loaded += 1
                        if loaded == target:
                            break
            if loaded < target:
                raise ValueError(f"{file_path}: need {target} nonempty essays, found {loaded}")
        counts.append(loaded)


    result = find_similar_documents(
        documents, s, k, num_hashes, num_bands, split_index=counts[0]
    )
    
    lsh_seconds = result["times"][-1]
    print(corpus_size, "documents:", counts[0], "AI,", counts[1], "human")
    print(f"LSH pipeline total: {lsh_seconds:.4f} seconds", flush=True)
    possible_pairs = counts[0] * counts[1]
    print(f"Checking all {possible_pairs:,} AI-human pairs for the exact baseline...", flush=True)
    exact_start = perf_counter()
    exact_matches = set()
    for i, j in product(range(counts[0]), range(counts[0], len(documents))):
        score = CompareSets(result["sets"][i], result["sets"][j]).jaccard_similarity()
        if score >= s:
            exact_matches.add((i, j))
    exact_pair_seconds = perf_counter() - exact_start
    # Reuse the measured preparation cost, counting shingling once in each total.
    exact_seconds = result["times"][0] + exact_pair_seconds
    lsh_matches = {(i, j) for i, j, score, estimate in result["similar_pairs"]}
    missed = exact_matches - lsh_matches
    print(f"Exact cross-file total: {exact_seconds:.4f} seconds")
    print(f"Exact comparisons: {possible_pairs:,} | LSH candidate comparisons: {len(result['candidates']):,}")
    print(f"Similar pairs (Jaccard >= {s:g}): exact={len(exact_matches):,}, LSH={len(lsh_matches):,}")
    print(f"Missed similar pairs: {len(missed):,}")
    if exact_matches:
        print(f"LSH recall: {len(lsh_matches & exact_matches) / len(exact_matches):.2%}")

    for title, key in (("Similar", "similar_pairs"), ("Candidates", "candidate_pairs")):
        ranked = sorted(result[key], key=lambda pair: (-pair[2], pair[0], pair[1]))[:top_n]
        print(f"\nTop {top_n} {title} (showing {len(ranked)}):")
        if not ranked:
            print("  None found.")
        for rank, (i, j, exact, estimate) in enumerate(ranked, start=1):
            print(f"  {rank}. {names[i]} <-> {names[j]}")
            print(f"     Jaccard: {exact:.2%} | MinHash: {estimate:.2%} | Similar: {exact >= s}")
    return (len(documents), lsh_seconds, exact_seconds, len(result["candidates"]),
            len(lsh_matches), len(exact_matches))


if __name__ == "__main__":
    inputfile1 = "datasets/ai_text/ai.csv"
    inputfile2 = "datasets/ai_text/human.csv"
    k = 3
    num_hashes = 100
    num_bands = 20
    s = 0.7
    sizes = [10,100,500,1000,2000]  # Total documents, split between the two CSVs
    top_n = 3
    plot_path = "comparison_runtime.png"  #set to None to disable the plot

    try:
        validate_parameters(s, k, num_hashes, num_bands)
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError("sizes must contain positive document counts")
        print_parameters(s, k, num_hashes, num_bands)
        measurements = []
        for size in sizes:
            measurement = compare_documents(
                [inputfile1, inputfile2], size, s, k, num_hashes, num_bands, top_n,
            )
            measurements.append(measurement)

        if plot_path is not None:
            ordered = sorted(measurements)
            document_counts = [row[0] for row in ordered]
            lsh_times = [row[1] for row in ordered]
            exact_times = [row[2] for row in ordered]
            figure, axis = plt.subplots(figsize=(8, 5))
            try:
                figure.suptitle(
                    f" AI/human document | k={k}, {num_hashes} hashes, "
                    f"{num_bands} bands, s={s:g}", fontsize=12,
                )
                axis.plot(document_counts, exact_times, marker="s", label="Exact similarity")
                axis.plot(document_counts, lsh_times, marker="o", label="Approximate similarity")
                axis.set_title("AI versus human: Approximate and Exact similarity")
                axis.set_xlabel("Total number of documents")
                axis.set_ylabel("Execution time (seconds)")
                axis.set_xticks(document_counts)
                axis.set_xlim(left=0)
                axis.set_ylim(0, max(max(lsh_times + exact_times) * 1.15, 0.001))
                axis.grid(alpha=0.25)
                axis.legend()
                figure.tight_layout(rect=(0, 0.08, 1, 0.92))
                Path(plot_path).parent.mkdir(parents=True, exist_ok=True)
                figure.savefig(plot_path, dpi=160)
            finally:
                plt.close(figure)
            print(f"\nPlot saved to: {plot_path}")

    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(f"Error: {error}")
