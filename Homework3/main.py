import statistics as stat 
import time as t
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from typing import Dict, List, Set, Tuple

from triest import TriestBase, TriestImpr

def read_file(filepath):
    edges = set()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            u, v = map(int, line.split())
            if u != v:
                edges.add((u, v) if u < v else (v, u))
    return list(edges)


def count_exact_triangles(edges: List[Tuple[int, int]]) -> int:
    """ exact global triangle count using degree-oriented adjacency"""
    adj: Dict[int, Set[int]] = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    oriented: Dict[int, Set[int]] = {}
    for u, nbrs in adj.items():
        deg_u = len(nbrs)
        out = {v for v in nbrs if (len(adj[v]) > deg_u) or (len(adj[v]) == deg_u and v > u)}
        if out:
            oriented[u] = out

    triangles = 0
    for u, out_u in oriented.items():
        for v in out_u:
            out_v = oriented.get(v)
            if not out_v:
                continue
            if len(out_u) < len(out_v):
                triangles += sum(1 for w in out_u if w in out_v)
            else:
                triangles += sum(1 for w in out_v if w in out_u)
    return triangles


def main():
    dataset_path = "data/web-Google.txt"
    t0 = t.perf_counter()
    edges = read_file(dataset_path)
    load_time = t.perf_counter() - t0

    t1 = t.perf_counter()
    exact_triangles = count_exact_triangles(edges)
    exact_time = t.perf_counter() - t1

    print(f"Dataset: {dataset_path}")
    print(f"Unique undirected edges: {len(edges):,} (loaded in {load_time:.2f}s)")
    print(f"Exact global triangles:  {exact_triangles:,} (computed in {exact_time:.2f}s)")
    print()

    m_values = [10000, 20000, 50000, 100000]
    seeds = [1, 5, 10, 30, 42]
    plot_M, plot_seed, step = 50000, 42, 50000
    plot_rows = []

    for mode in (TriestBase, TriestImpr):
        print(f"=== {mode.__name__} ===")
        mode_start = t.perf_counter()
        for M in m_values:
            estimates: List[float] = []
            run_times: List[float] = []
            for seed in seeds:
                run_start = t.perf_counter()
                model = mode(M=M, seed=seed)
                if M == plot_M and seed == plot_seed:
                    track_exact = (mode is TriestBase)
                    exact_adj: Dict[int, Set[int]] = {}
                    exact_count = 0
                    for idx, (u, v) in enumerate(edges, start=1):
                        if track_exact:
                            if u in exact_adj and v in exact_adj:
                                exact_count += len(exact_adj[u] & exact_adj[v])
                            exact_adj.setdefault(u, set()).add(v)
                            exact_adj.setdefault(v, set()).add(u)
                        model.process_edge(u, v)
                        if idx % step == 0 or idx == len(edges):
                            if track_exact:
                                plot_rows.append({"Processed Edges": idx, "Method": "Exact", "Triangles": exact_count})
                            plot_rows.append({"Processed Edges": idx, "Method": mode.__name__, "Triangles": model.estimate_global()})
                else:
                    for u, v in edges:
                        model.process_edge(u, v)
                estimates.append(model.estimate_global())
                run_times.append(t.perf_counter() - run_start)

            avg_est = stat.mean(estimates)
            abs_errors = [abs(e - exact_triangles) for e in estimates]
            avg_abs_err = stat.mean(abs_errors)
            avg_rel_err = (avg_abs_err / exact_triangles) * 100.0
            std_dev = stat.stdev(estimates)
            avg_time = stat.mean(run_times)
            total_m_time = sum(run_times)

            print(f"M = {M:,} (seeds={seeds})")
            print(f"  Estimates:                  {[round(e) for e in estimates]}")
            print(f"  Average estimate:           {avg_est:,.1f}")
            print(f"  Average error:              {avg_abs_err:,.1f} ({avg_rel_err:.2f}%)")
            print(f"  Standard deviation (stab.): {std_dev:,.1f}")
            print(f"  Time:                       avg {avg_time:.2f}s/run (total {total_m_time:.2f}s)")
        mode_total = t.perf_counter() - mode_start
        print(f"Total {mode.__name__} time: {mode_total:.2f}s\n")

    plot_triangles_over_edges(plot_rows, M=plot_M, seed=plot_seed)


def plot_triangles_over_edges(rows: List[dict], M: int = 50000, seed: int = 42) -> None:
    df = pd.DataFrame(rows)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=df, x="Processed Edges", y="Triangles", hue="Method", linewidth=2)
    plt.title(f"Triangle Count Over Processed Edges (M={M:,}, seed={seed})")
    plt.xlabel("Processed Edges (t)")
    plt.ylabel("Global Triangles")
    plt.tight_layout()
    plt.savefig("triangles_over_edges.png", dpi=200)
    plt.close()
    print("Saved triangles_over_edges.png")


if __name__ == "__main__":
    main()
