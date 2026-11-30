import statistics as stat 
import time as t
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

    # Orient edges from lower-degree (tie-break by node ID) to higher-degree node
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
    dataset_path = "data/facebook_combined.txt/facebook_combined.txt"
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

    m_values = [500, 2000, 5000, 10000]
    seeds = [1, 5, 10, 30, 42]

    for mode in (TriestBase, TriestImpr):
        print(f"=== {mode.__name__} ===")
        for M in m_values:
            estimates: List[float] = []
            for seed in seeds:
                model = mode(M=M, seed=seed)
                for u, v in edges:
                    model.process_edge(u, v)
                estimates.append(model.estimate_global())

            avg_est = stat.mean(estimates)
            abs_errors = [abs(e - exact_triangles) for e in estimates]
            avg_abs_err = stat.mean(abs_errors)
            avg_rel_err = (avg_abs_err / exact_triangles) * 100.0
            std_dev = stat.stdev(estimates)

            print(f"M = {M:,} (seeds={seeds})")
            print(f"  Estimates:                  {[round(e) for e in estimates]}")
            print(f"  Average estimate:           {avg_est:,.1f}")
            print(f"  Average error:              {avg_abs_err:,.1f} ({avg_rel_err:.2f}%)")
            print(f"  Standard deviation (stab.): {std_dev:,.1f}")
        print()


if __name__ == "__main__":
    main()
