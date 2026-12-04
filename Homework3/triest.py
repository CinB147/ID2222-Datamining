from typing import Dict, Optional, Set, Tuple

from reservoir import Reservoir

Edge = Tuple[int, int]


def add_edge(adj_list: Dict[int, Set[int]], u: int, v: int) -> None:
    adj_list.setdefault(u, set()).add(v)
    adj_list.setdefault(v, set()).add(u)


def remove_edge(adj_list: Dict[int, Set[int]], u: int, v: int) -> None:
    for a, b in ((u, v), (v, u)):
        if a in adj_list:
            adj_list[a].discard(b)
            if not adj_list[a]:
                del adj_list[a]


def shared_neighbors(adj_list: Dict[int, Set[int]], u: int, v: int) -> Set[int]:
    if u not in adj_list or v not in adj_list:
        return set()
    neighbors_u = adj_list[u]
    neighbors_v = adj_list[v]
    return neighbors_u.intersection(neighbors_v)

#samples edges first in reservior, updates counts on insert/evict, then scales by xi
class TriestBase:

    def __init__(self, M: int, seed: Optional[int] = None) -> None:
        if M < 6:
            raise ValueError("M must be >= 6")
        self.M = M
        self.reservoir = Reservoir(M, seed=seed)
        self.adj_list: Dict[int, Set[int]] = {}
        self.tau = 0.0 #global triangle estimate
        self.tau_local: Dict[int, float] = {} #local triangle estimates

    def update_counters(self, delta: float, u: int, v: int) -> None:
        shared = shared_neighbors(self.adj_list, u, v)
        if not shared:
            return
        self.tau += delta * len(shared)
        for node, increment in ((u, delta * len(shared)), (v, delta * len(shared))):
            val = self.tau_local.get(node, 0.0) + increment
            if val == 0.0:
                self.tau_local.pop(node, None)
            else:
                self.tau_local[node] = val
        for c in shared:
            val = self.tau_local.get(c, 0.0) + delta
            if val == 0.0:
                self.tau_local.pop(c, None)
            else:
                self.tau_local[c] = val

    def process_edge(self, u: int, v: int) -> None:
        if u == v:
            return
        edge = (u, v) if u < v else (v, u)
        inserted, evicted = self.reservoir.add(edge)
        if inserted:
            if evicted is not None:
                remove_edge(self.adj_list, evicted[0], evicted[1])
                self.update_counters(-1.0, evicted[0], evicted[1])
            add_edge(self.adj_list, edge[0], edge[1])
            self.update_counters(1.0, edge[0], edge[1])

    def xi(self) -> float:
        t, m = self.reservoir.t, self.M
        if t <= m:
            return 1.0
        return max(1.0, (t * (t - 1) * (t - 2)) / (m * (m - 1) * (m - 2)))

    def estimate_global(self) -> float:
        return self.xi() * self.tau

    def estimate_local(self, u: int) -> float:
        return self.xi() * self.tau_local.get(u, 0.0)


# TRIEST-improve : counts triangles before sampling with weight eta, and never subtracts evictions
class TriestImpr:


    def __init__(self, M: int, seed: Optional[int] = None) -> None:
        if M < 6:
            raise ValueError("M must be >= 6")
        self.M = M
        self.reservoir = Reservoir(M, seed=seed)
        self.adj_list: Dict[int, Set[int]] = {}
        self.tau = 0.0 #global triangle estimate
        self.tau_local: Dict[int, float] = {} #local triangle estimates

    def update_counters(self, eta: float, u: int, v: int) -> None:
        shared = shared_neighbors(self.adj_list, u, v)
        if not shared:
            return
        increment = eta * len(shared)
        self.tau += increment
        self.tau_local[u] = self.tau_local.get(u, 0.0) + increment
        self.tau_local[v] = self.tau_local.get(v, 0.0) + increment
        for c in shared:
            self.tau_local[c] = self.tau_local.get(c, 0.0) + eta

    def process_edge(self, u: int, v: int) -> None:
        if u == v:
            return
        edge = (u, v) if u < v else (v, u)
        next_t, m = self.reservoir.t + 1, self.M
        eta = 1.0 if next_t <= m else max(1.0, ((next_t - 1) * (next_t - 2)) / (m * (m - 1)))

        self.update_counters(eta, edge[0], edge[1])

        inserted, evicted = self.reservoir.add(edge)
        if inserted:
            if evicted is not None:
                remove_edge(self.adj_list, evicted[0], evicted[1])
            add_edge(self.adj_list, edge[0], edge[1])

    def estimate_global(self) -> float:
        return self.tau

    def estimate_local(self, u: int) -> float:
        return self.tau_local.get(u, 0.0)


