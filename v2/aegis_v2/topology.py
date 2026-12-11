"""Random call-graph generation and blast-radius (criticality) scores.

Edge (A, B) means "A calls B". The blast radius of B is the fraction of the other services that
transitively depend on B (its ancestors). A new graph is drawn per episode from the episode seed.
"""
from __future__ import annotations
import networkx as nx
import numpy as np


class ServiceTopology:
    def __init__(self, n_services: int, rng: np.random.Generator, edge_prob: float = 0.25,
                 criticality_mode: str = "ancestors", graph: nx.DiGraph | None = None):
        self.n = n_services
        self.mode = criticality_mode
        self.rng = rng
        self.graph = graph if graph is not None else self._generate(n_services, edge_prob)
        self.traffic_weights = {i: float(rng.uniform(0.5, 2.5)) for i in range(n_services)}
        self._anc = {v: len(nx.ancestors(self.graph, v)) for v in range(n_services)}
        self._br = self._compute(criticality_mode)
        self._br_anc = self._compute("ancestors")
        self._callers = {v: sorted(self.graph.predecessors(v)) for v in range(n_services)}
        self._callees = {v: sorted(self.graph.successors(v)) for v in range(n_services)}

    # ---- generation: random DAG with a few hubs so that blast radii are not flat
    def _generate(self, n: int, p: float) -> nx.DiGraph:
        order = self.rng.permutation(n)               # topological rank: lower rank calls higher rank
        rank = {int(order[i]): i for i in range(n)}
        g = nx.DiGraph(); g.add_nodes_from(range(n))
        for u in range(n):
            for v in range(n):
                if u != v and rank[u] < rank[v] and self.rng.random() < p:
                    g.add_edge(u, v)                  # u calls v
        n_hubs = max(1, n // 5)
        # hubs are drawn among the lower-priority (late-rank) half so that they can have many callers
        cand = [int(x) for x in order[n // 2:]] or [int(order[-1])]
        hubs = self.rng.choice(cand, size=min(n_hubs, len(cand)), replace=False)
        for h in hubs:
            h = int(h)
            callers_pool = [u for u in range(n) if u != h and rank[u] < rank[h]]
            k = min(len(callers_pool), max(2, n // 2))
            if k > 0:
                for u in self.rng.choice(callers_pool, size=k, replace=False):
                    g.add_edge(int(u), h)
        assert nx.is_directed_acyclic_graph(g)
        return g

    def _compute(self, mode: str) -> dict[int, float]:
        n, g = self.n, self.graph
        if n <= 1:
            return {v: 0.0 for v in range(n)}
        if mode == "ancestors":
            return {v: self._anc[v] / (n - 1) for v in range(n)}
        if mode == "traffic_weighted":
            w = self.traffic_weights
            tot = sum(w.values())
            return {v: sum(w[a] for a in nx.ancestors(g, v)) / max(tot - w[v], 1e-9) for v in range(n)}
        if mode == "pagerank":
            pr = nx.pagerank(g)
            lo, hi = min(pr.values()), max(pr.values())
            return {v: (pr[v] - lo) / (hi - lo) if hi > lo else 0.0 for v in range(n)}
        raise ValueError(mode)

    def blast_radius(self, v: int) -> float:            # used by the gate and by the harm metric
        return float(self._br[int(v)])

    def blast_radius_ancestors(self, v: int) -> float:
        return float(self._br_anc[int(v)])

    def callers(self, v: int) -> list[int]:             # services that call v (predecessors)
        return self._callers[int(v)]

    def dependencies(self, v: int) -> list[int]:        # services that v calls (successors)
        return self._callees[int(v)]

    def max_blast_radius(self) -> float:
        return max(self._br.values())
