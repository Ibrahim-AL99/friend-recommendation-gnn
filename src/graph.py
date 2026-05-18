"""
graph.py
--------
Graph construction, temporal split, and hard negative sampling
for the Stanford SNAP Facebook ego-network dataset.
"""

import io
import random
import tarfile

import networkx as nx
import requests

DATA_URL = "https://snap.stanford.edu/data/facebook.tar.gz"
REMOVE_FRAC = 0.20
SEED = 42


def load_graph(url: str = DATA_URL) -> nx.Graph:
    """Download the SNAP Facebook dataset and build the largest connected component."""
    r = requests.get(url)
    r.raise_for_status()

    G = nx.Graph()
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
        for m in tar.getmembers():
            if m.name.endswith(".edges"):
                ego_id = m.name.split("/")[-1].replace(".edges", "")
                f = tar.extractfile(m)
                if f is None:
                    continue
                for line in f:
                    u, v = line.split()
                    node_u = f"{ego_id}_{u.decode()}"
                    node_v = f"{ego_id}_{v.decode()}"
                    if node_u != node_v:
                        G.add_edge(node_u, node_v)

    # Keep only the largest connected component
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return G


def temporal_split(G_full: nx.Graph, remove_frac: float = REMOVE_FRAC, seed: int = SEED):
    """
    Simulate a temporal split by removing a fraction of non-tree edges.

    Returns
    -------
    G_past : nx.Graph
        The observed (training) graph.
    removed : list of tuples
        Positive edge samples (label = 1).
    """
    random.seed(seed)
    T = nx.minimum_spanning_tree(G_full)
    tree_edges = {tuple(sorted(e)) for e in T.edges()}
    all_edges = {tuple(sorted(e)) for e in G_full.edges()}

    removable = list(all_edges - tree_edges)
    k = int(remove_frac * len(removable))
    removed = random.sample(removable, k)

    G_past = G_full.copy()
    G_past.remove_edges_from(removed)
    assert nx.is_connected(G_past), "G_past is disconnected!"
    return G_past, removed


def sample_hard_negatives(G_past: nx.Graph, G_full: nx.Graph, k: int, seed: int = SEED):
    """Sample k hard negatives: 2-hop pairs in G_past with no edge in G_full."""
    rng = random.Random(seed)
    hard = set()
    nodes = list(G_past.nodes())

    while len(hard) < k:
        u = rng.choice(nodes)
        nbrs = list(G_past.neighbors(u))
        if not nbrs:
            continue
        w = rng.choice(nbrs)
        cand = set(G_past.neighbors(w)) - {u}
        if not cand:
            continue
        v = rng.choice(list(cand))
        if u != v and not G_full.has_edge(u, v):
            hard.add(tuple(sorted((u, v))))

    return list(hard)
