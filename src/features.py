"""
features.py
-----------
Structural link-prediction features computed on G_past only
(no leakage from G_full).
"""

import math

import networkx as nx
import pandas as pd


def compute_features(pairs: list, G_past: nx.Graph) -> pd.DataFrame:
    """
    Compute 5 structural features for each (u, v) node pair.

    Features
    --------
    common_neighbors       : |N(u) ∩ N(v)|
    jaccard                : |N(u) ∩ N(v)| / |N(u) ∪ N(v)|
    adamic_adar            : Σ 1/log(deg(w)) for w in common neighbors
    resource_allocation    : Σ 1/deg(w)      for w in common neighbors
    preferential_attachment: deg(u) × deg(v)
    """
    adj = {n: set(G_past.neighbors(n)) for n in G_past.nodes()}
    deg = {n: len(nbrs) for n, nbrs in adj.items()}

    rows = []
    for u, v in pairs:
        nu, nv = adj[u], adj[v]
        inter = nu & nv
        union = nu | nv
        cn = len(inter)
        rows.append({
            "common_neighbors":        cn,
            "jaccard":                 cn / len(union) if union else 0,
            "adamic_adar":             sum(1 / math.log(deg[w]) for w in inter if deg[w] > 1),
            "resource_allocation":     sum(1 / deg[w]           for w in inter if deg[w] > 0),
            "preferential_attachment": deg[u] * deg[v],
        })
    return pd.DataFrame(rows)


def build_dataset(G_past: nx.Graph, positive_pairs: list, negative_pairs: list, seed: int = 42) -> pd.DataFrame:
    """Combine positive and negative samples into a single shuffled DataFrame."""
    df_pos = compute_features(positive_pairs, G_past)
    df_pos["link"] = 1

    df_neg = compute_features(negative_pairs, G_past)
    df_neg["link"] = 0

    df = (
        pd.concat([df_pos, df_neg], ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return df


FEATURE_COLS = [
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "resource_allocation",
    "preferential_attachment",
]
