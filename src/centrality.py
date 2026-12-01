"""Phase 2: degree, Brandes betweenness, and PageRank centrality, with and
without ego nodes, flagging which top-ranked nodes are ego nodes."""
import json
import os

import networkx as nx

import data_loader as dl
from algorithms import brandes_betweenness, pagerank

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))


def pagerank_on_undirected(G, alpha=0.85, beta=1.0):
    """Feeds each undirected edge to the Assignment 3 solver as both
    directed edges, so the solver's A matrix (edge from j to i) is
    symmetric, matching an undirected graph."""
    edges = set()
    for u, v in G.edges():
        edges.add((u, v))
        edges.add((v, u))
    return pagerank(edges, set(G.nodes()), alpha, beta)


def top_k(scores, k, ego_ids):
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [{"node": n, "score": s, "is_ego": n in ego_ids} for n, s in ranked]


def top_k_non_ego(scores, k, ego_ids):
    non_ego = {n: s for n, s in scores.items() if n not in ego_ids}
    ranked = sorted(non_ego.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [{"node": n, "score": s} for n, s in ranked]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    G = dl.load_combined_graph()
    ego_ids = set(dl.EGO_IDS)

    degree = dict(G.degree())
    betweenness = brandes_betweenness(G)
    pr = pagerank_on_undirected(G)

    results = {
        "degree_top20": top_k(degree, 20, ego_ids),
        "betweenness_top20": top_k(betweenness, 20, ego_ids),
        "pagerank_top20": top_k(pr, 20, ego_ids),
        "degree_top20_non_ego": top_k_non_ego(degree, 20, ego_ids),
        "betweenness_top20_non_ego": top_k_non_ego(betweenness, 20, ego_ids),
        "pagerank_top20_non_ego": top_k_non_ego(pr, 20, ego_ids),
        "degree_pagerank_correlation": None,  # filled in below
    }

    import numpy as np
    nodes = sorted(G.nodes())
    deg_vec = np.array([degree[n] for n in nodes])
    pr_vec = np.array([pr[n] for n in nodes])
    from scipy import stats
    results["degree_pagerank_correlation"] = float(np.corrcoef(deg_vec, pr_vec)[0, 1])
    results["degree_pagerank_spearman"] = float(stats.spearmanr(deg_vec, pr_vec)[0])
    non_ego = np.array([n not in ego_ids for n in nodes])
    results["degree_pagerank_correlation_non_ego"] = float(np.corrcoef(deg_vec[non_ego], pr_vec[non_ego])[0, 1])
    results["degree_pagerank_spearman_non_ego"] = float(stats.spearmanr(deg_vec[non_ego], pr_vec[non_ego])[0])

    out_path = os.path.join(RESULTS_DIR, "centrality_top20.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
