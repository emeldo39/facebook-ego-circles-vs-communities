"""Phase 1: small-world structure (clustering, diameter, average shortest
path length) for the real graph, the ego-removed graph, and random-graph
baselines (Erdos-Renyi analytically, configuration model empirically)."""
import json
import math
import os
import time

import networkx as nx

import data_loader as dl
from algorithms import bfs_shortest_path_lengths

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))


def exact_diameter_and_apl(G):
    """All-pairs BFS (hand-implemented) over a connected graph."""
    assert nx.is_connected(G), "exact_diameter_and_apl requires a connected graph"
    diameter = 0
    total_dist = 0
    pair_count = 0
    for v in G.nodes():
        dist = bfs_shortest_path_lengths(G, v)
        diameter = max(diameter, max(dist.values()))
        total_dist += sum(dist.values())
        pair_count += len(dist) - 1
    return diameter, total_dist / pair_count


def largest_component_subgraph(G):
    largest = max(nx.connected_components(G), key=len)
    return G.subgraph(largest).copy()


def real_graph_stats(G, label):
    t0 = time.time()
    if not nx.is_connected(G):
        Gc = largest_component_subgraph(G)
        note = f"restricted to largest component ({Gc.number_of_nodes()}/{G.number_of_nodes()} nodes)"
    else:
        Gc = G
        note = "single connected component"
    clustering = nx.average_clustering(G)  # average local clustering, full graph
    transitivity = nx.transitivity(G)      # global clustering (triangle ratio)
    diameter, apl = exact_diameter_and_apl(Gc)
    elapsed = time.time() - t0
    return {
        "label": label,
        "n": G.number_of_nodes(),
        "m": G.number_of_edges(),
        "clustering": clustering,
        "transitivity": transitivity,
        "diameter": diameter,
        "avg_path_length": apl,
        "note": note,
        "seconds": round(elapsed, 1),
    }


def er_baseline_analytical(n, avg_degree):
    """Erdos-Renyi G(n, p) prediction, matched n and average degree
    (which also matches |E| in expectation): L ~ ln(n)/ln(<k>),
    C ~ <k>/n."""
    return {
        "label": "Erdos-Renyi (analytical, matched n & <k>)",
        "n": n,
        "avg_degree": avg_degree,
        "clustering": avg_degree / n,
        "avg_path_length": math.log(n) / math.log(avg_degree),
    }


def configuration_model_baseline(G, seeds=(0, 1, 2)):
    """Configuration-model graphs with the real degree sequence (collapsed
    to simple graphs, dropping self-loops/parallel edges). Preserves the
    real degree distribution, so it is a fairer baseline than
    Erdos-Renyi for both clustering and path length. Averaged over a few
    seeds; path length uses the hand-implemented all-pairs BFS on the
    largest component (the collapsed graph can shed a few nodes)."""
    degree_seq = [d for _, d in G.degree()]
    runs = []
    for seed in seeds:
        multi = nx.configuration_model(degree_seq, seed=seed)
        simple = nx.Graph(multi)
        simple.remove_edges_from(nx.selfloop_edges(simple))
        Gc = largest_component_subgraph(simple)
        diameter, apl = exact_diameter_and_apl(Gc)
        runs.append({
            "seed": seed,
            "m": simple.number_of_edges(),
            "clustering": nx.average_clustering(simple),
            "transitivity": nx.transitivity(simple),
            "largest_component": Gc.number_of_nodes(),
            "diameter": diameter,
            "avg_path_length": apl,
        })
    mean = lambda k: sum(r[k] for r in runs) / len(runs)
    return {
        "label": "Configuration model (empirical, real degree sequence, mean of %d seeds)" % len(runs),
        "n": G.number_of_nodes(),
        "m": mean("m"),
        "clustering": mean("clustering"),
        "transitivity": mean("transitivity"),
        "avg_path_length": mean("avg_path_length"),
        "diameter_max": max(r["diameter"] for r in runs),
        "runs": runs,
    }


def small_world_sigma(C, L, C_rand, L_rand):
    """Humphries & Gurney (2008): sigma = (C/C_rand)/(L/L_rand); sigma > 1
    indicates small-world structure."""
    return (C / C_rand) / (L / L_rand)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    G = dl.load_combined_graph()
    H = dl.ego_removed_graph(G)

    results = {
        "combined": real_graph_stats(G, "ego-Facebook (combined, with egos)"),
        "ego_removed": real_graph_stats(H, "ego-Facebook (10 egos removed)"),
    }
    avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
    results["er_baseline"] = er_baseline_analytical(G.number_of_nodes(), avg_degree)
    results["config_model_baseline"] = configuration_model_baseline(G)

    real, er, cm = results["combined"], results["er_baseline"], results["config_model_baseline"]
    results["sigma"] = {
        "vs_erdos_renyi": small_world_sigma(real["clustering"], real["avg_path_length"],
                                            er["clustering"], er["avg_path_length"]),
        "vs_configuration_model": small_world_sigma(real["clustering"], real["avg_path_length"],
                                                    cm["clustering"], cm["avg_path_length"]),
        "note": "average local clustering; sigma > 1 indicates small-world structure",
    }

    out_path = os.path.join(RESULTS_DIR, "small_world_stats.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    for key, r in results.items():
        print(key, "->", r)
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
