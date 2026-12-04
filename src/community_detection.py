"""Phase 3: Louvain community detection per ego-network, scored against
ground-truth circles with overlapping NMI (LFK) and best-match Jaccard.
Run per ego-network, not on the merged graph, since circles are defined
per ego, since circles and feature indices are only defined per ego.

Changes from the first version:
  * the headline partition is the seeded, cached one from partitions.py,
    so Phase 4 analyses exactly the same partition;
  * Louvain is also rerun over N_SEEDS seeds to report how stable each
    ego's scores are (mean +- sd);
  * a resolution sweep tests whether finer partitions (gamma > 1) recover
    the users' fine-grained circles better;
  * the average best-match Jaccard is reported both over all circles and
    over circles with >= MIN_CIRCLE_SIZE members (the same filter Phase 4
    uses), since 1-2 person circles cannot score well against any
    community and drag the average down.
"""
import json
import os
import statistics

from cdlib import NodeClustering
from cdlib.evaluation import overlapping_normalized_mutual_information_LFK

import networkx as nx

import data_loader as dl
import partitions as P

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))

N_SEEDS = 20
RESOLUTIONS = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
MIN_CIRCLE_SIZE = 3

# kept for backwards compatibility with older imports
partition_to_communities = P.partition_to_communities


def restrict_to_labeled(communities, labeled_nodes):
    """Intersects each community with the labeled-node universe, dropping
    communities that become empty."""
    restricted = []
    for c in communities:
        c2 = [n for n in c if n in labeled_nodes]
        if c2:
            restricted.append(c2)
    return restricted


def best_jaccard_matches(circles, detected_communities):
    """For each circle, find its best-overlapping detected community."""
    det_sets = [set(c) for c in detected_communities]
    matches = []
    for name, circle in circles.items():
        best_score, best_idx = 0.0, None
        for i, d in enumerate(det_sets):
            union = len(circle | d)
            if union == 0:
                continue
            score = len(circle & d) / union
            if score > best_score:
                best_score, best_idx = score, i
        matches.append({"circle": name, "circle_size": len(circle),
                        "best_match_community": best_idx,
                        "jaccard": best_score})
    return matches


def labeled_circles(ego_id):
    circles = dl.load_circles(ego_id)
    labeled = set().union(*circles.values()) if circles else set()
    restricted = {name: c & labeled for name, c in circles.items()}
    restricted = {name: c for name, c in restricted.items() if c}
    return circles, labeled, restricted


def score_partition(communities, circles_restricted, labeled_nodes):
    detected_restricted = restrict_to_labeled(communities, labeled_nodes)
    matches = best_jaccard_matches(circles_restricted, detected_restricted)
    big = [m["jaccard"] for m in matches if m["circle_size"] >= MIN_CIRCLE_SIZE]
    true_cover = NodeClustering(list(circles_restricted.values()), graph=None,
                                method_name="ground_truth_circles", overlap=True)
    det_cover = NodeClustering(detected_restricted, graph=None,
                               method_name="louvain", overlap=False)
    nmi = overlapping_normalized_mutual_information_LFK(true_cover, det_cover).score
    return {
        "n_detected_communities": len(communities),
        "avg_best_jaccard_all": statistics.mean(m["jaccard"] for m in matches),
        "avg_best_jaccard_min3": statistics.mean(big) if big else None,
        "overlapping_nmi": nmi,
        "jaccard_matches": matches,
    }


def evaluate_ego(ego_id):
    G = dl.load_ego_graph(ego_id)
    circles, labeled, circles_restricted = labeled_circles(ego_id)

    headline = score_partition(P.get_partition(ego_id), circles_restricted, labeled)

    # stability across seeds
    seed_runs = []
    for s in range(N_SEEDS):
        comms = P.partition_to_communities(P.louvain(G, seed=s))
        r = score_partition(comms, circles_restricted, labeled)
        seed_runs.append((r["overlapping_nmi"], r["avg_best_jaccard_min3"],
                          r["n_detected_communities"]))
    nmis = [x[0] for x in seed_runs]
    jacs = [x[1] for x in seed_runs]
    ncom = [x[2] for x in seed_runs]

    # resolution sweep (seeded). Uses networkx's Louvain rather than
    # python-louvain: python-louvain applies `resolution` inconsistently
    # (to the null-model term when moving nodes, but to the internal-edge
    # term when deciding whether a pass improved modularity), so for
    # gamma != 1 it produces non-monotonic, singleton-heavy partitions.
    # networkx uses the standard Reichardt-Bornholdt gamma throughout:
    # gamma > 1 -> more, smaller communities.
    sweep = []
    for gamma in RESOLUTIONS:
        comms = [sorted(c) for c in nx.community.louvain_communities(G, resolution=gamma, seed=P.SEED)]
        r = score_partition(comms, circles_restricted, labeled)
        sweep.append({"resolution": gamma,
                      "n_detected_communities": r["n_detected_communities"],
                      "overlapping_nmi": r["overlapping_nmi"],
                      "avg_best_jaccard_min3": r["avg_best_jaccard_min3"]})

    return {
        "ego_id": ego_id,
        "n_nodes": G.number_of_nodes(),
        "n_circles": len(circles),
        "n_circles_min3": sum(1 for c in circles_restricted.values() if len(c) >= MIN_CIRCLE_SIZE),
        "n_labeled_nodes": len(labeled),
        "labeled_fraction": len(labeled) / (G.number_of_nodes() - 1),
        "seed": P.SEED,
        **{k: headline[k] for k in ("n_detected_communities", "avg_best_jaccard_all",
                                    "avg_best_jaccard_min3", "overlapping_nmi")},
        "stability": {
            "n_seeds": N_SEEDS,
            "nmi_mean": statistics.mean(nmis), "nmi_sd": statistics.stdev(nmis),
            "nmi_min": min(nmis), "nmi_max": max(nmis),
            "jaccard_min3_mean": statistics.mean(jacs), "jaccard_min3_sd": statistics.stdev(jacs),
            "n_communities_min": min(ncom), "n_communities_max": max(ncom),
        },
        "resolution_sweep": sweep,
        "jaccard_matches": headline["jaccard_matches"],
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    P.build_all()
    results = {str(ego): evaluate_ego(ego) for ego in dl.EGO_IDS}

    out_path = os.path.join(RESULTS_DIR, "community_detection.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"{'ego':>6} {'#circ':>6} {'#det':>5} {'J(>=3)':>7} {'ONMI':>6}  {'ONMI mean+-sd over seeds':>26}")
    for ego, r in results.items():
        s = r["stability"]
        print(f"{ego:>6} {r['n_circles']:>6} {r['n_detected_communities']:>5} "
              f"{r['avg_best_jaccard_min3']:>7.3f} {r['overlapping_nmi']:>6.3f}  "
              f"{s['nmi_mean']:>.3f} +- {s['nmi_sd']:.3f} [{s['nmi_min']:.3f}, {s['nmi_max']:.3f}]")
    print("\nResolution sweep (ONMI / #communities):")
    for ego, r in results.items():
        print(f"{ego:>6} " + "  ".join(f"g={x['resolution']}: {x['overlapping_nmi']:.3f}/{x['n_detected_communities']}"
                                       for x in r["resolution_sweep"]))
    print("Saved to", out_path)


if __name__ == "__main__":
    main()
