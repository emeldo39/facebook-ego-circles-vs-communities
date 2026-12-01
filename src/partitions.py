"""Shared, seeded Louvain partitions for every per-ego graph.

Louvain (python-louvain) is randomized: different runs give different
partitions, and earlier versions of this pipeline ran it separately in
Phase 3 and Phase 4, so the two phases analysed different partitions.
Every downstream script now goes through this module, which fixes the
seed and caches the partition so all phases see exactly the same one.
"""
import json
import os

import community as community_louvain

import data_loader as dl

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))
CACHE_PATH = os.path.join(RESULTS_DIR, "louvain_partitions.json")

SEED = 42
RESOLUTION = 1.0


def louvain(G, seed=SEED, resolution=RESOLUTION):
    """Returns {node: community_id} for one seeded Louvain run."""
    return community_louvain.best_partition(G, random_state=seed, resolution=resolution)


def partition_to_communities(partition):
    communities = {}
    for node, cid in partition.items():
        communities.setdefault(cid, []).append(node)
    # deterministic ordering: largest community first, ties by smallest node id
    return sorted(communities.values(), key=lambda c: (-len(c), min(c)))


def get_partition(ego_id, recompute=False):
    """Cached, seeded partition for one ego (as a list of communities)."""
    cache = {}
    if os.path.exists(CACHE_PATH) and not recompute:
        with open(CACHE_PATH) as f:
            cache = json.load(f)
    key = str(ego_id)
    if key not in cache:
        G = dl.load_ego_graph(ego_id)
        cache[key] = partition_to_communities(louvain(G))
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(CACHE_PATH, "w") as f:
            json.dump(cache, f)
    return cache[key]


def build_all(recompute=True):
    """(Re)builds the cache for all egos in one pass."""
    cache = {}
    for ego in dl.EGO_IDS:
        G = dl.load_ego_graph(ego)
        cache[str(ego)] = partition_to_communities(louvain(G))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f)
    return cache


if __name__ == "__main__":
    build_all()
    print("Saved seeded partitions (seed=%d) to %s" % (SEED, CACHE_PATH))
