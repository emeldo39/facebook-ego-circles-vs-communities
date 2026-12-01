"""Loads the SNAP ego-Facebook dataset: the combined graph, per-ego graphs,
ground-truth circles, and anonymized profile features."""
import os

import networkx as nx

EGO_IDS = [0, 107, 348, 414, 686, 698, 1684, 1912, 3437, 3980]

_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(_HERE, "..", "data"))


def load_combined_graph(data_dir=DATA_DIR):
    path = os.path.join(data_dir, "facebook_combined.txt")
    return nx.read_edgelist(path, nodetype=int)


def ego_removed_graph(G, ego_ids=EGO_IDS):
    H = G.copy()
    H.remove_nodes_from(ego_ids)
    return H


def load_ego_graph(ego_id, data_dir=DATA_DIR):
    """Friend-to-friend edges from <ego>.edges, plus the ego node connected
    to every friend listed in <ego>.feat (ego-friend edges are not stored
    explicitly in the SNAP files, since they are implied by construction)."""
    base = os.path.join(data_dir, "facebook", str(ego_id))

    friends = set()
    with open(f"{base}.feat") as f:
        for line in f:
            friends.add(int(line.split()[0]))

    G = nx.Graph()
    G.add_node(ego_id)
    G.add_nodes_from(friends)
    with open(f"{base}.edges") as f:
        for line in f:
            a, b = (int(x) for x in line.split())
            G.add_edge(a, b)
    for friend in friends:
        G.add_edge(ego_id, friend)

    return G


def load_circles(ego_id, data_dir=DATA_DIR):
    """Returns {circle_name: set(node_id)}."""
    path = os.path.join(data_dir, "facebook", f"{ego_id}.circles")
    circles = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            circles[parts[0]] = set(int(x) for x in parts[1:])
    return circles


def load_featnames(ego_id, data_dir=DATA_DIR):
    """Returns {feature_index: feature_name}."""
    path = os.path.join(data_dir, "facebook", f"{ego_id}.featnames")
    names = {}
    with open(path) as f:
        for line in f:
            idx, name = line.split(" ", 1)
            names[int(idx)] = name.strip()
    return names


def load_features(ego_id, data_dir=DATA_DIR):
    """Returns {node_id: [0/1, ...]} for every friend and the ego itself."""
    base = os.path.join(data_dir, "facebook", str(ego_id))
    features = {}
    with open(f"{base}.feat") as f:
        for line in f:
            parts = [int(x) for x in line.split()]
            features[parts[0]] = parts[1:]
    with open(f"{base}.egofeat") as f:
        features[ego_id] = [int(x) for x in f.readline().split()]
    return features
