"""Phase 4: uses each ego's anonymized profile features to explain where
detected communities (Louvain) agree or disagree with user-defined circles
-- the "which profile features explain where they diverge" half of the
research question. Feature indices are per-ego and not comparable across
egos, so everything here runs per ego-network (same scope as Phase 3).

Changes from the first version:
  * uses the same seeded, cached Louvain partition as Phase 3
    (partitions.py) instead of rerunning Louvain unseeded;
  * raw homogeneity (share of members holding the single most common value
    in the best category) is biased in two ways: it is inflated by values
    almost everyone in the ego network shares (e.g. one locale), and, as a
    max over ~10-20 categories, it is inflated for small groups. Each
    circle's homogeneity is therefore also compared with random groups of
    the same size drawn from the same ego's friends ("excess homogeneity"
    and a z-score);
  * best-match Jaccard is likewise size-dependent (a small circle inside a
    large community has a low ceiling), so it gets the same treatment
    ("excess Jaccard": observed minus the mean for random same-size groups
    scored against the same partition);
  * correlations are reported as Pearson and Spearman with p-values,
    controlling for circle size, and within each ego, not just pooled.
"""
import json
import math
import os
import random
import re
import statistics
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

import data_loader as dl
import partitions as P
from community_detection import (restrict_to_labeled, best_jaccard_matches,
                                 labeled_circles, MIN_CIRCLE_SIZE)

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))

N_NULL = 500          # random same-size groups per circle
NULL_SEED = 7
MIN_PRESENT = 3       # ignore a category if fewer members have feature data

_SUFFIX_RE = re.compile(r";(id;)?anonymized feature \d+$")


def feature_category(name):
    """'education;school;id;anonymized feature 24' -> 'education;school'."""
    return _SUFFIX_RE.sub("", name)


def category_index_map(featnames):
    """Returns {category: [feature_index, ...]}."""
    categories = defaultdict(list)
    for idx, name in featnames.items():
        categories[feature_category(name)].append(idx)
    return categories


def group_homogeneity(group_nodes, features, indices):
    """Fraction of group_nodes sharing the single most common value within
    this feature category, plus which value index that is."""
    counts = Counter()
    present = 0
    for node in group_nodes:
        vec = features.get(node)
        if vec is None:
            continue
        present += 1
        for idx in indices:
            if idx < len(vec) and vec[idx] == 1:
                counts[idx] += 1
    if not counts or present == 0:
        return {"homogeneity": 0.0, "best_feature_index": None, "n_present": present}
    best_idx, best_count = counts.most_common(1)[0]
    return {"homogeneity": best_count / present, "best_feature_index": best_idx,
            "n_present": present}


def best_categories_for_group(group_nodes, features, categories, top_n=3):
    scored = []
    for cat, indices in categories.items():
        h = group_homogeneity(group_nodes, features, indices)
        if h["n_present"] >= MIN_PRESENT:
            scored.append((cat, h["homogeneity"], h["best_feature_index"], h["n_present"]))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [{"category": c, "homogeneity": round(h, 3), "best_feature_index": idx, "n_present": n}
            for c, h, idx, n in scored[:top_n]]


def top_homogeneity(group_nodes, features, categories):
    best = best_categories_for_group(group_nodes, features, categories, top_n=1)
    return best[0]["homogeneity"] if best else None


def evaluate_ego(ego_id, rng):
    communities = P.get_partition(ego_id)
    _, labeled, circles_restricted = labeled_circles(ego_id)
    detected_restricted = restrict_to_labeled(communities, labeled)
    matches = best_jaccard_matches(circles_restricted, detected_restricted)

    featnames = dl.load_featnames(ego_id)
    features = dl.load_features(ego_id)
    categories = category_index_map(featnames)
    friends = sorted(n for n in features if n != ego_id)
    labeled_list = sorted(labeled)

    null_h_cache, null_j_cache = {}, {}

    def null_h(size):
        if size not in null_h_cache:
            vals = [top_homogeneity(rng.sample(friends, size), features, categories)
                    for _ in range(N_NULL)]
            null_h_cache[size] = [v for v in vals if v is not None]
        return null_h_cache[size]

    def null_j(size):
        if size not in null_j_cache:
            vals = []
            for _ in range(N_NULL):
                g = {"r": set(rng.sample(labeled_list, size))}
                vals.append(best_jaccard_matches(g, detected_restricted)[0]["jaccard"])
            null_j_cache[size] = vals
        return null_j_cache[size]

    per_circle = []
    for m in matches:
        circle_nodes = circles_restricted[m["circle"]]
        size = len(circle_nodes)
        circle_top = best_categories_for_group(circle_nodes, features, categories)
        entry = {
            "circle": m["circle"],
            "circle_size": size,
            "jaccard": round(m["jaccard"], 3),
            "circle_top_features": circle_top,
        }
        if m["best_match_community"] is not None:
            community_nodes = detected_restricted[m["best_match_community"]]
            entry["matched_community_size"] = len(community_nodes)
            entry["community_top_features"] = best_categories_for_group(
                community_nodes, features, categories)
        if size >= MIN_CIRCLE_SIZE and circle_top:
            hn, jn = null_h(size), null_j(size)
            h = circle_top[0]["homogeneity"]
            h_mu, h_sd = statistics.mean(hn), statistics.pstdev(hn)
            j_mu, j_sd = statistics.mean(jn), statistics.pstdev(jn)
            entry["null"] = {
                "homogeneity_mean": round(h_mu, 3),
                "excess_homogeneity": round(h - h_mu, 3),
                "homogeneity_z": round((h - h_mu) / h_sd, 3) if h_sd > 0 else None,
                "jaccard_mean": round(j_mu, 3),
                "excess_jaccard": round(m["jaccard"] - j_mu, 3),
                "jaccard_z": round((m["jaccard"] - j_mu) / j_sd, 3) if j_sd > 0 else None,
            }
        per_circle.append(entry)

    return {"ego_id": ego_id, "per_circle": per_circle}


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    return {"pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_rho": float(sr), "spearman_p": float(sp), "n": int(len(x))}


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after removing a linear effect of z
    from the ranks of each (rank-based partial correlation)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def resid(a, b):
        b1 = np.vstack([b, np.ones_like(b)]).T
        coef, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ coef
    ex, ey = resid(rx, rz), resid(ry, rz)
    r, _ = stats.pearsonr(ex, ey)
    n = len(x)
    t = r * math.sqrt((n - 3) / (1 - r * r))
    p = 2 * stats.t.sf(abs(t), n - 3)
    return {"rho": float(r), "p": float(p), "n": int(n)}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng = random.Random(NULL_SEED)
    all_results = {str(ego): evaluate_ego(ego, rng) for ego in dl.EGO_IDS}

    rows = []
    for ego in dl.EGO_IDS:
        for e in all_results[str(ego)]["per_circle"]:
            if "null" in e:
                rows.append((ego, e["circle"], e["circle_size"], e["jaccard"],
                             e["circle_top_features"][0]["homogeneity"],
                             e["null"]["excess_jaccard"], e["null"]["excess_homogeneity"],
                             e["null"]["homogeneity_z"]))
    ego_col = [r[0] for r in rows]
    size = np.array([r[2] for r in rows], float)
    J = np.array([r[3] for r in rows]); H = np.array([r[4] for r in rows])
    EJ = np.array([r[5] for r in rows]); EH = np.array([r[6] for r in rows])
    logsize = np.log(size)

    per_ego = {}
    for ego in dl.EGO_IDS:
        idx = [i for i, e in enumerate(ego_col) if e == ego]
        if len(idx) >= 5:
            r, p = stats.spearmanr(EJ[idx], EH[idx])
            per_ego[str(ego)] = {"n": len(idx), "spearman_excessJ_vs_excessH": float(r), "p": float(p)}

    # extremes among analysed circles, with ties made explicit
    jmax, jmin = J.max(), J.min()
    summary = {
        "n_circle_pairs": len(rows),
        "min_circle_size": MIN_CIRCLE_SIZE,
        "n_null_samples": N_NULL,
        "fraction_homogeneity_at_ceiling": float(np.mean(H >= 0.999)),
        # original analysis, reproduced on the shared partition
        "raw_jaccard_vs_raw_homogeneity": corr(J, H),
        # the two confounds
        "raw_jaccard_vs_log_size": corr(J, logsize),
        "raw_homogeneity_vs_log_size": corr(H, logsize),
        "raw_jaccard_vs_raw_homogeneity_partial_on_log_size": partial_spearman(J, H, logsize),
        # size- and base-rate-corrected version
        "excess_homogeneity_vs_log_size": corr(EH, logsize),
        "excess_jaccard_vs_log_size": corr(EJ, logsize),
        "excess_jaccard_vs_excess_homogeneity": corr(EJ, EH),
        "excess_jaccard_vs_excess_homogeneity_partial_on_log_size": partial_spearman(EJ, EH, logsize),
        "per_ego_spearman_excess": per_ego,
        "mean_excess_homogeneity": float(EH.mean()),
        "fraction_circles_homogeneity_z_above_2": float(np.mean([r[7] is not None and r[7] > 2 for r in rows])),
        "best_matched": [{"ego": r[0], "circle": r[1], "size": r[2], "jaccard": r[3]} for r in rows if r[3] == jmax],
        "worst_matched": [{"ego": r[0], "circle": r[1], "size": r[2], "jaccard": r[3]} for r in rows if r[3] == jmin],
        # kept for make_report_figures.py
        "correlation_jaccard_vs_best_feature_homogeneity": corr(J, H)["pearson_r"],
    }
    all_results["_summary"] = summary

    out_path = os.path.join(RESULTS_DIR, "feature_interpretation.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("\nSaved to", out_path)


if __name__ == "__main__":
    main()
