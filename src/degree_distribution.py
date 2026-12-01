"""Phase 1: degree distribution -- CCDF plot and maximum-likelihood
power-law tail fit, for the real graph with and without ego nodes, each
benchmarked against an Erdos-Renyi graph and a configuration-model graph
matched on |V| (and, for the configuration model, the exact degree
sequence)."""
import json
import os

import networkx as nx
import powerlaw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_loader as dl

RESULTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "figures"))


def ccdf(degrees):
    """P(K >= k) for each distinct degree k present in the sample."""
    degrees = sorted(degrees)
    n = len(degrees)
    xs, ys = [], []
    for i, k in enumerate(degrees):
        xs.append(k)
        ys.append((n - i) / n)
    return xs, ys


def fit_power_law(degrees):
    fit = powerlaw.Fit([d for d in degrees if d > 0], discrete=True, verbose=False)
    R, p = fit.distribution_compare("power_law", "lognormal", normalized_ratio=True)
    return {
        "alpha": fit.power_law.alpha,
        "xmin": fit.power_law.xmin,
        "loglikelihood_ratio_vs_lognormal": R,
        "p_value_vs_lognormal": p,
    }


def plot_ccdf(curves, out_path, title):
    plt.figure(figsize=(6, 5))
    for label, degrees in curves:
        xs, ys = ccdf(degrees)
        plt.loglog(xs, ys, marker=".", linestyle="none", label=label, alpha=0.7)
    plt.xlabel("degree k")
    plt.ylabel("P(K >= k)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    G = dl.load_combined_graph()
    H = dl.ego_removed_graph(G)

    real_degrees = [d for _, d in G.degree()]
    ego_free_degrees = [d for _, d in H.degree()]

    n, m = G.number_of_nodes(), G.number_of_edges()
    avg_degree = 2 * m / n

    er = nx.gnm_random_graph(n, m, seed=0)
    er_degrees = [d for _, d in er.degree()]

    config_multi = nx.configuration_model([d for _, d in G.degree()], seed=0)
    config_degrees = [d for n_, d in config_multi.degree()]

    results = {
        "real_with_egos": fit_power_law(real_degrees),
        "real_without_egos": fit_power_law(ego_free_degrees),
        "max_degree_with_egos": max(real_degrees),
        "max_degree_without_egos": max(ego_free_degrees),
    }

    out_path = os.path.join(RESULTS_DIR, "degree_distribution_fit.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print("Saved fit results to", out_path)

    plot_ccdf(
        [("ego-Facebook (with egos)", real_degrees),
         ("ego-Facebook (egos removed)", ego_free_degrees),
         ("Erdos-Renyi (matched n, m)", er_degrees),
         ("configuration model (real degree seq.)", config_degrees)],
        os.path.join(FIGURES_DIR, "degree_ccdf.png"),
        "Degree CCDF: real graph vs. random-graph baselines",
    )
    print("Saved figure to", os.path.join(FIGURES_DIR, "degree_ccdf.png"))


if __name__ == "__main__":
    main()
