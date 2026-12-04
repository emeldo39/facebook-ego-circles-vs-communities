# Structure vs. Self-Defined Circles in Facebook Ego-Networks

COMP 6917 term project. Analyzes the SNAP ego-Facebook dataset to test
whether Louvain-detected communities match users' own self-defined social
circles, and uses profile features to explain where they diverge.

## Setup

Requires Python 3 with:

```
pip install networkx numpy scipy matplotlib powerlaw python-louvain pandas cdlib
```

Dataset: `data/facebook_combined.txt` and `data/facebook/` (10 ego-networks'
`.edges`/`.circles`/`.feat`/`.featnames`/`.egofeat` files), downloaded from
snap.stanford.edu/data/ego-Facebook.html. Already included in this folder.

## Running the pipeline

All scripts live in `src/` and are run from there, in order:

```
cd src
python degree_distribution.py    # Phase 1a: CCDF + power-law fit -> results/, figures/
python small_world.py            # Phase 1b: clustering/diameter/path length, ER + configuration-model baselines, sigma
python centrality.py             # Phase 2: degree/betweenness/PageRank (+ Pearson & Spearman deg-PR)
python community_detection.py    # Phase 3: seeded Louvain vs. circles, 20-seed stability, resolution sweep
python feature_interpretation.py # Phase 4: feature homogeneity vs. structural match, with size-matched null model
python make_report_figures.py    # report figures from results/*.json
```

**Reproducibility.** Louvain is randomized. `partitions.py` fixes the seed
(`SEED = 42`) and caches each ego's partition in
`results/louvain_partitions.json`; Phase 3 rebuilds the cache and Phase 4
reads it, so both phases analyse exactly the same partition. Phase 3 also
reruns Louvain over 20 seeds and reports mean, sd and range of the
overlapping NMI. The resolution sweep uses networkx's Louvain, because
python-louvain applies `resolution` inconsistently for values other than 1.
Phase 4's null model is seeded too (`NULL_SEED = 7`).

**Runtime:** `small_world.py` (~3-5 min: exact all-pairs BFS on the real
graph, the ego-removed graph and three configuration-model graphs) and
`centrality.py` (~1-3 min) are the slow ones. Everything else runs in
well under a minute.

## Code layout

- `data_loader.py` -- loads the combined graph, per-ego graphs, circles,
  and features. Every other script imports this.
- `algorithms.py` -- hand-implemented BFS, Brandes betweenness, and the
  linear-algebra PageRank solver (direct solve via matrix inversion, adapted
  for undirected graphs). Cross-checked
  against networkx's reference implementations.
- `partitions.py` -- seeded, cached Louvain partitions shared by Phases 3 and 4.
- `degree_distribution.py`, `small_world.py`, `centrality.py`,
  `community_detection.py`, `feature_interpretation.py` -- one script per
  analysis phase.
- `make_report_figures.py` -- `jaccard_vs_homogeneity.png`,
  `circles_vs_communities.png`, `resolution_sweep.png`.

## Results

See `results/*.json` for full numeric output and `figures/` for plots.
The final report in the top-level submission cites these files directly.
