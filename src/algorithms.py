"""Hand-implemented graph algorithms (BFS, Brandes betweenness, PageRank).
Each takes a networkx Graph only as
an adjacency source (G[u] for neighbors) -- the traversal/ranking logic
itself is not delegated to a networkx algorithm."""
from collections import deque


def bfs_shortest_path_lengths(G, source):
    """Single-source shortest path lengths (unweighted) via plain BFS."""
    dist = {source: 0}
    q = deque([source])
    while q:
        u = q.popleft()
        for v in G[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def brandes_betweenness(G):
    """Brandes' algorithm (2001) for exact betweenness centrality on an
    unweighted graph, O(|V||E|) total."""
    betweenness = {v: 0.0 for v in G.nodes()}

    for s in G.nodes():
        # BFS from s, tracking predecessors and shortest-path counts sigma.
        sigma = {v: 0 for v in G.nodes()}
        sigma[s] = 1
        dist = {s: 0}
        preds = {v: [] for v in G.nodes()}
        order = []
        q = deque([s])
        while q:
            v = q.popleft()
            order.append(v)
            for w in G[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    q.append(w)
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)

        # Back-propagate dependency scores in reverse BFS order.
        delta = {v: 0.0 for v in G.nodes()}
        for w in reversed(order):
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
            if w != s:
                betweenness[w] += delta[w]

    # Each shortest path pair was counted once per direction (undirected).
    for v in betweenness:
        betweenness[v] /= 2.0

    return betweenness


def pagerank(edges, vertices, alpha, beta):
    """Linear-algebra PageRank solver: solves (I - alpha*M)x = beta*1 directly
    via matrix inversion (matching the lecture's formulation), adapted to take an
    edge iterable directly (an undirected edge {u, v} is passed in as both
    (u, v) and (v, u) by the caller, so each direction is a 'real' directed
    edge for this solver)."""
    import numpy as np

    order = sorted(vertices)
    index = {v: i for i, v in enumerate(order)}
    n = len(order)

    out_degree = {v: 0 for v in order}
    for x, _ in edges:
        out_degree[x] += 1

    m = [[0.0] * n for _ in range(n)]
    for x, y in edges:
        d = out_degree[x] if out_degree[x] > 0 else 1
        m[index[y]][index[x]] += 1.0 / d

    mat = [[(1.0 if i == j else 0.0) - alpha * m[i][j] for j in range(n)]
           for i in range(n)]

    inv = np.linalg.inv(mat)
    x = [beta * sum(row) for row in inv]

    return {order[i]: x[i] for i in range(n)}
