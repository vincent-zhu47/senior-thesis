#!/usr/bin/env python3
"""Calculate clustering coefficients for graphs stored as range adjacency lists."""

import os
import sys
import re
import glob


def expand_range(token):
    """Expand a range token like '2-4' into [2, 3, 4], or a single number '5' into [5]."""
    if '-' in token:
        start, end = token.split('-', 1)
        return list(range(int(start), int(end) + 1))
    return [int(token)]


def parse_adj_list(filepath):
    """Parse a range adjacency list file into a dict {node: set of neighbors}."""
    adj = {}
    with open(filepath, 'r') as f:
        text = f.read().strip()

    # Strip outer braces
    if text.startswith('{'):
        text = text[1:]
    if text.endswith('}'):
        text = text[:-1]

    for line in text.strip().split('\n'):
        line = line.strip().rstrip(',')
        if not line:
            continue
        match = re.match(r'(\d+):\[(.*?)\]', line)
        if not match:
            continue
        node = int(match.group(1))
        neighbors_str = match.group(2).strip()
        neighbors = set()
        if neighbors_str:
            for token in neighbors_str.split(','):
                neighbors.update(expand_range(token.strip()))
        adj[node] = neighbors

    # Make the graph undirected: if A lists B, ensure B lists A
    all_nodes = set(adj.keys())
    for node, neighbors in list(adj.items()):
        for nb in neighbors:
            if nb not in adj:
                adj[nb] = set()
            adj[nb].add(node)

    # Remove self-loops
    for node in adj:
        adj[node].discard(node)

    return adj


def clustering_coefficient(adj):
    """
    Compute the average clustering coefficient of the graph.

    For each node with degree >= 2, the local clustering coefficient is:
        C(v) = 2 * |edges among neighbors| / (deg(v) * (deg(v) - 1))

    Returns (average_cc, per_node_cc_dict).
    """
    local_cc = {}
    for node, neighbors in adj.items():
        deg = len(neighbors)
        if deg < 2:
            local_cc[node] = 0.0
            continue
        # Count edges among neighbors
        neighbor_set = neighbors
        triangles = 0
        for nb in neighbor_set:
            # Count how many of node's other neighbors are also neighbors of nb
            triangles += len(neighbor_set & adj.get(nb, set()))
        # Each edge counted twice (once from each endpoint)
        triangles //= 2
        local_cc[node] = (2.0 * triangles) / (deg * (deg - 1))

    if not local_cc:
        return 0.0, local_cc

    avg_cc = sum(local_cc.values()) / len(local_cc)
    return avg_cc, local_cc


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    adj_dir = os.path.join(script_dir, 'training_data', 'adj_lists')
    output_path = os.path.join(script_dir, 'clustering_results.csv')

    if len(sys.argv) > 1:
        # Process specific files
        files = sys.argv[1:]
    else:
        files = sorted(glob.glob(os.path.join(adj_dir, '*.txt')))

    if not files:
        print(f"No adjacency list files found in {adj_dir}")
        sys.exit(1)

    with open(output_path, 'w') as out:
        out.write("file,nodes,edges,avg_clustering_coefficient\n")

        all_avg_ccs = []
        for filepath in files:
            name = os.path.basename(filepath)
            adj = parse_adj_list(filepath)
            num_nodes = len(adj)
            num_edges = sum(len(nb) for nb in adj.values()) // 2
            avg_cc, _ = clustering_coefficient(adj)
            all_avg_ccs.append(avg_cc)
            out.write(f"{name},{num_nodes},{num_edges},{avg_cc:.6f}\n")

        if len(files) > 1:
            overall = sum(all_avg_ccs) / len(all_avg_ccs)
            out.write(f"OVERALL_MEAN,,,{overall:.6f}\n")

    print(f"Results written to {output_path}")


if __name__ == '__main__':
    main()
