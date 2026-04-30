import numpy as np
from collections import Counter
import os
import glob


def load_graph_edges(filepath):
    """Read edges from a file, handling optional preamble text before 'source,target'.

    Returns (edges, num_lines) where edges is a list of (source, target) tuples
    with integer node IDs and num_lines is the raw line count after the header,
    or (None, 0) if the file doesn't contain valid integer edge data.
    """
    edges = []
    num_lines = 0
    reading = False
    with open(filepath, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped == "source,target":
                reading = True
                continue
            if not reading:
                continue
            num_lines += 1
            parts = stripped.split(",")
            if len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                if a.isdigit() and b.isdigit():
                    edges.append((a, b))
                else:
                    # Non-integer node labels — this file is not "good"
                    return None, 0
    return (edges, num_lines) if edges else (None, 0)


def build_degree_sequence(edges):
    """Build a degree sequence from a list of edges (undirected, no self-loops)."""
    degree = Counter()
    seen = set()
    for a, b in edges:
        if a == b:
            continue
        edge = (min(a, b), max(a, b))
        if edge not in seen:
            seen.add(edge)
            degree[a] += 1
            degree[b] += 1
    return degree, len(seen)


def compute_degree_distribution(file_list, num_nodes, min_lines=None, max_lines=None):
    """Compute the average degree distribution and edge count statistics.

    If min_lines/max_lines are set, only files whose raw line count (after the
    'source,target' header) falls within that range are included.

    Returns (avg_dist, num_valid, edge_counts) where edge_counts is a list of
    per-graph edge counts for the valid graphs.
    """
    master_counts = Counter()
    num_valid = 0
    edge_counts = []

    for filepath in file_list:
        edges, num_lines = load_graph_edges(filepath)
        if edges is None:
            continue

        if min_lines is not None and num_lines < min_lines:
            continue
        if max_lines is not None and num_lines > max_lines:
            continue

        deg_counts, num_edges = build_degree_sequence(edges)

        master_counts.update(deg_counts.values())
        # Account for isolated nodes
        nodes_with_edges = len(deg_counts)
        master_counts[0] += (num_nodes - nodes_with_edges)
        edge_counts.append(num_edges)
        num_valid += 1

    if num_valid == 0:
        return {}, 0, []

    avg_dist = {
        deg: count / (num_nodes * num_valid)
        for deg, count in master_counts.items()
    }
    return avg_dist, num_valid, edge_counts


def kl_divergence(p_dist, q_dist):
    """Compute KL(P || Q) where P is the true distribution and Q is the generated."""
    all_degrees = sorted(set(p_dist.keys()) | set(q_dist.keys()))
    eps = 1e-10

    p = np.array([p_dist.get(d, 0) for d in all_degrees]) + eps
    q = np.array([q_dist.get(d, 0) for d in all_degrees]) + eps

    p = p / p.sum()
    q = q / q.sum()

    return float(np.sum(p * np.log(p / q)))


if __name__ == "__main__":
    base = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900"
    output_dir = os.path.join(base, "gen_scripts/output")
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "kl_divergence_86_124.txt")
    results = []

    # ===== 86-node graphs =====
    true_86_dir = os.path.join(base, "training_data/86_edge_lists")
    gen_86_dir = os.path.join(base, "generated_graphs/graphs")

    true_86_files = sorted(glob.glob(os.path.join(true_86_dir, "*.txt")))
    gen_86_files = sorted(glob.glob(os.path.join(gen_86_dir, "*.txt")))

    results.append("=" * 50)
    results.append("86-Node Graphs")
    results.append("=" * 50)
    results.append(f"True: {len(true_86_files)} files")
    results.append(f"Generated: {len(gen_86_files)} files")

    true_86_dist, n_true_86, true_86_edges = compute_degree_distribution(true_86_files, num_nodes=86)
    gen_86_dist, n_gen_86, gen_86_edges = compute_degree_distribution(gen_86_files, num_nodes=86)

    results.append(f"Valid true graphs: {n_true_86}")
    if n_true_86 > 0:
        results.append(f"  Edges per graph: mean={np.mean(true_86_edges):.2f}, std={np.std(true_86_edges):.2f}")
    results.append(f"Valid generated graphs: {n_gen_86}")
    if n_gen_86 > 0:
        results.append(f"  Edges per graph: mean={np.mean(gen_86_edges):.2f}, std={np.std(gen_86_edges):.2f}")

    if n_true_86 > 0 and n_gen_86 > 0:
        kl_86 = kl_divergence(true_86_dist, gen_86_dist)
        results.append(f"KL Divergence = {kl_86:.6f}")
    else:
        results.append("Could not compute KL (insufficient valid graphs)")

    # ===== 124-node graphs =====
    true_124_dir = os.path.join(base, "training_data/124_edge_lists")
    gen_124_dir_1 = os.path.join(base, "generated_graphs/124graphs")
    gen_124_dir_2 = os.path.join(base, "generated_graphs/124graphs_2")
    gen_124_dir_3 = os.path.join(base, "generated_graphs/124graphs_3")

    true_124_files = sorted(glob.glob(os.path.join(true_124_dir, "*.txt")))
    gen_124_files = sorted(
        glob.glob(os.path.join(gen_124_dir_1, "*.txt"))
         + glob.glob(os.path.join(gen_124_dir_2, "*.txt"))
         + glob.glob(os.path.join(gen_124_dir_3, "*.txt"))
    )

    results.append("")
    results.append("=" * 50)
    results.append("124-Node Graphs (filtered: integer nodes, 2500-4000 lines)")
    results.append("=" * 50)
    results.append(f"True: {len(true_124_files)} files")
    results.append(f"Generated (before filtering): {len(gen_124_files)} files")

    true_124_dist, n_true_124, true_124_edges = compute_degree_distribution(true_124_files, num_nodes=124)
    gen_124_dist, n_gen_124, gen_124_edges = compute_degree_distribution(
        gen_124_files, num_nodes=124, min_lines=2500, max_lines=4000
    )

    results.append(f"Valid true graphs: {n_true_124}")
    if n_true_124 > 0:
        results.append(f"  Edges per graph: mean={np.mean(true_124_edges):.2f}, std={np.std(true_124_edges):.2f}")
    results.append(f"Valid generated graphs (after filtering): {n_gen_124}")
    if n_gen_124 > 0:
        results.append(f"  Edges per graph: mean={np.mean(gen_124_edges):.2f}, std={np.std(gen_124_edges):.2f}")

    if n_true_124 > 0 and n_gen_124 > 0:
        kl_124 = kl_divergence(true_124_dist, gen_124_dist)
        results.append(f"KL Divergence = {kl_124:.6f}")
    else:
        results.append("Could not compute KL (insufficient valid graphs)")

    # Print and save
    output_text = "\n".join(results)
    print(output_text)
    with open(results_path, "w") as f:
        f.write(output_text + "\n")
    print(f"\nResults saved to: {results_path}")
