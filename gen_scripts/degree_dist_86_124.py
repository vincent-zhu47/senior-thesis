import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import os
import glob


def load_graph_edges(filepath):
    """Read edges from a file, handling optional preamble text before 'source,target'.

    Returns a list of (source, target) tuples with integer node IDs,
    or None if the file doesn't contain valid integer edge data.
    """
    edges = []
    reading = False
    with open(filepath, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped == "source,target":
                reading = True
                continue
            if not reading:
                continue
            parts = stripped.split(",")
            if len(parts) == 2:
                a, b = parts[0].strip(), parts[1].strip()
                if a.isdigit() and b.isdigit():
                    edges.append((a, b))
                else:
                    return None
    return edges if edges else None


def build_degree_sequence(edges):
    """Build a degree dict from edges (undirected, no self-loops). Returns (degree_dict, num_edges)."""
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


def compute_degree_distribution(file_list, num_nodes, min_edges=None, max_edges=None):
    """Compute the average degree distribution."""
    master_counts = Counter()
    num_valid = 0

    for filepath in file_list:
        edges = load_graph_edges(filepath)
        if edges is None:
            continue

        deg_counts, num_edges = build_degree_sequence(edges)

        if min_edges is not None and num_edges < min_edges:
            continue
        if max_edges is not None and num_edges > max_edges:
            continue

        master_counts.update(deg_counts.values())
        nodes_with_edges = len(deg_counts)
        master_counts[0] += (num_nodes - nodes_with_edges)
        num_valid += 1

    if num_valid == 0:
        return {}, 0

    avg_dist = {
        deg: count / (num_nodes * num_valid)
        for deg, count in master_counts.items()
    }
    return avg_dist, num_valid


def plot_overlay(true_dist, gen_dist, n_true, n_gen, title, output_path):
    """Plot true and generated degree distributions overlaid."""
    all_degrees = sorted(set(true_dist.keys()) | set(gen_dist.keys()))
    true_probs = [true_dist.get(d, 0) for d in all_degrees]
    gen_probs = [gen_dist.get(d, 0) for d in all_degrees]

    width = 0.4
    x = np.array(all_degrees)

    plt.figure(figsize=(12, 7))
    plt.bar(x - width / 2, true_probs, width, label=f"True (n={n_true})", alpha=0.8)
    plt.bar(x + width / 2, gen_probs, width, label=f"Generated (n={n_gen})", alpha=0.8)
    plt.title(title, fontsize=15)
    plt.xlabel("Degree k", fontsize=12)
    plt.ylabel("Probability", fontsize=12)
    if all_degrees:
        plt.xticks(range(min(all_degrees), max(all_degrees) + 1, 10))
    plt.legend(fontsize=12)
    plt.grid(axis="y", alpha=0.75)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    base = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900"
    output_dir = os.path.join(base, "gen_scripts/output")
    os.makedirs(output_dir, exist_ok=True)

    # ===== 86-node graphs =====
    true_86_files = sorted(glob.glob(os.path.join(base, "training_data/86_edge_lists/*.txt")))
    gen_86_files = sorted(glob.glob(os.path.join(base, "generated_graphs/graphs/*.txt")))

    print(f"86-node: true={len(true_86_files)}, gen={len(gen_86_files)}")
    true_86_dist, n_true_86 = compute_degree_distribution(true_86_files, num_nodes=86)
    gen_86_dist, n_gen_86 = compute_degree_distribution(gen_86_files, num_nodes=86)

    if n_true_86 > 0 and n_gen_86 > 0:
        plot_overlay(
            true_86_dist, gen_86_dist, n_true_86, n_gen_86,
            "Degree Distribution - 86-Node Graphs (True vs Generated)",
            os.path.join(output_dir, "degree_dist_86_overlay.png"),
        )

    # ===== 124-node graphs =====
    true_124_files = sorted(glob.glob(os.path.join(base, "training_data/124_edge_lists/*.txt")))
    gen_124_files = sorted(
        glob.glob(os.path.join(base, "generated_graphs/124graphs/*.txt"))
        + glob.glob(os.path.join(base, "generated_graphs/124graphs_2/*.txt"))
        + glob.glob(os.path.join(base, "generated_graphs/124graphs_3/*.txt"))
    )

    print(f"124-node: true={len(true_124_files)}, gen={len(gen_124_files)} (before filtering)")
    true_124_dist, n_true_124 = compute_degree_distribution(true_124_files, num_nodes=124)
    gen_124_dist, n_gen_124 = compute_degree_distribution(
        gen_124_files, num_nodes=124, min_edges=2500, max_edges=4000
    )

    print(f"124-node: valid gen={n_gen_124} (after filtering)")
    if n_true_124 > 0 and n_gen_124 > 0:
        plot_overlay(
            true_124_dist, gen_124_dist, n_true_124, n_gen_124,
            "Degree Distribution - 124-Node Graphs (True vs Generated)",
            os.path.join(output_dir, "degree_dist_124_overlay.png"),
        )

    print("Done.")
