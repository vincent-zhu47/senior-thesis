import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter
import os
import glob
import numpy as np


def load_graph(filepath):
    """Read a comma-separated edge list (with header) into a NetworkX graph."""
    G = nx.Graph()
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2 and parts[0].isdigit():
                G.add_edge(parts[0], parts[1])
    return G


def compute_degree_distribution(file_list):
    """Compute the average degree distribution across a list of edge list files.

    Returns a dict mapping degree -> average fraction of nodes with that degree.
    """
    master_counts = Counter()
    num_valid = 0

    for filepath in file_list:
        G = load_graph(filepath)
        if G.number_of_nodes() == 0:
            continue
        degrees = [d for _, d in G.degree()]
        master_counts.update(degrees)
        # Account for isolated nodes (assuming 400-node graphs)
        master_counts[0] += (400 - G.number_of_nodes())
        num_valid += 1

    if num_valid == 0:
        return {}, 0

    avg_dist = {
        deg: count / (400 * num_valid)
        for deg, count in master_counts.items()
    }
    return avg_dist, num_valid


def plot_distribution(avg_dist, num_graphs, title, output_path):
    """Bar plot of the average degree distribution."""
    if not avg_dist:
        return
    degrees = sorted(avg_dist.keys())
    probs = [avg_dist[d] for d in degrees]

    plt.figure(figsize=(12, 7))
    plt.bar(degrees, probs)
    plt.title(f"{title} (n={num_graphs} graphs)", fontsize=15)
    plt.xlabel("Degree k", fontsize=12)
    plt.ylabel("Probability", fontsize=12)
    if degrees:
        plt.xticks(range(min(degrees), max(degrees) + 1, 10))
    plt.grid(axis="y", alpha=0.75)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    hcptask_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask"
    labeled_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask_labeled"
    output_dir = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/gen_scripts/output"
    os.makedirs(output_dir, exist_ok=True)

    # --- Overall degree distribution across all HCPTask graphs ---
    all_files = sorted(glob.glob(os.path.join(hcptask_dir, "*.txt")))
    print(f"Processing {len(all_files)} files from HCPTask...")
    avg_dist, n = compute_degree_distribution(all_files)
    plot_distribution(
        avg_dist, n,
        "Average Degree Distribution - All HCPTask Graphs",
        os.path.join(output_dir, "degree_dist_all_hcptask.png"),
    )

    # --- Per-bin degree distributions from HCPTask_labeled ---
    bin_dirs = sorted(glob.glob(os.path.join(labeled_dir, "bin_*")))
    for bin_dir in bin_dirs:
        bin_name = os.path.basename(bin_dir)
        bin_files = sorted(glob.glob(os.path.join(bin_dir, "*.txt")))
        print(f"Processing {len(bin_files)} files from {bin_name}...")
        avg_dist_bin, n_bin = compute_degree_distribution(bin_files)
        plot_distribution(
            avg_dist_bin, n_bin,
            f"Average Degree Distribution - {bin_name}",
            os.path.join(output_dir, f"degree_dist_{bin_name}.png"),
        )

    print("Done.")
