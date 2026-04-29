import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import os
import glob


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
    """Compute the average degree distribution across a list of edge list files."""
    master_counts = Counter()
    num_valid = 0

    for filepath in file_list:
        G = load_graph(filepath)
        if G.number_of_nodes() == 0:
            continue
        degrees = [d for _, d in G.degree()]
        master_counts.update(degrees)
        master_counts[0] += (400 - G.number_of_nodes())
        num_valid += 1

    if num_valid == 0:
        return {}, 0

    avg_dist = {
        deg: count / (400 * num_valid)
        for deg, count in master_counts.items()
    }
    return avg_dist, num_valid


def get_gen_bin_files(outputs_dir, bin_name):
    """Get the .txt files from the good/ subdirectory for a generated bin."""
    bin_dir = os.path.join(outputs_dir, bin_name)
    return sorted(glob.glob(os.path.join(bin_dir, "good", "*.txt")))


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
    hcptask_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask"
    labeled_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask_labeled"
    gen_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/outputs"
    output_dir = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/gen_scripts/output"
    os.makedirs(output_dir, exist_ok=True)

    bin_names = [f"bin_{i}" for i in range(7)]

    all_true_files = []
    all_gen_files = []
    all_true_files_no_bin3 = []
    all_gen_files_no_bin3 = []

    # --- Per-bin overlays ---
    for bin_name in bin_names:
        true_files = sorted(glob.glob(os.path.join(labeled_dir, bin_name, "*.txt")))
        gen_files = get_gen_bin_files(gen_dir, bin_name)

        if not true_files or not gen_files:
            print(f"Skipping {bin_name} (true: {len(true_files)}, gen: {len(gen_files)})")
            continue

        all_true_files.extend(true_files)
        all_gen_files.extend(gen_files)
        if bin_name != "bin_3":
            all_true_files_no_bin3.extend(true_files)
            all_gen_files_no_bin3.extend(gen_files)

        print(f"Processing {bin_name} (true: {len(true_files)}, gen: {len(gen_files)})...")
        true_dist, n_true = compute_degree_distribution(true_files)
        gen_dist, n_gen = compute_degree_distribution(gen_files)

        plot_overlay(
            true_dist, gen_dist, n_true, n_gen,
            f"Degree Distribution - {bin_name} (True vs Generated)",
            os.path.join(output_dir, f"degree_dist_overlay_{bin_name}.png"),
        )

    # --- Total overlay: all HCPTask vs all generated ---
    all_hcptask_files = sorted(glob.glob(os.path.join(hcptask_dir, "*.txt")))
    print(f"Processing total (true: {len(all_hcptask_files)}, gen: {len(all_gen_files)})...")

    true_dist_all, n_true_all = compute_degree_distribution(all_hcptask_files)
    gen_dist_all, n_gen_all = compute_degree_distribution(all_gen_files)

    plot_overlay(
        true_dist_all, gen_dist_all, n_true_all, n_gen_all,
        "Degree Distribution - All HCPTask (True vs Generated)",
        os.path.join(output_dir, "degree_dist_overlay_all_hcptask.png"),
    )

    print("Done.")
