import networkx as nx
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


def get_bin_files(outputs_dir, bin_name):
    """Get the appropriate .txt files for a given bin."""
    bin_dir = os.path.join(outputs_dir, bin_name)
    if bin_name == "bin_0":
        # For bin_0, only use files from the good/ subdirectory
        return sorted(glob.glob(os.path.join(bin_dir, "good", "*.txt")))
    else:
        return sorted(glob.glob(os.path.join(bin_dir, "*.txt")))


if __name__ == "__main__":
    outputs_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/outputs"
    output_dir = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/gen_scripts/output"
    os.makedirs(output_dir, exist_ok=True)

    all_files = []
    bin_dirs = sorted(glob.glob(os.path.join(outputs_dir, "bin_*")))

    # --- Per-bin degree distributions ---
    for bin_dir in bin_dirs:
        bin_name = os.path.basename(bin_dir)
        bin_files = get_bin_files(outputs_dir, bin_name)
        if not bin_files:
            print(f"Skipping {bin_name} (no files)")
            continue
        all_files.extend(bin_files)
        print(f"Processing {len(bin_files)} files from {bin_name}...")
        avg_dist, n = compute_degree_distribution(bin_files)
        plot_distribution(
            avg_dist, n,
            f"Average Degree Distribution - Generated {bin_name}",
            os.path.join(output_dir, f"degree_dist_gen_{bin_name}.png"),
        )

    # --- Total distribution across all generated graphs ---
    if all_files:
        print(f"Processing {len(all_files)} total generated files...")
        avg_dist_all, n_all = compute_degree_distribution(all_files)
        plot_distribution(
            avg_dist_all, n_all,
            "Average Degree Distribution - All Generated Graphs",
            os.path.join(output_dir, "degree_dist_gen_all.png"),
        )

    print("Done.")
