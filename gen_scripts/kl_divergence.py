import networkx as nx
import numpy as np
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


def kl_divergence(p_dist, q_dist):
    """Compute KL(P || Q) where P is the true distribution and Q is the generated.

    Uses the union of all degrees present in either distribution.
    Adds a small epsilon to avoid log(0).
    """
    all_degrees = sorted(set(p_dist.keys()) | set(q_dist.keys()))
    eps = 1e-10

    p = np.array([p_dist.get(d, 0) for d in all_degrees]) + eps
    q = np.array([q_dist.get(d, 0) for d in all_degrees]) + eps

    # Renormalize after adding epsilon
    p = p / p.sum()
    q = q / q.sum()

    return float(np.sum(p * np.log(p / q)))


def get_gen_bin_files(outputs_dir, bin_name):
    """Get the .txt files from the good/ subdirectory for a generated bin."""
    bin_dir = os.path.join(outputs_dir, bin_name)
    return sorted(glob.glob(os.path.join(bin_dir, "good", "*.txt")))


if __name__ == "__main__":
    labeled_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask_labeled"
    hcptask_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/edgelists/HCPTask"
    gen_dir = "/nfs/roberts/project/pi_ql324/el774/thesis/data/outputs"
    output_dir = "/nfs/roberts/project/pi_ql324/vz47/cpsc4900/gen_scripts/output"
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "kl_divergence_results_v2.txt")

    bin_names = [f"bin_{i}" for i in range(7)]
    results = []

    # --- Per-bin KL divergence ---
    results.append("=" * 50)
    results.append("Per-bin KL Divergence (true || generated)")
    results.append("=" * 50)

    all_true_files = []
    all_gen_files = []
    for bin_name in bin_names:
        true_files = sorted(glob.glob(os.path.join(labeled_dir, bin_name, "*.txt")))
        gen_files = get_gen_bin_files(gen_dir, bin_name)

        if not true_files:
            results.append(f"{bin_name}: no true files, skipping")
            continue
        if not gen_files:
            results.append(f"{bin_name}: no generated files, skipping")
            continue

        all_true_files.extend(true_files)
        all_gen_files.extend(gen_files)

        results.append(f"{bin_name} (true: {len(true_files)}, gen: {len(gen_files)})")

        true_dist, _ = compute_degree_distribution(true_files)
        gen_dist, _ = compute_degree_distribution(gen_files)
        kl = kl_divergence(true_dist, gen_dist)
        results.append(f"  KL = {kl:.6f}")

    # --- Total KL divergence: all true (HCPTask) vs all generated ---
    results.append("")
    results.append("=" * 50)
    results.append("Total KL Divergence (all true || all generated)")
    results.append("=" * 50)

    all_hcptask_files = sorted(glob.glob(os.path.join(hcptask_dir, "*.txt")))
    results.append(f"True (HCPTask): {len(all_hcptask_files)} files, "
                   f"Generated: {len(all_gen_files)} files")

    true_dist_all, _ = compute_degree_distribution(all_hcptask_files)
    gen_dist_all, _ = compute_degree_distribution(all_gen_files)
    kl_all = kl_divergence(true_dist_all, gen_dist_all)
    results.append(f"  Total KL = {kl_all:.6f}")

    # Print and save
    output_text = "\n".join(results)
    print(output_text)
    with open(results_path, "w") as f:
        f.write(output_text + "\n")
    print(f"\nResults saved to: {results_path}")
