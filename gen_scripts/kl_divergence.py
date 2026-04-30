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


def compute_edge_stats(file_list):
    """Return (mean, std) of edge counts across a list of graph files."""
    counts = []
    for filepath in file_list:
        G = load_graph(filepath)
        if G.number_of_nodes() == 0:
            continue
        counts.append(G.number_of_edges())
    if not counts:
        return float("nan"), float("nan")
    return float(np.mean(counts)), float(np.std(counts))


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


def count_gen_bin_total(outputs_dir, bin_name):
    """Count all generated .txt files across good/, bad/, and flagged/ for a bin."""
    bin_dir = os.path.join(outputs_dir, bin_name)
    total = 0
    for subdir in ("good", "bad", "flagged"):
        total += len(glob.glob(os.path.join(bin_dir, subdir, "*.txt")))
    return total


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

        total_gen = count_gen_bin_total(gen_dir, bin_name)
        results.append(
            f"{bin_name} (true: {len(true_files)}, "
            f"gen: {len(gen_files)} good / {total_gen} total)"
        )

        true_dist, _ = compute_degree_distribution(true_files)
        gen_dist, _ = compute_degree_distribution(gen_files)
        kl = kl_divergence(true_dist, gen_dist)
        results.append(f"  KL = {kl:.6f}")

        true_mean, true_std = compute_edge_stats(true_files)
        gen_mean, gen_std = compute_edge_stats(gen_files)
        results.append(f"  True edges:  mean={true_mean:.2f}, std={true_std:.2f}")
        results.append(f"  Gen edges:   mean={gen_mean:.2f}, std={gen_std:.2f}")

    # --- Total KL divergence: all true (HCPTask) vs all generated ---
    results.append("")
    results.append("=" * 50)
    results.append("Total KL Divergence (all true || all generated)")
    results.append("=" * 50)

    all_hcptask_files = sorted(glob.glob(os.path.join(hcptask_dir, "*.txt")))
    total_gen_all = sum(count_gen_bin_total(gen_dir, b) for b in bin_names)
    results.append(
        f"True (HCPTask): {len(all_hcptask_files)} files, "
        f"Generated: {len(all_gen_files)} good / {total_gen_all} total"
    )

    true_dist_all, _ = compute_degree_distribution(all_hcptask_files)
    gen_dist_all, _ = compute_degree_distribution(all_gen_files)
    kl_all = kl_divergence(true_dist_all, gen_dist_all)
    results.append(f"  Total KL = {kl_all:.6f}")

    true_mean_all, true_std_all = compute_edge_stats(all_hcptask_files)
    gen_mean_all, gen_std_all = compute_edge_stats(all_gen_files)
    results.append(f"  True edges:  mean={true_mean_all:.2f}, std={true_std_all:.2f}")
    results.append(f"  Gen edges:   mean={gen_mean_all:.2f}, std={gen_std_all:.2f}")

    # Print and save
    output_text = "\n".join(results)
    print(output_text)
    with open(results_path, "w") as f:
        f.write(output_text + "\n")
    print(f"\nResults saved to: {results_path}")
