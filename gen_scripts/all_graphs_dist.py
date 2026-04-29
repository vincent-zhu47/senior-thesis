import networkx as nx
import matplotlib.pyplot as plt
from collections import Counter
import os
import glob

# ==========================================
# 1. Safely Load a Single Graph
# ==========================================
def load_graph_from_file(filepath):
    """Safely reads a comma-separated edge list from a single text file."""
    G = nx.Graph()
    line_count = 0
    
    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line_count += 1
            # Clean whitespace and split by comma
            parts = line.strip().split(",")
            
            # Only accept cleanly formatted 2-node edge lists
            if len(parts) == 2 and parts[0].isdigit():
                node_a, node_b = parts[0].strip(), parts[1].strip()
                if node_a and node_b:
                    G.add_edge(node_a, node_b)
    
    return G

    return nx.Graph()

# ==========================================
# 2. Process the Entire Directory
# ==========================================
def analyze_graph_folders(folder_paths):
    """Loops through all text files in the given folders and aggregates the degrees."""
    # Find all .txt files across all target directories
    file_list = []
    for folder_path in folder_paths:
        search_pattern = os.path.join(folder_path, "*.txt")
        file_list.extend(glob.glob(search_pattern))

    total_files = len(file_list)
    if total_files == 0:
        print(f"❌ No .txt files found in the given folders!")
        return None, 0

    print(f"🔍 Found {total_files} graph files across {len(folder_paths)} folders. Processing...")
    
    # This will hold the total sum of all degrees across all graphs
    master_degree_counts = Counter()
    master_degree_counts[0] = 0
    valid_graphs_processed = 0

    for filepath in file_list:
        G = load_graph_from_file(filepath)
        
        # Only process files that actually contained valid graph data
        if G.number_of_nodes() > 0:
            # Extract the degrees for this specific graph and add them to the master total
            degree_sequence = [degree for node, degree in G.degree()]
            master_degree_counts.update(degree_sequence)
            master_degree_counts[0] += (124 - G.number_of_nodes())
            valid_graphs_processed += 1

    print(f"✅ Successfully extracted data from {valid_graphs_processed} valid graphs.")
    
    # Calculate the average (Total nodes with degree k / Number of graphs)
    average_degree_counts = {
        degree: total_count / (86*valid_graphs_processed)
        for degree, total_count in master_degree_counts.items()
    }
    
    return average_degree_counts, valid_graphs_processed

# ==========================================
# 3. Plot the Master Master Distribution
# ==========================================
def plot_average_distribution(avg_counts, num_graphs, output_filename="original_distribution_124.png"):
    """Plots the aggregated average degree distribution."""
    if not avg_counts:
        return

    # Sort the degrees on the X-axis
    degrees = sorted(avg_counts.keys())
    counts = [avg_counts[d] for d in degrees]

    plt.figure(figsize=(12, 7))
    plt.bar(degrees, counts)
    
    plt.title(f"Average Degree Distribution across {num_graphs} Graphs", fontsize=15)
    plt.xlabel("Degree $k$ (Number of Connections)", fontsize=12)
    plt.ylabel("Probability Mass", fontsize=12)
    
    # Keep the X-axis as clean whole numbers
    if len(degrees) > 0:
        plt.xticks(range(min(degrees), max(degrees) + 1, 10))
    
    plt.grid(axis='y', alpha=0.75)
    
    plt.savefig(output_filename)
    print(f"📊 Saved master chart to: {output_filename}")

# ==========================================
# 4. Execute the Pipeline
# ==========================================
if __name__ == "__main__":
    folder_names = ["training_data/124_edge_lists"]

    avg_distribution, processed_count = analyze_graph_folders(folder_names)
    
    if processed_count > 0:
        plot_average_distribution(avg_distribution, processed_count)