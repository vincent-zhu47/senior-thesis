import os
import glob
import xml.etree.ElementTree as ET

INPUT_DIR = "./oasis3_graphmls_scale1"
OUTPUT_DIR = "./124_edge_lists"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# GraphML namespace
ns = {'gml': 'http://graphml.graphdrawing.org/xmlns'}

files = glob.glob(os.path.join(INPUT_DIR, "*.graphml"))
print(f"Found {len(files)} GraphML files. Converting to Edge Lists...")

for file_path in files:
    tree = ET.parse(file_path)
    root = tree.getroot()
    
    # Extract the base filename without the extension
    base_name = os.path.basename(file_path).replace('.graphml', '.txt')
    output_path = os.path.join(OUTPUT_DIR, base_name)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # Add an optional header so the LLM understands the data
        f.write("source,target\n")
        
        # Loop through every edge in the XML and write it as CSV
        for edge in root.findall('.//gml:edge', ns):
            source = edge.get('source')
            target = edge.get('target')
            f.write(f"{source},{target}\n")

print("Done! You can now train on these lightweight text files.")