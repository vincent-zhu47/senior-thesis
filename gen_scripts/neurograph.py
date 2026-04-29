from NeuroGraph.datasets import NeuroGraphDataset

dataset = NeuroGraphDataset(root="data/", name= "HCPGender")
print(dataset.num_classes)
print(dataset.num_features)