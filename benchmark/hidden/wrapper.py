from pathlib import Path
import shutil
import torch
from torch_geometric.data import InMemoryDataset

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "data"

class MyNeuroGraphDataset(InMemoryDataset):
    def __init__(self, root=str(DATA_ROOT), name="task", transform=None, pre_transform=None):
        self.name = name
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(
            self.processed_paths[0],
            map_location="cpu",
            weights_only=False,
        )

    @property
    def raw_file_names(self):
        return [f"{self.name}.pt"]

    @property
    def processed_file_names(self):
        return [f"{self.name}.pt"]

    def download(self):
        pass

    def process(self):
        # raw file is already a collated PyG (data, slices) object
        Path(self.processed_paths[0]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.raw_paths[0], self.processed_paths[0])