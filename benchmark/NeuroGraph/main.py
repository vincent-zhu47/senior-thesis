from pathlib import Path
import time
import shutil
import argparse
import csv
from datetime import datetime

import torch
from torch.optim import Adam
import numpy as np
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import dense_to_sparse, to_dense_adj

from utils import *

# -----------------------------------------------------------------------------
# Path setup
# main.py is in: benchmark/NeuroGraph/
# data/ is in: benchmark/data/
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = SCRIPT_DIR.parent

# -----------------------------------------------------------------------------
# Arguments
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="task")
parser.add_argument("--runs", type=int, default=1)
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--model", type=str, default="GCNConv")
parser.add_argument("--hidden", type=int, default=32)
parser.add_argument("--hidden_mlp", type=int, default=64)
parser.add_argument("--num_layers", type=int, default=3)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--echo_epoch", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--early_stopping", type=int, default=50)
parser.add_argument("--lr", type=float, default=1e-5)
parser.add_argument("--weight_decay", type=float, default=0.0005)
parser.add_argument("--dropout", type=float, default=0.5)

# old-wrapper behavior, now inlined
parser.add_argument("--threshold_pct", type=float, default=5.0)
parser.add_argument("--regression", action="store_true")
parser.add_argument("--refresh_processed", action="store_true")

# augmentation split behavior
parser.add_argument(
    "--synthetic_train_only",
    action="store_true",
    help=(
        "Train on mixed data: real training graphs plus synthetic graphs. "
        "Validation and test sets are real-only."
    ),
)

parser.add_argument(
    "--train_synthetic_only",
    action="store_true",
    help=(
        "Train on synthetic graphs only. "
        "Validation and test sets are real-only."
    ),
)

parser.add_argument(
    "--real_train_synthetic_test",
    action="store_true",
    help=(
        "Train on real graphs only (from --dataset .pt file, source_id==0). "
        "Validation uses a held-out real split. "
        "Test uses external synthetic graphs from --synthetic_data_dir."
    ),
)

parser.add_argument(
    "--synthetic_data_dir",
    type=str,
    default=None,
    help=(
        "Path to synthetic data directory for --real_train_synthetic_test or "
        "--fixed_split mode. "
        "Expected layout: bin_0/good/*.txt, bin_1/good/*.txt, ..."
    ),
)

parser.add_argument(
    "--val_dataset",
    type=str,
    default=None,
    help="Name of .pt file (no extension) to use as the fixed validation set.",
)

parser.add_argument(
    "--fixed_split",
    action="store_true",
    help=(
        "Use pre-defined datasets for each split: "
        "--dataset for training, --val_dataset for validation, "
        "--synthetic_data_dir for testing."
    ),
)

parser.add_argument(
    "--synth_train_real_val_synth_test",
    action="store_true",
    help=(
        "Train on 80%% of external synthetic graphs, validate on --val_dataset "
        "(real), test on the held-out 20%% of external synthetic graphs. "
        "Requires --val_dataset and --synthetic_data_dir."
    ),
)

args = parser.parse_args()

if args.synthetic_train_only and args.train_synthetic_only:
    raise ValueError(
        "Use only one of --synthetic_train_only or --train_synthetic_only."
    )

# -----------------------------------------------------------------------------
# Project folders
# -----------------------------------------------------------------------------
PARAMS_DIR = BENCHMARK_DIR / "base_params"
RESULTS_DIR = BENCHMARK_DIR / "results"
DATA_ROOT = BENCHMARK_DIR / "data"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"

PARAMS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

RESULTS_CSV = RESULTS_DIR / "results_new.csv"
SUMMARY_TXT = RESULTS_DIR / f"summary_{args.dataset}_{args.model}_{RUN_ID}.txt"

CSV_FIELDS = [
    "run_id",
    "timestamp",
    "phase",
    "dataset",
    "model",
    "run_index",
    "seed",
    "epoch",
    "loss",
    "val_acc",
    "test_acc",
    "best_val_acc",
    "final_test_acc",
    "mean_test_acc",
    "std_test_acc",
    "epochs",
    "batch_size",
    "lr",
    "weight_decay",
    "dropout",
    "hidden",
    "hidden_mlp",
    "num_layers",
    "threshold_pct",
    "regression",
    "synthetic_train_only",
    "train_synthetic_only",
    "real_train_synthetic_test",
    "fixed_split",
    "synth_train_real_val_synth_test",
    "total_graphs",
    "real_graphs",
    "synthetic_graphs",
    "train_graphs",
    "train_real_graphs",
    "train_synthetic_graphs",
    "unused_real_train_graphs",
    "val_graphs",
    "test_graphs",
    "elapsed_seconds",
    "checkpoint_path",
]


def append_result_row(row):
    write_header = not RESULTS_CSV.exists()
    full_row = {field: row.get(field, "") for field in CSV_FIELDS}

    with open(RESULTS_CSV, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(full_row)


def save_summary_text(lines):
    with open(SUMMARY_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


class LoadedDataset(InMemoryDataset):
    """
    Direct loader for a raw .pt file.

    Supported raw formats:
    1. A collated PyG tuple: (data, slices)
    2. A list of PyG Data objects
    3. A single PyG Data object
    """
    def __init__(self, pt_path: Path):
        self.pt_path = Path(pt_path)

        if not self.pt_path.exists():
            available = sorted(p.name for p in self.pt_path.parent.glob("*.pt"))
            available_str = ", ".join(available) if available else "(no .pt files found)"
            raise FileNotFoundError(
                f"Could not find dataset file: {self.pt_path}\n"
                f"Available .pt files in {self.pt_path.parent}: {available_str}"
            )

        print(f"[LoadedDataset] loading raw file: {self.pt_path}")
        obj = torch.load(self.pt_path, map_location="cpu", weights_only=False)
        print(f"[LoadedDataset] raw object type: {type(obj)}")

        super().__init__(root=".")

        if isinstance(obj, tuple) and len(obj) == 2:
            data, slices = obj
            print("[LoadedDataset] using collated (data, slices) format")
        elif isinstance(obj, list):
            data, slices = self.collate(obj)
            print(f"[LoadedDataset] collated list of {len(obj)} Data objects")
        else:
            data, slices = self.collate([obj])
            print("[LoadedDataset] collated single Data object")

        self.data, self.slices = data, slices


class InlineConnectomeDataset(InMemoryDataset):
    """
    Old my_dataset.py logic, but inlined here so main.py is self-contained.
    Preserves source_id when provided:
      source_id = 0 for real
      source_id = 1 for synthetic
    """
    def __init__(
        self,
        root,
        adj_mats,
        labels,
        source_ids=None,
        threshold_pct=5.0,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        regression=False,
    ):
        self.adj_mats = adj_mats
        self.labels = labels
        self.source_ids = source_ids
        self.threshold_pct = threshold_pct
        self.regression = regression
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def download(self):
        pass

    def process(self):
        data_list = []

        if self.source_ids is None:
            source_ids = [0] * len(self.labels)
        else:
            source_ids = self.source_ids

        if len(source_ids) != len(self.labels):
            raise ValueError(
                f"source_ids length {len(source_ids)} does not match labels length {len(self.labels)}"
            )

        for A, y, source_id in zip(self.adj_mats, self.labels, source_ids):
            A = torch.as_tensor(A, dtype=torch.float32).clone()
            A.fill_diagonal_(0)

            vals = A[A > 0]
            if vals.numel() > 0:
                cutoff = torch.quantile(vals, 1 - self.threshold_pct / 100.0)
                A = torch.where(A >= cutoff, A, torch.zeros_like(A))

            edge_index, _ = dense_to_sparse((A > 0).float())
            x = A

            if self.regression:
                y_tensor = torch.tensor([float(y)], dtype=torch.float32)
            else:
                y_tensor = torch.tensor([int(y)], dtype=torch.long)

            data = Data(x=x, edge_index=edge_index, y=y_tensor)
            data.source_id = torch.tensor([int(source_id)], dtype=torch.long)

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


def y_to_scalar(y):
    if isinstance(y, torch.Tensor):
        if y.numel() == 1:
            return y.item()
        raise ValueError(f"Expected scalar label, got tensor with shape {tuple(y.shape)}")
    return y


def get_source_id(data):
    """
    source_id convention:
      0 = real
      1 = synthetic

    If source_id is missing, treat graph as real for compatibility with real-only datasets.
    """
    if hasattr(data, "source_id"):
        source_id = data.source_id
        if isinstance(source_id, torch.Tensor):
            return int(source_id.view(-1)[0].item())
        return int(source_id)

    return 0


def data_to_dense_adj_matrix(data):
    """
    Prefer an already-square x. Otherwise rebuild adjacency from edge_index.
    """
    if getattr(data, "x", None) is not None:
        x = data.x
        if x.dim() == 2 and x.size(0) == x.size(1):
            return x.detach().cpu().to(torch.float32)

    if getattr(data, "edge_index", None) is None:
        raise ValueError("Data object has neither square x nor edge_index.")

    edge_attr = getattr(data, "edge_attr", None)
    if edge_attr is not None:
        edge_attr = edge_attr.detach().cpu().to(torch.float32)

    num_nodes = int(data.num_nodes)
    A = to_dense_adj(
        data.edge_index.detach().cpu(),
        edge_attr=edge_attr,
        max_num_nodes=num_nodes,
    ).squeeze(0).to(torch.float32)

    return A


def build_dataset_via_inline_old_wrapper(dataset_name: str):
    raw_pt_path = RAW_DIR / f"{dataset_name}.pt"
    raw_dataset = LoadedDataset(raw_pt_path)

    adj_mats = []
    labels = []
    source_ids = []

    for i in range(len(raw_dataset)):
        d = raw_dataset[i]
        A = data_to_dense_adj_matrix(d)
        y = y_to_scalar(d.y)
        source_id = get_source_id(d)

        adj_mats.append(A)
        labels.append(y)
        source_ids.append(source_id)

    wrapped_root = PROCESSED_DIR / f"{dataset_name}_inline_oldwrapper_thr{args.threshold_pct}"

    if args.refresh_processed and wrapped_root.exists():
        print(f"[main] removing cached processed dataset: {wrapped_root}")
        shutil.rmtree(wrapped_root)

    dataset = InlineConnectomeDataset(
        root=str(wrapped_root),
        adj_mats=adj_mats,
        labels=labels,
        source_ids=source_ids,
        threshold_pct=args.threshold_pct,
        regression=args.regression,
    )

    return dataset, source_ids


_SYNTHETIC_BIN_TO_Y = {
    "bin_0": 0, "bin_1": 1, "bin_2": 2, "bin_3": 3,
    "bin_4": 4, "bin_5": 5, "bin_6": 6,
}


def _edgelist_txt_to_adj(filepath: Path, num_nodes: int = 400) -> torch.Tensor:
    """Parse a CSV-format edge list (source,target, 1-based) into a symmetric adj matrix."""
    import csv as _csv
    A = torch.zeros(num_nodes, num_nodes, dtype=torch.float32)
    with open(filepath, newline="") as f:
        reader = _csv.reader(f)
        next(reader, None)  # skip header row
        for row in reader:
            if len(row) < 2:
                continue
            try:
                u = int(row[0].strip()) - 1
                v = int(row[1].strip()) - 1
            except ValueError:
                continue
            if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
                A[u, v] = 1.0
                A[v, u] = 1.0
    return A


def load_synthetic_edgelist_dataset(synthetic_dir: Path) -> tuple:
    """
    Load synthetic graphs from bin_X/good/*.txt under synthetic_dir.
    Label = bin number (0-6). source_id = 1 (synthetic).
    Returns (InlineConnectomeDataset, source_ids list).
    """
    synthetic_dir = Path(synthetic_dir)
    adj_mats, labels, source_ids = [], [], []
    num_nodes = 400

    for bin_name, y in sorted(_SYNTHETIC_BIN_TO_Y.items()):
        good_dir = synthetic_dir / bin_name / "good"
        if not good_dir.exists():
            print(f"[load_synthetic] skipping {good_dir} (not found)")
            continue
        txt_files = sorted(good_dir.glob("*.txt"))
        print(f"[load_synthetic] {bin_name}/good: {len(txt_files)} graphs (label={y})")
        for txt_path in txt_files:
            adj_mats.append(_edgelist_txt_to_adj(txt_path, num_nodes))
            labels.append(y)
            source_ids.append(1)

    print(f"[load_synthetic] total synthetic graphs loaded: {len(labels)}")

    synthetic_root = PROCESSED_DIR / f"synthetic_outputs_thr{args.threshold_pct}"
    if args.refresh_processed and synthetic_root.exists():
        print(f"[main] removing cached synthetic dataset: {synthetic_root}")
        shutil.rmtree(synthetic_root)

    dataset = InlineConnectomeDataset(
        root=str(synthetic_root),
        adj_mats=adj_mats,
        labels=labels,
        source_ids=source_ids,
        threshold_pct=args.threshold_pct,
        regression=args.regression,
    )
    return dataset, source_ids


def make_standard_split(dataset, labels):
    all_indices = list(range(len(labels)))

    train_tmp_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.2,
        stratify=labels,
        random_state=args.seed,
        shuffle=True,
    )

    train_tmp_labels = [labels[i] for i in train_tmp_indices]

    train_indices, val_indices = train_test_split(
        train_tmp_indices,
        test_size=0.125,
        stratify=train_tmp_labels,
        random_state=args.seed,
        shuffle=True,
    )

    train_dataset = dataset[train_indices]
    val_dataset = dataset[val_indices]
    test_dataset = dataset[test_indices]

    split_info = {
        "real_indices": all_indices,
        "synthetic_indices": [],
        "real_train_indices": train_indices,
        "synthetic_train_indices": [],
        "unused_real_train_indices": [],
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_real_graphs": len(train_dataset),
        "train_synthetic_graphs": 0,
        "unused_real_train_graphs": 0,
    }

    return train_dataset, val_dataset, test_dataset, split_info


def make_synthetic_train_only_split(dataset, labels, source_ids):
    """
    Augmentation setting:
      train = real train + all synthetic
      val = real only
      test = real only
    """
    if len(source_ids) != len(dataset):
        raise ValueError(
            f"source_ids length {len(source_ids)} does not match dataset length {len(dataset)}"
        )

    real_indices = [i for i, source_id in enumerate(source_ids) if source_id == 0]
    synthetic_indices = [i for i, source_id in enumerate(source_ids) if source_id == 1]

    print(f"Real graphs:      {len(real_indices)}")
    print(f"Synthetic graphs: {len(synthetic_indices)}")

    if len(real_indices) == 0:
        raise ValueError("No real graphs found. Validation/test must come from real graphs.")

    if len(synthetic_indices) == 0:
        print("[warning] synthetic_train_only=True, but no synthetic graphs were found.")

    real_labels = [labels[i] for i in real_indices]

    real_train_tmp, test_indices = train_test_split(
        real_indices,
        test_size=0.2,
        stratify=real_labels,
        random_state=args.seed,
        shuffle=True,
    )

    real_train_tmp_labels = [labels[i] for i in real_train_tmp]

    real_train_indices, val_indices = train_test_split(
        real_train_tmp,
        test_size=0.125,
        stratify=real_train_tmp_labels,
        random_state=args.seed,
        shuffle=True,
    )

    train_indices = list(real_train_indices) + list(synthetic_indices)

    rng = np.random.default_rng(args.seed)
    train_indices = np.array(train_indices, dtype=int)
    rng.shuffle(train_indices)
    train_indices = train_indices.tolist()

    if not all(source_ids[i] == 0 for i in val_indices):
        raise RuntimeError("Synthetic graph found in validation set.")

    if not all(source_ids[i] == 0 for i in test_indices):
        raise RuntimeError("Synthetic graph found in test set.")

    train_dataset = dataset[train_indices]
    val_dataset = dataset[val_indices]
    test_dataset = dataset[test_indices]

    split_info = {
        "real_indices": real_indices,
        "synthetic_indices": synthetic_indices,
        "real_train_indices": real_train_indices,
        "synthetic_train_indices": synthetic_indices,
        "unused_real_train_indices": [],
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_real_graphs": len(real_train_indices),
        "train_synthetic_graphs": len(synthetic_indices),
        "unused_real_train_graphs": 0,
    }

    return train_dataset, val_dataset, test_dataset, split_info


def make_synthetic_only_train_real_val_test_split(dataset, labels, source_ids):
    """
    Synthetic-only setting:
      train = synthetic only
      val = real only
      test = real only

    Real training split is computed only to make val/test comparable to the
    real-only and augmentation settings, but real train graphs are not used.
    """
    if len(source_ids) != len(dataset):
        raise ValueError(
            f"source_ids length {len(source_ids)} does not match dataset length {len(dataset)}"
        )

    real_indices = [i for i, source_id in enumerate(source_ids) if source_id == 0]
    synthetic_indices = [i for i, source_id in enumerate(source_ids) if source_id == 1]

    print(f"Real graphs:      {len(real_indices)}")
    print(f"Synthetic graphs: {len(synthetic_indices)}")

    if len(real_indices) == 0:
        raise ValueError("No real graphs found. Validation/test must come from real graphs.")

    if len(synthetic_indices) == 0:
        raise ValueError("No synthetic graphs found. Cannot train synthetic-only.")

    real_labels = [labels[i] for i in real_indices]

    real_train_tmp, test_indices = train_test_split(
        real_indices,
        test_size=0.2,
        stratify=real_labels,
        random_state=args.seed,
        shuffle=True,
    )

    real_train_tmp_labels = [labels[i] for i in real_train_tmp]

    unused_real_train_indices, val_indices = train_test_split(
        real_train_tmp,
        test_size=0.125,
        stratify=real_train_tmp_labels,
        random_state=args.seed,
        shuffle=True,
    )

    train_indices = list(synthetic_indices)

    rng = np.random.default_rng(args.seed)
    train_indices = np.array(train_indices, dtype=int)
    rng.shuffle(train_indices)
    train_indices = train_indices.tolist()

    if not all(source_ids[i] == 1 for i in train_indices):
        raise RuntimeError("Real graph found in synthetic-only training set.")

    if not all(source_ids[i] == 0 for i in val_indices):
        raise RuntimeError("Synthetic graph found in validation set.")

    if not all(source_ids[i] == 0 for i in test_indices):
        raise RuntimeError("Synthetic graph found in test set.")

    train_dataset = dataset[train_indices]
    val_dataset = dataset[val_indices]
    test_dataset = dataset[test_indices]

    split_info = {
        "real_indices": real_indices,
        "synthetic_indices": synthetic_indices,
        "real_train_indices": [],
        "synthetic_train_indices": synthetic_indices,
        "unused_real_train_indices": unused_real_train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_real_graphs": 0,
        "train_synthetic_graphs": len(synthetic_indices),
        "unused_real_train_graphs": len(unused_real_train_indices),
    }

    return train_dataset, val_dataset, test_dataset, split_info


def make_real_train_synthetic_test_split(real_dataset, real_labels, real_source_ids, synthetic_dataset):
    """
    Train on real graphs only; validate on held-out real; test on all synthetic.
    Real split: 80% train / 20% val (stratified by label).
    """
    real_indices = [i for i, s in enumerate(real_source_ids) if s == 0]

    if len(real_indices) == 0:
        raise ValueError("No real graphs found (source_id == 0). Cannot build real training split.")

    real_labels_filtered = [real_labels[i] for i in real_indices]

    real_train_indices, real_val_indices = train_test_split(
        real_indices,
        test_size=0.2,
        stratify=real_labels_filtered,
        random_state=args.seed,
        shuffle=True,
    )

    train_dataset = real_dataset[real_train_indices]
    val_dataset = real_dataset[real_val_indices]
    test_dataset = synthetic_dataset[list(range(len(synthetic_dataset)))]

    split_info = {
        "real_indices": real_indices,
        "synthetic_indices": list(range(len(synthetic_dataset))),
        "real_train_indices": real_train_indices,
        "synthetic_train_indices": [],
        "unused_real_train_indices": [],
        "val_indices": real_val_indices,
        "test_indices": list(range(len(synthetic_dataset))),
        "train_real_graphs": len(real_train_indices),
        "train_synthetic_graphs": 0,
        "unused_real_train_graphs": 0,
    }

    return train_dataset, val_dataset, test_dataset, split_info


def make_synth_train_real_val_synth_test_split(val_dataset, synthetic_dataset):
    """
    Train on 80% of external synthetic graphs (stratified by label).
    Validate on all of val_dataset (real graphs).
    Test on the held-out 20% of external synthetic graphs.
    """
    synth_all_indices = list(range(len(synthetic_dataset)))
    synth_labels = [synthetic_dataset[i].y.item() for i in synth_all_indices]

    synth_train_indices, synth_test_indices = train_test_split(
        synth_all_indices,
        test_size=0.2,
        stratify=synth_labels,
        random_state=args.seed,
        shuffle=True,
    )

    val_indices = list(range(len(val_dataset)))

    split_info = {
        "real_indices": val_indices,
        "synthetic_indices": synth_all_indices,
        "real_train_indices": [],
        "synthetic_train_indices": synth_train_indices,
        "unused_real_train_indices": [],
        "val_indices": val_indices,
        "test_indices": synth_test_indices,
        "train_real_graphs": 0,
        "train_synthetic_graphs": len(synth_train_indices),
        "unused_real_train_graphs": 0,
    }

    return (
        synthetic_dataset[synth_train_indices],
        val_dataset[val_indices],
        synthetic_dataset[synth_test_indices],
        split_info,
    )


def make_fixed_split(train_dataset, val_dataset, synthetic_dataset):
    """
    Use three pre-defined datasets directly:
      train = all of train_dataset (e.g. mixed_final.pt)
      val   = all of val_dataset   (e.g. task.pt)
      test  = all of synthetic_dataset (external outputs dir)
    No splitting is performed.
    """
    train_indices = list(range(len(train_dataset)))
    val_indices = list(range(len(val_dataset)))
    test_indices = list(range(len(synthetic_dataset)))

    split_info = {
        "real_indices": train_indices,
        "synthetic_indices": test_indices,
        "real_train_indices": train_indices,
        "synthetic_train_indices": [],
        "unused_real_train_indices": [],
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_real_graphs": len(train_indices),
        "train_synthetic_graphs": 0,
        "unused_real_train_graphs": 0,
    }

    return (
        train_dataset[train_indices],
        val_dataset[val_indices],
        synthetic_dataset[test_indices],
        split_info,
    )


fix_seed(args.seed)

print(f"SCRIPT_DIR: {SCRIPT_DIR}")
print(f"BENCHMARK_DIR: {BENCHMARK_DIR}")
print(f"DATA_ROOT: {DATA_ROOT}")
print(f"RAW_DIR: {RAW_DIR}")
print(f"PROCESSED_DIR: {PROCESSED_DIR}")
print(f"RESULTS_DIR: {RESULTS_DIR}")
print(f"RESULTS_CSV: {RESULTS_CSV}")
print(f"SUMMARY_TXT: {SUMMARY_TXT}")
print(f"RUN_ID: {RUN_ID}")
print(f"Using dataset: {args.dataset}")
print(f"synthetic_train_only: {args.synthetic_train_only}")
print(f"train_synthetic_only: {args.train_synthetic_only}")
print(f"real_train_synthetic_test: {args.real_train_synthetic_test}")
print(f"fixed_split: {args.fixed_split}")
print(f"synth_train_real_val_synth_test: {args.synth_train_real_val_synth_test}")
print(f"val_dataset: {args.val_dataset}")

dataset, source_ids = build_dataset_via_inline_old_wrapper(args.dataset)

print("num_classes:", dataset.num_classes)
print("len(dataset):", len(dataset))
print("dataset loaded successfully!", args.dataset)

labels = [d.y.item() for d in dataset]

total_real_graphs = sum(1 for s in source_ids if s == 0)
total_synthetic_graphs = sum(1 for s in source_ids if s == 1)

if args.fixed_split:
    if not args.val_dataset:
        raise ValueError("--fixed_split requires --val_dataset.")
    if not args.synthetic_data_dir:
        raise ValueError("--fixed_split requires --synthetic_data_dir.")
    val_dataset_loaded, _ = build_dataset_via_inline_old_wrapper(args.val_dataset)
    print(f"val_dataset loaded: {args.val_dataset} ({len(val_dataset_loaded)} graphs)")
    synthetic_dataset, _ = load_synthetic_edgelist_dataset(Path(args.synthetic_data_dir))
    train_dataset, val_dataset, test_dataset, split_info = make_fixed_split(
        train_dataset=dataset,
        val_dataset=val_dataset_loaded,
        synthetic_dataset=synthetic_dataset,
    )
elif args.synth_train_real_val_synth_test:
    if not args.val_dataset:
        raise ValueError("--synth_train_real_val_synth_test requires --val_dataset.")
    if not args.synthetic_data_dir:
        raise ValueError("--synth_train_real_val_synth_test requires --synthetic_data_dir.")
    val_dataset_loaded, _ = build_dataset_via_inline_old_wrapper(args.val_dataset)
    print(f"val_dataset loaded: {args.val_dataset} ({len(val_dataset_loaded)} graphs)")
    synthetic_dataset, _ = load_synthetic_edgelist_dataset(Path(args.synthetic_data_dir))
    train_dataset, val_dataset, test_dataset, split_info = make_synth_train_real_val_synth_test_split(
        val_dataset=val_dataset_loaded,
        synthetic_dataset=synthetic_dataset,
    )
elif args.real_train_synthetic_test:
    if not args.synthetic_data_dir:
        raise ValueError("--real_train_synthetic_test requires --synthetic_data_dir.")
    synthetic_dataset, _ = load_synthetic_edgelist_dataset(Path(args.synthetic_data_dir))
    train_dataset, val_dataset, test_dataset, split_info = make_real_train_synthetic_test_split(
        real_dataset=dataset,
        real_labels=labels,
        real_source_ids=source_ids,
        synthetic_dataset=synthetic_dataset,
    )
elif args.train_synthetic_only:
    train_dataset, val_dataset, test_dataset, split_info = make_synthetic_only_train_real_val_test_split(
        dataset=dataset,
        labels=labels,
        source_ids=source_ids,
    )
elif args.synthetic_train_only:
    train_dataset, val_dataset, test_dataset, split_info = make_synthetic_train_only_split(
        dataset=dataset,
        labels=labels,
        source_ids=source_ids,
    )
else:
    train_dataset, val_dataset, test_dataset, split_info = make_standard_split(
        dataset=dataset,
        labels=labels,
    )

print(
    "dataset {} loaded with train {} val {} test {} splits".format(
        args.dataset, len(train_dataset), len(val_dataset), len(test_dataset)
    )
)

print(f"Total real graphs:        {total_real_graphs}")
print(f"Total synthetic graphs:   {total_synthetic_graphs}")
print(f"Train real graphs:        {split_info['train_real_graphs']}")
print(f"Train synthetic graphs:   {split_info['train_synthetic_graphs']}")
print(f"Unused real train graphs: {split_info['unused_real_train_graphs']}")
print(f"Validation graphs:        {len(val_dataset)}")
print(f"Test graphs:              {len(test_dataset)}")

train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, args.batch_size, shuffle=False)

args.num_features = dataset.num_features
args.num_classes = dataset.num_classes

criterion = torch.nn.CrossEntropyLoss()


def train(train_loader):
    model.train()
    total_loss = 0.0

    for data in train_loader:
        data = data.to(args.device)
        out = model(data)
        loss = criterion(out, data.y)

        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / len(train_loader.dataset)


@torch.no_grad()
def test(loader):
    model.eval()
    correct = 0

    for data in loader:
        data = data.to(args.device)
        out = model(data)
        pred = out.argmax(dim=1)
        correct += int((pred == data.y).sum())

    return correct / len(loader.dataset)


val_acc_history = []
test_acc_history = []
seeds = [args.seed + i for i in range(args.runs)]

overall_start = time.time()

for index in range(args.runs):
    start = time.time()
    run_seed = seeds[index]
    fix_seed(run_seed)

    ckpt_path = PARAMS_DIR / f"{args.dataset}_{args.model}_seed{run_seed}_{RUN_ID}_best.pkl"

    gnn = eval(args.model)
    model = ResidualGNNs(
        args,
        train_dataset,
        args.hidden,
        args.hidden_mlp,
        args.num_layers,
        gnn,
    ).to(args.device)

    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters is: {total_params}")

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = -1.0

    for epoch in range(args.epochs):
        loss = train(train_loader)
        val_acc = test(val_loader)
        test_acc = test(test_loader)

        print(
            "run: {}, epoch: {}, loss: {}, val_acc:{}, test_acc:{}".format(
                index,
                epoch,
                np.round(loss, 6),
                np.round(val_acc, 4),
                np.round(test_acc, 4),
            )
        )

        val_acc_history.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

        append_result_row(
            {
                "run_id": RUN_ID,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "phase": "epoch",
                "dataset": args.dataset,
                "model": args.model,
                "run_index": index,
                "seed": run_seed,
                "epoch": epoch,
                "loss": float(loss),
                "val_acc": float(val_acc),
                "test_acc": float(test_acc),
                "best_val_acc": float(best_val_acc),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "dropout": args.dropout,
                "hidden": args.hidden,
                "hidden_mlp": args.hidden_mlp,
                "num_layers": args.num_layers,
                "threshold_pct": args.threshold_pct,
                "regression": args.regression,
                "synthetic_train_only": args.synthetic_train_only,
                "train_synthetic_only": args.train_synthetic_only,
                "real_train_synthetic_test": args.real_train_synthetic_test,
                "fixed_split": args.fixed_split,
                "synth_train_real_val_synth_test": args.synth_train_real_val_synth_test,
                "total_graphs": len(dataset),
                "real_graphs": total_real_graphs,
                "synthetic_graphs": total_synthetic_graphs,
                "train_graphs": len(train_dataset),
                "train_real_graphs": split_info["train_real_graphs"],
                "train_synthetic_graphs": split_info["train_synthetic_graphs"],
                "unused_real_train_graphs": split_info["unused_real_train_graphs"],
                "val_graphs": len(val_dataset),
                "test_graphs": len(test_dataset),
                "checkpoint_path": str(ckpt_path),
            }
        )

    model.load_state_dict(
        torch.load(
            ckpt_path,
            map_location=args.device,
            weights_only=True,
        )
    )
    model.eval()
    final_test_acc = test(test_loader)

    print("run {} test_acc: {}".format(index, final_test_acc))
    test_acc_history.append(final_test_acc)

    elapsed = time.time() - start
    print(f"run {index} finished in {elapsed:.2f} seconds")

    append_result_row(
        {
            "run_id": RUN_ID,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "phase": "run_final",
            "dataset": args.dataset,
            "model": args.model,
            "run_index": index,
            "seed": run_seed,
            "epoch": args.epochs,
            "best_val_acc": float(best_val_acc),
            "final_test_acc": float(final_test_acc),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "hidden": args.hidden,
            "hidden_mlp": args.hidden_mlp,
            "num_layers": args.num_layers,
            "threshold_pct": args.threshold_pct,
            "regression": args.regression,
            "synthetic_train_only": args.synthetic_train_only,
            "train_synthetic_only": args.train_synthetic_only,
            "real_train_synthetic_test": args.real_train_synthetic_test,
            "total_graphs": len(dataset),
            "real_graphs": total_real_graphs,
            "synthetic_graphs": total_synthetic_graphs,
            "train_graphs": len(train_dataset),
            "train_real_graphs": split_info["train_real_graphs"],
            "train_synthetic_graphs": split_info["train_synthetic_graphs"],
            "unused_real_train_graphs": split_info["unused_real_train_graphs"],
            "val_graphs": len(val_dataset),
            "test_graphs": len(test_dataset),
            "elapsed_seconds": elapsed,
            "checkpoint_path": str(ckpt_path),
        }
    )

overall_elapsed = time.time() - overall_start

mean_test_acc = float(np.mean(test_acc_history))
std_test_acc = float(np.std(test_acc_history))

print("test_acc_history:", test_acc_history)
print("mean_test_acc:", mean_test_acc)
print("std_test_acc:", std_test_acc)

append_result_row(
    {
        "run_id": RUN_ID,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "phase": "summary",
        "dataset": args.dataset,
        "model": args.model,
        "run_index": "all",
        "seed": args.seed,
        "mean_test_acc": mean_test_acc,
        "std_test_acc": std_test_acc,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "hidden": args.hidden,
        "hidden_mlp": args.hidden_mlp,
        "num_layers": args.num_layers,
        "threshold_pct": args.threshold_pct,
        "regression": args.regression,
        "synthetic_train_only": args.synthetic_train_only,
        "train_synthetic_only": args.train_synthetic_only,
        "real_train_synthetic_test": args.real_train_synthetic_test,
        "total_graphs": len(dataset),
        "real_graphs": total_real_graphs,
        "synthetic_graphs": total_synthetic_graphs,
        "train_graphs": len(train_dataset),
        "train_real_graphs": split_info["train_real_graphs"],
        "train_synthetic_graphs": split_info["train_synthetic_graphs"],
        "unused_real_train_graphs": split_info["unused_real_train_graphs"],
        "val_graphs": len(val_dataset),
        "test_graphs": len(test_dataset),
        "elapsed_seconds": overall_elapsed,
    }
)

summary_lines = [
    f"RUN_ID: {RUN_ID}",
    f"dataset: {args.dataset}",
    f"model: {args.model}",
    f"runs: {args.runs}",
    f"seed_start: {args.seed}",
    f"seeds: {seeds}",
    f"epochs: {args.epochs}",
    f"batch_size: {args.batch_size}",
    f"lr: {args.lr}",
    f"weight_decay: {args.weight_decay}",
    f"dropout: {args.dropout}",
    f"hidden: {args.hidden}",
    f"hidden_mlp: {args.hidden_mlp}",
    f"num_layers: {args.num_layers}",
    f"threshold_pct: {args.threshold_pct}",
    f"regression: {args.regression}",
    f"synthetic_train_only: {args.synthetic_train_only}",
    f"train_synthetic_only: {args.train_synthetic_only}",
    f"real_train_synthetic_test: {args.real_train_synthetic_test}",
    f"fixed_split: {args.fixed_split}",
    f"synth_train_real_val_synth_test: {args.synth_train_real_val_synth_test}",
    f"val_dataset: {args.val_dataset}",
    f"num_classes: {dataset.num_classes}",
    f"num_features: {dataset.num_features}",
    f"total_graphs: {len(dataset)}",
    f"real_graphs: {total_real_graphs}",
    f"synthetic_graphs: {total_synthetic_graphs}",
    f"train_graphs: {len(train_dataset)}",
    f"train_real_graphs: {split_info['train_real_graphs']}",
    f"train_synthetic_graphs: {split_info['train_synthetic_graphs']}",
    f"unused_real_train_graphs: {split_info['unused_real_train_graphs']}",
    f"val_graphs: {len(val_dataset)}",
    f"test_graphs: {len(test_dataset)}",
    f"test_acc_history: {test_acc_history}",
    f"mean_test_acc: {mean_test_acc}",
    f"std_test_acc: {std_test_acc}",
    f"overall_elapsed_seconds: {overall_elapsed:.2f}",
    f"results_csv: {RESULTS_CSV}",
]

save_summary_text(summary_lines)

print(f"\nSaved CSV results to: {RESULTS_CSV}")
print(f"Saved summary to: {SUMMARY_TXT}")