import torch
from torch import nn
from torch_geometric.nn import aggr
import torch.nn.functional as F
from torch_geometric.nn import (
    APPNP,
    MLP,
    GCNConv,
    GINConv,
    SAGEConv,
    GraphConv,
    TransformerConv,
    ChebConv,
    GATConv,
    SGConv,
    GeneralConv,
)
from torch.nn import ModuleList
import random
import numpy as np

softmax = torch.nn.LogSoftmax(dim=1)


def fix_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ResidualGNNs(torch.nn.Module):
    def __init__(self, args, train_dataset, hidden_channels, hidden, num_layers, GNN, k=0.6):
        super().__init__()

        self.convs = ModuleList()
        self.aggr = aggr.MeanAggregation()
        self.hidden_channels = hidden_channels

        num_features = train_dataset.num_features

        if args.model == "ChebConv":
            if num_layers > 0:
                self.convs.append(GNN(num_features, hidden_channels, K=5))
                for _ in range(num_layers - 1):
                    self.convs.append(GNN(hidden_channels, hidden_channels, K=5))
        else:
            if num_layers > 0:
                self.convs.append(GNN(num_features, hidden_channels))
                for _ in range(num_layers - 1):
                    self.convs.append(GNN(hidden_channels, hidden_channels))

        # Upper triangle excluding diagonal: N * (N - 1) / 2
        input_dim = int(((num_features * num_features) / 2) - (num_features / 2))
        input_dim1 = input_dim + (hidden_channels * num_layers)

        self.bn = nn.BatchNorm1d(input_dim)
        self.bnh = nn.BatchNorm1d(hidden_channels * num_layers)

        self.mlp = nn.Sequential(
            nn.Linear(input_dim1, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden // 2, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(hidden // 2, args.num_classes),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        xs = [x]

        for conv in self.convs:
            xs.append(conv(xs[-1], edge_index).tanh())

        h = []

        for i, xx in enumerate(xs):
            if i == 0:
                # Original x should represent one square adjacency-like matrix per graph.
                # For batched PyG data, x is stacked as [num_graphs * N, N].
                xx = xx.reshape(data.num_graphs, x.shape[1], -1)

                # Sanity check: each graph matrix must be square.
                if xx.size(1) != xx.size(2):
                    raise ValueError(
                        f"Expected square graph matrices after reshape, got {tuple(xx.shape)}"
                    )

                n = xx.size(1)

                # Keep the upper triangle excluding diagonal, but KEEP zeros.
                # This gives fixed length N * (N - 1) / 2 for every graph.
                tri_mask = torch.triu(
                    torch.ones((n, n), dtype=torch.bool, device=xx.device),
                    diagonal=1,
                )

                x = torch.stack([t[tri_mask] for t in xx], dim=0)
                x = self.bn(x)

            else:
                xx = self.aggr(xx, batch)
                h.append(xx)

        h = torch.cat(h, dim=1)
        h = self.bnh(h)

        x = torch.cat((x, h), dim=1)
        x = self.mlp(x)

        return softmax(x)