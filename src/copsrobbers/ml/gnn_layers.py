"""Sparse message-passing and graph attention layers for PyTorch."""

import torch
from torch import nn
from torch.nn import functional as F


ARCHITECTURES = ("gcn", "gat", "gin", "sage", "transformer")


def _sum_messages(messages, targets, n_nodes):
    buffer = messages.new_zeros((n_nodes, *messages.shape[1:]))
    return buffer.index_add(0, targets, messages)


def _edge_softmax(scores, targets, n_nodes):
    target_max = scores.new_full((n_nodes, *scores.shape[1:]), -torch.inf)
    target_indexes = targets[:, None].expand_as(scores) if scores.ndim == 2 else targets
    target_max.scatter_reduce_(0, target_indexes, scores.detach(), reduce="amax", include_self=True)
    numerator = (scores - target_max[targets]).exp()
    denominator = _sum_messages(numerator, targets, n_nodes)
    return numerator / denominator[targets]


class _Layer(nn.Module):
    def __init__(self, hidden_dim, architecture):
        super().__init__()
        self.architecture = architecture
        if architecture == "gin":
            self.epsilon = nn.Parameter(torch.zeros(()))
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim),
            )
        elif architecture == "sage":
            self.projection = nn.Linear(2 * hidden_dim, hidden_dim)
        else:
            self.projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.bias = nn.Parameter(torch.zeros(hidden_dim))
            if architecture == "gat":
                self.source_attention = nn.Parameter(torch.empty(hidden_dim))
                self.target_attention = nn.Parameter(torch.empty(hidden_dim))
                nn.init.xavier_uniform_(self.source_attention.unsqueeze(0))
                nn.init.xavier_uniform_(self.target_attention.unsqueeze(0))

    def forward(self, x, source, target, degree):
        n_nodes = x.shape[0]
        if self.architecture == "gin":
            neighbors = _sum_messages(x[source], target, n_nodes)
            return self.mlp((1 + self.epsilon) * x + neighbors)
        if self.architecture == "sage":
            neighbors = _sum_messages(x[source], target, n_nodes) / degree.clamp(min=1).unsqueeze(1)
            return self.projection(torch.cat((x, neighbors), dim=1))
        projected = self.projection(x)
        if self.architecture == "gcn":
            inverse_root = degree.rsqrt()
            weight = inverse_root[source] * inverse_root[target]
        else:
            scores = F.leaky_relu(
                (projected @ self.source_attention)[source]
                + (projected @ self.target_attention)[target],
                negative_slope=0.2,
            )
            weight = _edge_softmax(scores, target, n_nodes)
        return _sum_messages(projected[source] * weight.unsqueeze(1), target, n_nodes) + self.bias


class _GraphTransformerLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        if heads < 1 or hidden_dim % heads:
            raise ValueError("Transformer hidden dimension must be divisible by the number of attention heads")
        self.heads, self.width = heads, hidden_dim // heads
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.mix = nn.Linear(hidden_dim, hidden_dim)
        self.feed_forward = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 2 * hidden_dim),
                                          nn.GELU(), nn.Linear(2 * hidden_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, source, target, degree):
        # Attention uses both orientations of graph edges and one self-loop per node.
        n_nodes = x.shape[0]
        query, key, value = self.qkv(self.attention_norm(x)).reshape(n_nodes, 3, self.heads, self.width).unbind(1)
        scores = (query[target] * key[source]).sum(dim=-1) / self.width ** 0.5
        attention = _edge_softmax(scores, target, n_nodes)
        heads = _sum_messages(value[source] * attention.unsqueeze(-1), target, n_nodes)
        x = x + self.dropout(self.mix(heads.reshape(n_nodes, -1)))
        return x + self.dropout(self.feed_forward(x))


class GraphNetwork(nn.Module):
    """Graph-level outputs from node tensors, edges and an optional feature matrix."""

    def __init__(self, input_dim, hidden_dim, output_dim, architecture, depth, global_dim=0, dropout=0, attention_heads=4,
                 scalar_heads=False):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown GNN architecture: {architecture}")
        if min(input_dim, hidden_dim, output_dim, depth) < 1:
            raise ValueError("GNN input, hidden, output dimensions and depth must be positive")
        if global_dim < 0 or not 0 <= dropout < 1:
            raise ValueError("global_dim must be nonnegative and dropout must be in [0, 1)")
        self.architecture = architecture
        self.global_dim = global_dim
        self.stem = nn.Linear(input_dim, hidden_dim)
        self.layers = (nn.ModuleList(_GraphTransformerLayer(hidden_dim, attention_heads, dropout) for _ in range(depth))
                       if architecture == "transformer" else nn.ModuleList(_Layer(hidden_dim, architecture) for _ in range(depth)))
        self.dropout = nn.Dropout(dropout)
        latent = 2 * hidden_dim + global_dim
        self.head = (nn.ModuleList(nn.Linear(latent, 1) for _ in range(output_dim))
                     if scalar_heads else nn.Linear(latent, output_dim))

    def forward(self, x, edge_index, batch, graph_count, global_features=None):
        """Edges contain both directions of each input edge and omit self-loops."""
        source, target = edge_index
        n_nodes = x.shape[0]
        if self.architecture in ("gcn", "gat", "transformer"):
            nodes = torch.arange(n_nodes, device=x.device)
            source = torch.cat((source, nodes))
            target = torch.cat((target, nodes))
        degree = torch.bincount(target, minlength=n_nodes).to(x.dtype)
        hidden = F.relu(self.stem(x))
        for layer in self.layers:
            hidden = layer(hidden, source, target, degree)
            if self.architecture != "transformer":
                hidden = self.dropout(F.relu(hidden))
        total = _sum_messages(hidden, batch, graph_count)
        count = torch.bincount(batch, minlength=graph_count).to(x.dtype).clamp(min=1).unsqueeze(1)
        pooled = torch.cat((total, total / count), dim=1)
        if self.global_dim:
            if global_features is None or global_features.shape != (graph_count, self.global_dim):
                raise ValueError("Global feature matrix has the wrong shape")
            pooled = torch.cat((pooled, global_features), dim=1)
        if isinstance(self.head, nn.ModuleList):
            return torch.cat([head(pooled) for head in self.head], dim=1)
        return self.head(pooled)
