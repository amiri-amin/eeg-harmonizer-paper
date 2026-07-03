# models/graph.py
"""
Electrode graph, graph-Laplacian, and graph convolution.

Implements the scalp-topology prior used by EIA (Eq. 18) and the
graph-Laplacian smoothness regularizer in the tokenizer objective (Eq. 13,
term alpha_graph * L_graph).  The graph G = (V, E) has one node per electrode;
edges follow physical 10-20 proximity (built here from electrode coordinates
via a k-NN rule, or supplied directly).

Developed by Amin Amiri.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def ring_coordinates(num_channels: int) -> torch.Tensor:
    """Deterministic 2D layout used for the tiny/dummy montage.

    Real experiments pass true 10-20 (x, y) scalp coordinates; the graph
    construction below is agnostic to their origin.
    """
    ang = torch.arange(num_channels, dtype=torch.float32) * (2 * math.pi / num_channels)
    # two concentric rings so the k-NN graph is non-trivial
    r = torch.where(torch.arange(num_channels) % 2 == 0, 1.0, 0.6)
    return torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)


def build_knn_adjacency(coords: torch.Tensor, k: int) -> torch.Tensor:
    """Symmetric binary adjacency from k nearest electrodes (self-loops added)."""
    C = coords.shape[0]
    k = min(k, C - 1)
    d2 = torch.cdist(coords, coords)                       # [C, C]
    idx = d2.argsort(dim=-1)[:, 1:k + 1]                   # nearest k (skip self)
    A = torch.zeros(C, C)
    A.scatter_(1, idx, 1.0)
    A = ((A + A.t()) > 0).float()                          # symmetrize
    A.fill_diagonal_(1.0)                                  # self-loops
    return A


def normalized_laplacian(A: torch.Tensor) -> torch.Tensor:
    """Symmetric normalized Laplacian L = I - D^{-1/2} A D^{-1/2}."""
    deg = A.sum(-1)
    dinv = torch.diag(torch.pow(deg.clamp(min=1e-6), -0.5))
    return torch.eye(A.shape[0]) - dinv @ A @ dinv


def normalized_adjacency(A: torch.Tensor) -> torch.Tensor:
    """Symmetric normalized adjacency  D^{-1/2} A D^{-1/2}  (for GraphConv)."""
    deg = A.sum(-1)
    dinv = torch.diag(torch.pow(deg.clamp(min=1e-6), -0.5))
    return dinv @ A @ dinv


class GraphConv(nn.Module):
    """One GCN layer: H' = sigma( A_norm H W ) (Eq. 18, GraphConv(G) term)."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor) -> torch.Tensor:
        # x: [C, in_dim]  a_norm: [C, C]
        return F.relu(self.lin(a_norm @ x))


class ElectrodeGraph(nn.Module):
    """Learnable electrode embeddings + stacked GraphConv over scalp topology.

    Produces the per-electrode graph embedding fed to EIA (Eq. 18) and exposes
    the normalized Laplacian used by L_graph (Eq. 13).
    """

    def __init__(self, num_channels: int, embed_dim: int,
                 out_dim: int, layers: int, knn: int,
                 coords: torch.Tensor = None):
        super().__init__()
        self.num_channels = num_channels
        if coords is None:
            coords = ring_coordinates(num_channels)
        A = build_knn_adjacency(coords, knn)
        # physical (fixed) + learned relations (Table V: "Physical and learned")
        self.register_buffer("a_norm", normalized_adjacency(A))
        self.register_buffer("laplacian", normalized_laplacian(A))
        self.elec_embed = nn.Embedding(num_channels, embed_dim)   # E_elec (Eq. 18)
        dims = [embed_dim] + [out_dim] * layers
        self.gconvs = nn.ModuleList(
            [GraphConv(dims[i], dims[i + 1]) for i in range(layers)]
        )

    def embeddings(self) -> torch.Tensor:
        """E_elec[e_r] for all electrodes -> [C, embed_dim]."""
        idx = torch.arange(self.num_channels, device=self.elec_embed.weight.device)
        return self.elec_embed(idx)

    def graph_features(self) -> torch.Tensor:
        """GraphConv(G) per electrode -> [C, out_dim] (Eq. 18)."""
        h = self.embeddings()
        for g in self.gconvs:
            h = g(h, self.a_norm)
        return h

    def laplacian_smoothness(self, y: torch.Tensor) -> torch.Tensor:
        """tr(Y^T L Y) graph smoothness over electrodes (Eq. 13, L_graph).

        y: [C, F] per-electrode feature; lower == smoother over the scalp graph.
        """
        return torch.einsum("cf,cd,df->", y, self.laplacian, y) / y.shape[0]
