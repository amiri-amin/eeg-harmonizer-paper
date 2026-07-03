# models/eia.py
"""
Electrode-Aware Importance Attention (EIA), Eqs. 17-22, Fig. 2b.

Tokens are grouped by their source electrode e_r.  For each electrode group EIA
computes an importance weight alpha_r from (i) the mean token activation, (ii) a
learnable electrode embedding, and (iii) a scalp-graph embedding, then fuses the
per-electrode features into a per-segment representation.  Aggregating the group
weights yields the interpretable electrode-importance distribution pi_e that
drives Top-xi sparsification (Eq. 23).

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn

from .graph import ElectrodeGraph


class ElectrodeImportanceAttention(nn.Module):
    def __init__(self, cfg, coords: torch.Tensor = None):
        super().__init__()
        d = cfg.embed_dim
        g = cfg.elec_embed_dim
        self.graph = ElectrodeGraph(
            cfg.num_channels, g, out_dim=g,
            layers=cfg.graph_layers, knn=cfg.graph_knn, coords=coords,
        )
        self.Wm = nn.Linear(d, g)                     # W_m  (Eq. 18)
        self.We = nn.Linear(g, g)                     # W_e  (Eq. 18)
        self.v = nn.Linear(g, 1, bias=False)          # v    (Eq. 19)

    def forward(self, h_grouped: torch.Tensor):
        """h_grouped: [G, C, M, d] token features grouped by electrode.

        Returns fused per-segment features [G, M, d], importance alpha [G, C],
        and normalized electrode importance pi_tilde [G, C] (Eq. 22).
        """
        G, C, M, d = h_grouped.shape

        m_bar = h_grouped.mean(dim=2)                 # [G, C, d]   (Eq. 17)
        graph_feat = self.graph.graph_features()      # [C, g]      GraphConv(G)
        elec_emb = self.graph.embeddings()            # [C, g]      E_elec[e_r]

        u = torch.tanh(
            self.Wm(m_bar)
            + self.We(elec_emb).unsqueeze(0)
            + graph_feat.unsqueeze(0)
        )                                             # [G, C, g]   (Eq. 18)
        score = self.v(u).squeeze(-1)                 # [G, C]
        alpha = torch.softmax(score, dim=-1)          # [G, C]      (Eq. 19)

        # fuse electrodes at each segment index t (Eq. 20)
        z = torch.einsum("gc,gcmd->gmd", alpha, h_grouped)   # [G, M, d]

        # electrode-level importance (Eq. 22); here each electrode == one group
        pi = alpha
        pi_tilde = pi / (pi.sum(-1, keepdim=True) + 1e-8)
        return z, alpha, pi_tilde

    def laplacian(self):
        return self.graph.laplacian
