# models/losses.py
"""
Loss functions.

Tokenizer objective L_tok (Eq. 13):
    L_tok = a_align L_align + a_graph L_graph + a_ortho L_ortho
          + a_sparse ||Z||_1 + a_rec L_rec
          + a_Hilbert L_Hilbert + a_SCLAHE L_SCLAHE + L_commit

Classifier objective (Eqs. 4-6, 21, 24):
    L_task  = lambda_reg L_MSE + lambda_clf L_CE           (Eqs. 4-6)
    L_clf   = L_task + lambda_dann L_DANN + lambda_elec L_elec_sparse   (Eq. 21)
    L_total = L_clf + lambda_wd ||theta||^2                (Eq. 24)

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import ElectrodeGraph


class TokenizerLoss(nn.Module):
    """Full multi-objective tokenizer loss (Eq. 13)."""

    def __init__(self, cfg, coords: torch.Tensor = None):
        super().__init__()
        self.cfg = cfg
        # self-contained electrode graph for the L_graph smoothness term
        self.graph = ElectrodeGraph(
            cfg.num_channels, cfg.elec_embed_dim, out_dim=cfg.elec_embed_dim,
            layers=1, knn=cfg.graph_knn, coords=coords,
        )

    def forward(self, out: dict, model) -> dict:
        cfg = self.cfg
        recon, target = out["recon"], out["target"]      # [G,B,V,C,M]
        tokens = out["tokens"]                            # [G, C*M, d]

        # --- reconstruction of each spectral view (Eqs. 8-9, 13) ---
        l_rec = F.mse_loss(recon[:, :, 0], target[:, :, 0])
        vi = 1
        l_hilbert = tokens.new_zeros(())
        if cfg.use_hilbert:
            l_hilbert = F.mse_loss(recon[:, :, vi], target[:, :, vi]); vi += 1
        l_sclahe = tokens.new_zeros(())
        if cfg.use_sclahe:
            l_sclahe = F.mse_loss(recon[:, :, vi], target[:, :, vi])

        # --- band-power alignment (Eq. 13, L_align) ---
        rec_prof = recon[:, :, 0].mean(dim=(0, 2, 3))    # per-band profile [B]
        tgt_prof = target[:, :, 0].mean(dim=(0, 2, 3))
        rec_prof = rec_prof / (rec_prof.abs().sum() + 1e-6)
        tgt_prof = tgt_prof / (tgt_prof.abs().sum() + 1e-6)
        l_align = F.mse_loss(rec_prof, tgt_prof)

        # --- graph-Laplacian smoothness on per-electrode tokens (Eq. 13) ---
        C, M = cfg.num_channels, cfg.segments_per_window
        elec_feat = tokens.view(tokens.shape[0], C, M, -1).mean(dim=(0, 2))  # [C,d]
        l_graph = self.graph.laplacian_smoothness(elec_feat)

        # --- orthogonality of the spatial mixing matrices (Eqs. 10, 13) ---
        W = model.spatial_mix                            # [B, C, C]
        eye = torch.eye(W.shape[-1], device=W.device)
        l_ortho = ((W.transpose(1, 2) @ W - eye) ** 2).mean()

        # --- l1 token sparsity (Eq. 13) ---
        l_sparse = tokens.abs().mean()

        # --- commitment / codebook loss from the Fusion Quantizer ---
        l_commit = out["commit_loss"]

        total = (
            cfg.alpha_align * l_align
            + cfg.alpha_graph * l_graph
            + cfg.alpha_ortho * l_ortho
            + cfg.alpha_tok_sparse * l_sparse
            + cfg.alpha_rec * l_rec
            + cfg.alpha_hilbert * l_hilbert
            + cfg.alpha_sclahe * l_sclahe
            + l_commit
        )
        return {
            "total": total, "rec": l_rec, "hilbert": l_hilbert, "sclahe": l_sclahe,
            "align": l_align, "graph": l_graph, "ortho": l_ortho,
            "sparse": l_sparse, "commit": l_commit,
        }


def classifier_loss(cfg, out: dict, y_cls=None, y_reg=None, y_dom=None,
                    dann_lambda: float = 0.0) -> dict:
    """Classifier objective (Eqs. 4-6, 21, 24) minus the weight-decay term,
    which is applied through the optimizer (AdamW weight_decay = lambda_wd)."""
    device = out["logits"].device
    l_ce = torch.zeros((), device=device)
    l_mse = torch.zeros((), device=device)
    l_dann = torch.zeros((), device=device)

    if y_cls is not None:
        l_ce = F.cross_entropy(out["logits"], y_cls)             # Eq. 5
    if y_reg is not None:
        l_mse = F.mse_loss(out["regression"], y_reg)             # Eq. 4
    if y_dom is not None:
        l_dann = F.cross_entropy(out["domain"], y_dom)           # Eq. 21

    l_task = cfg.lambda_reg * l_mse + cfg.lambda_clf * l_ce      # Eq. 6

    # entropy-based electrode-sparsity term encouraging peaked importance (Eq. 21)
    pi = out["pi"].clamp(min=1e-8)
    l_elec_sparse = -(pi * pi.log()).sum(-1).mean()             # electrode entropy

    total = l_task + dann_lambda * l_dann + cfg.lambda_elec_sparse * l_elec_sparse
    return {
        "total": total, "ce": l_ce, "mse": l_mse, "dann": l_dann,
        "elec_sparse": l_elec_sparse, "task": l_task,
    }
