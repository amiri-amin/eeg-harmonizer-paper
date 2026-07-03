# models/classifier.py
"""
Electrode-Aware Transformer classifier (Eqs. 14-24, Fig. 2b).

  H0 = Z + E_tok + E_pos                                   (Eq. 14)
  Transformer encoder (L_T pre-norm blocks)               (Eqs. 15-16)
  EIA fuses electrodes -> per-segment features            (Eqs. 17-20)
  [CLS] token + final block -> linear heads               (Sec. IV-C)
  DANN branch with gradient reversal -> subject discriminator (Eq. 21)

Outputs class logits, continuous valence-arousal regression, subject-domain
logits (DANN), and the interpretable electrode-importance distribution used for
Top-xi masking (Eq. 23).

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn

from .attention import TransformerBlock
from .eia import ElectrodeImportanceAttention


class GradReverse(torch.autograd.Function):
    """Gradient Reversal Layer for domain-adversarial training (Eq. 21)."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


class EEGClassifier(nn.Module):
    def __init__(self, cfg, num_subjects: int = 2, coords: torch.Tensor = None):
        super().__init__()
        self.cfg = cfg
        d, C, M = cfg.embed_dim, cfg.num_channels, cfg.segments_per_window

        self.tok_embed = nn.Parameter(0.02 * torch.randn(1, C * M, d))   # E_tok (Eq. 14)
        self.pos_embed = nn.Parameter(0.02 * torch.randn(1, C * M, d))   # E_pos (Eq. 14)

        self.blocks = nn.ModuleList([
            TransformerBlock(d, cfg.clf_heads, cfg.fluxformer_ffn, cfg.dropout)
            for _ in range(cfg.clf_depth)
        ])
        self.eia = ElectrodeImportanceAttention(cfg, coords=coords)

        self.cls_token = nn.Parameter(0.02 * torch.randn(1, 1, d))
        self.final_block = TransformerBlock(d, cfg.clf_heads, cfg.fluxformer_ffn, cfg.dropout)
        self.norm = nn.LayerNorm(d)

        self.cls_head = nn.Linear(d, cfg.num_classes)        # softmax head (Sec. IV-C)
        self.reg_head = nn.Linear(d, cfg.regression_dim)     # continuous VA
        self.domain_head = nn.Sequential(                    # DANN discriminator
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, num_subjects)
        )

    def forward(self, z_tokens: torch.Tensor, dann_lambda: float = 0.0):
        """z_tokens: [G, C*M, d] frozen tokenizer output."""
        cfg = self.cfg
        C, M = cfg.num_channels, cfg.segments_per_window

        h = z_tokens + self.tok_embed + self.pos_embed        # H0 (Eq. 14)
        for blk in self.blocks:                               # Eqs. 15-16
            h = blk(h)

        h_grouped = h.view(h.shape[0], C, M, cfg.embed_dim)   # group by electrode
        fused, alpha, pi_tilde = self.eia(h_grouped)          # Eqs. 17-20

        # prepend CLS and run the final block (Sec. IV-C)
        cls = self.cls_token.expand(fused.shape[0], -1, -1)
        seq = torch.cat([cls, fused], dim=1)                  # [G, M+1, d]
        seq = self.final_block(seq)
        pooled = self.norm(seq[:, 0])                         # CLS output

        logits = self.cls_head(pooled)
        reg = self.reg_head(pooled)
        domain = self.domain_head(grad_reverse(pooled, dann_lambda))

        return {
            "logits": logits,
            "regression": reg,
            "domain": domain,
            "alpha": alpha,           # per-electrode importance (Eq. 19)
            "pi": pi_tilde,           # normalized electrode importance (Eq. 22)
            "feature": pooled,
        }

    def laplacian(self):
        return self.eia.laplacian()
