# models/attention.py
"""
Pre-norm Transformer encoder block shared by the FluxFormer tokenizer backbone
and the downstream classifier (Eqs. 15-16):

    H' = MHA(LN(H)) + H
    H  = FFN(LN(H')) + H'

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a                                        # Eq. 15
        x = x + self.ffn(self.ln2(x))                    # Eq. 16
        return x


def causal_mask(n: int, device) -> torch.Tensor:
    """Upper-triangular additive mask for streaming (causal) attention."""
    m = torch.full((n, n), float("-inf"), device=device)
    return torch.triu(m, diagonal=1)
