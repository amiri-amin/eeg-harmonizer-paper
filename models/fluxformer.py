# models/fluxformer.py
"""
Streaming FluxFormer backbone (Table V).

A pre-norm Transformer encoder over the assembled token sequence Z (Eq. 12).
With `streaming_causal` enabled it uses a causal attention mask so tokens are
encoded left-to-right, matching the paper's "streaming design" for low-latency
inference (Sec. IV-D).

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn

from .attention import TransformerBlock, causal_mask


class FluxFormer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.embed_dim, cfg.fluxformer_heads,
                             cfg.fluxformer_ffn, cfg.dropout)
            for _ in range(cfg.fluxformer_depth)
        ])
        self.norm = nn.LayerNorm(cfg.embed_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [batch, M, d]
        mask = None
        if self.cfg.streaming_causal:
            mask = causal_mask(z.shape[1], z.device)
        for blk in self.blocks:
            z = blk(z, attn_mask=mask)
        return self.norm(z)
