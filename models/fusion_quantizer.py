# models/fusion_quantizer.py
"""
Fusion Quantizer: residual + hierarchical vector quantization (Table V).

Two complementary discretization paths are fused (Sec. IV-B.2, Table V):

  * Residual VQ  -- `residual_stages` codebooks quantize the successive residual
    r_0 = z ; z_q += VQ_s(r_{s}) ; r_{s+1} = r_s - VQ_s(r_s)
    (coarse-to-fine refinement of the same token).

  * Hierarchical VQ -- `hier_levels` codebooks quantize progressively
    downsampled (mean-pooled) views of the sequence, then broadcast back,
    injecting multi-scale structure.

Each codebook uses straight-through estimation and the standard VQ-VAE
commitment loss with coefficient beta (Eq. 13 uses L_rec; the commitment term
is the beta-weighted codebook/commit loss returned here).

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, dim: int, codebook_size: int, beta: float):
        super().__init__()
        self.beta = beta
        self.codebook = nn.Embedding(codebook_size, dim)
        self.codebook.weight.data.uniform_(-1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z: torch.Tensor):
        # z: [batch, M, d]
        flat = z.reshape(-1, z.shape[-1])                         # [B*M, d]
        d2 = (
            flat.pow(2).sum(-1, keepdim=True)
            - 2 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(-1)
        )                                                         # [B*M, K]
        idx = d2.argmin(-1)                                       # [B*M]
        zq = self.codebook(idx).view_as(z)
        # commitment + codebook loss (beta * ||z - sg(zq)|| + ||sg(z) - zq||)
        loss = self.beta * F.mse_loss(zq.detach(), z) + F.mse_loss(zq, z.detach())
        zq = z + (zq - z).detach()                                # straight-through
        return zq, idx.view(z.shape[0], z.shape[1]), loss


class FusionQuantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.embed_dim
        self.residual_vqs = nn.ModuleList([
            VectorQuantizer(d, cfg.codebook_size, cfg.commit_beta)
            for _ in range(cfg.residual_stages)
        ])
        self.hier_vqs = nn.ModuleList([
            VectorQuantizer(d, cfg.codebook_size, cfg.commit_beta)
            for _ in range(cfg.hier_levels)
        ])

    def forward(self, z: torch.Tensor):
        indices, total_loss = [], z.new_zeros(())

        # ---- residual path (coarse-to-fine on the same tokens) ----
        residual = z
        zq_res = torch.zeros_like(z)
        for vq in self.residual_vqs:
            q, idx, loss = vq(residual)
            zq_res = zq_res + q
            residual = residual - q
            indices.append(idx)
            total_loss = total_loss + loss

        # ---- hierarchical path (multi-scale, mean-pooled views) ----
        zq_hier = torch.zeros_like(z)
        M = z.shape[1]
        for lvl, vq in enumerate(self.hier_vqs):
            factor = 2 ** lvl
            if factor >= M:
                pooled = z.mean(dim=1, keepdim=True).expand_as(z)
            else:
                # pool over non-overlapping windows, then broadcast back
                zt = z.transpose(1, 2)                             # [b, d, M]
                p = F.avg_pool1d(zt, kernel_size=factor, ceil_mode=True)
                p = F.interpolate(p, size=M, mode="nearest").transpose(1, 2)
                pooled = p
            q, idx, loss = vq(pooled)
            zq_hier = zq_hier + q
            indices.append(idx)
            total_loss = total_loss + loss

        # fuse the two discrete paths
        zq = zq_res + zq_hier
        n = len(self.residual_vqs) + len(self.hier_vqs)
        return zq, torch.stack(indices, dim=-1), total_loss / n
