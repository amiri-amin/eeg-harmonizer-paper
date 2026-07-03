# models/eeg_harmonizer.py
"""
EEG-Harmonizer tokenizer -- full Stage-1 pipeline (Eqs. 7-13, Fig. 2a).

  raw window  X_tilde in R^{C x L}
    -> multi-spectral front-end          views [G, B, V, C, N]      (Eqs. 7-9)
    -> temporal pooling into M segments                              (Eq. 11)
    -> learned band-specific spatial projection + electrode mixing   (Eq. 10)
    -> token assembly  Z = Concat(...) U + E_pos + E_elec            (Eq. 12)
    -> FluxFormer streaming encoder                                  (Table V)
    -> Fusion Quantizer (residual + hierarchical VQ)                 (Table V)
    -> decoder reconstructs the multi-view spectral target for
       L_rec / L_Hilbert / L_SCLAHE                                  (Eq. 13)

Tokens are indexed by (electrode, temporal-segment) so the downstream EIA
(Eqs. 17-22) and Top-xi electrode masking (Eq. 23) retain per-electrode
attribution.  See the README "Design note" on the electrode-preserving form of
Eq. 10.

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .spectral import MultiSpectralFrontEnd
from .fluxformer import FluxFormer
from .fusion_quantizer import FusionQuantizer


class EEGHarmonizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        B, Vv, C = cfg.num_bands, cfg.num_views, cfg.num_channels
        M, r, d = cfg.segments_per_window, cfg.spatial_dim, cfg.embed_dim

        self.frontend = MultiSpectralFrontEnd(cfg)

        # inter-electrode dependency / spatial mixing (Eq. 10, electrode-preserving)
        # band-specific [B, C, C] mixing matrices (regularized by L_ortho, L_graph)
        self.spatial_mix = nn.Parameter(torch.eye(C).unsqueeze(0).repeat(B, 1, 1)
                                        + 0.01 * torch.randn(B, C, C))

        # band-specific learned spatial projection  V_views -> r  (Eq. 10)
        self.band_proj = nn.ModuleList([nn.Linear(Vv, r) for _ in range(B)])

        # token assembly projection U : (B*r) -> d  (Eq. 12)
        self.U = nn.Linear(B * r, d)
        self.pos_embed = nn.Parameter(0.02 * torch.randn(M, d))       # E_pos (Eq. 12)
        self.elec_embed = nn.Parameter(0.02 * torch.randn(C, d))      # electrode id

        # backbone + quantizer
        self.encoder = FluxFormer(cfg)
        self.quantizer = FusionQuantizer(cfg)

        # reconstruction decoder: token -> per (band, view) spectral target (Eq. 13)
        self.decoder = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Linear(d, B * Vv)
        )

        # electrode index of each token (electrode-major ordering)
        eidx = torch.arange(C).repeat_interleave(M)
        self.register_buffer("token_electrode", eidx)                 # [C*M]

    # ------------------------------------------------------------------ #
    def _pool_segments(self, views):
        """Pool STFT frames N -> M segments (Eq. 11).  [G,B,V,C,N]->[G,B,V,C,M]."""
        G, B, Vv, C, N = views.shape
        x = views.reshape(G * B * Vv * C, 1, N)
        x = F.adaptive_avg_pool1d(x, self.cfg.segments_per_window)
        return x.view(G, B, Vv, C, self.cfg.segments_per_window)

    def assemble_tokens(self, x_tilde):
        """X_tilde [G,C,L] -> token sequence Z [G, C*M, d] and pooled target."""
        cfg = self.cfg
        views = self.frontend(x_tilde)                    # [G,B,V,C,N]
        pooled = self._pool_segments(views)               # [G,B,V,C,M]  (Eq. 11)

        # inter-electrode spatial mixing per band (Eq. 10, electrode-preserving)
        mixed = torch.einsum("gbvcm,bkc->gbvkm", pooled, self.spatial_mix)

        # band-specific projection V -> r  (Eq. 10)
        G, B, Vv, C, M = mixed.shape
        per_band = []
        for b in range(B):
            feat = mixed[:, b].permute(0, 2, 3, 1)        # [G, C, M, V]
            per_band.append(self.band_proj[b](feat))      # [G, C, M, r]
        proj = torch.cat(per_band, dim=-1)                # [G, C, M, B*r]

        z = self.U(proj)                                  # [G, C, M, d]  (Eq. 12)
        z = z + self.pos_embed.view(1, 1, M, -1)          # E_pos
        z = z + self.elec_embed.view(1, C, 1, -1)         # electrode identity
        z = z.reshape(G, C * M, cfg.embed_dim)            # [G, C*M, d]
        return z, pooled

    # ------------------------------------------------------------------ #
    def forward(self, x_tilde):
        """Returns a dict with tokens, indices, commit loss, and recon targets."""
        z, pooled = self.assemble_tokens(x_tilde)
        h = self.encoder(z)                               # FluxFormer
        zq, indices, commit_loss = self.quantizer(h)      # Fusion Quantizer

        # reconstruct multi-view spectral target from quantized tokens (Eq. 13)
        G, C, M = pooled.shape[0], self.cfg.num_channels, self.cfg.segments_per_window
        rec = self.decoder(zq)                            # [G, C*M, B*V]
        rec = rec.view(G, C, M, self.cfg.num_bands, self.cfg.num_views)
        rec = rec.permute(0, 3, 4, 1, 2)                  # [G,B,V,C,M]

        return {
            "tokens": zq,                # [G, C*M, d] quantized tokens Z
            "pre_quant": h,              # encoder output (for reference)
            "indices": indices,          # discrete codes
            "commit_loss": commit_loss,  # beta-weighted VQ loss
            "recon": rec,                # [G,B,V,C,M] reconstructed views
            "target": pooled,            # [G,B,V,C,M] pooled ground-truth views
            "token_electrode": self.token_electrode,
        }

    @torch.no_grad()
    def encode(self, x_tilde):
        """Deterministic tokens for Stage-2 (frozen tokenizer)."""
        out = self.forward(x_tilde)
        return out["tokens"], out["indices"]
