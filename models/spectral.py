# models/spectral.py
"""
Multi-band, multi-spectral front-end (Eqs. 7-9, Table IV).

For a preprocessed window X_tilde in R^{C x L} this module produces a
multi-view spectral feature tensor:

  view 1 : short-time band power via STFT              (Eqs. 7-8)
  view 2 : Hilbert analytic-envelope band power         (Sec. IV-B.1)
  view 3 : SCLAHE contrast-enhanced log-spectrogram     (Sec. IV-B.1)

followed by robust per-channel median/MAD normalization (Eq. 9).  All views
share the (band, channel, frame) grid so a decoder can reconstruct each of them
under the auxiliary consistency losses L_rec / L_Hilbert / L_SCLAHE (Eq. 13).

Developed by Amin Amiri.
"""
import torch
import torch.nn as nn


def _band_bins(n_fft: int, fs: float, bands_hz):
    """Frequency-bin index ranges [lo, hi) for each band (Eq. 8, set B_b)."""
    freqs = torch.fft.rfftfreq(n_fft) * fs           # [n_fft//2 + 1] in Hz
    masks = []
    for lo, hi in bands_hz:
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() == 0:                             # guarantee >=1 bin (tiny fs)
            m[torch.argmin((freqs - lo).abs())] = True
        masks.append(m)
    return torch.stack(masks, dim=0)                 # [B, F]  bool


def robust_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-channel median/MAD normalization over time frames (Eq. 9).

    x: [..., N] normalized along the last (frame) axis.
    """
    med = x.median(dim=-1, keepdim=True).values
    mad = (x - med).abs().median(dim=-1, keepdim=True).values
    return (x - med) / (mad + eps)


def sclahe(logspec: torch.Tensor, clip: float) -> torch.Tensor:
    """SCLAHE proxy: contrast-limited local standardization of a log-spectrogram.

    Standardize per (band, channel) over frames, then clip the contrast to
    +/- `clip` sigma (the "contrast limited" step) and rescale.  A lightweight,
    differentiable stand-in for spatially-constrained local histogram
    equalization on log-spectral images.
    """
    mu = logspec.mean(dim=-1, keepdim=True)
    sd = logspec.std(dim=-1, keepdim=True) + 1e-6
    z = (logspec - mu) / sd
    return z.clamp(-clip, clip) / clip


def hilbert_envelope(x: torch.Tensor) -> torch.Tensor:
    """Analytic-signal amplitude envelope along the last axis (real input).

    x: [..., L] -> envelope [..., L].  FFT-based Hilbert transform.
    """
    L = x.shape[-1]
    Xf = torch.fft.fft(x, dim=-1)
    h = torch.zeros(L, device=x.device, dtype=x.dtype)
    if L % 2 == 0:
        h[0] = h[L // 2] = 1.0
        h[1:L // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(L + 1) // 2] = 2.0
    analytic = torch.fft.ifft(Xf * h, dim=-1)
    return analytic.abs()


class MultiSpectralFrontEnd(nn.Module):
    """Raw window -> multi-view band-power tensor  [B, V, C, N]  (Eqs. 7-9)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "band_masks", _band_bins(cfg.stft_n_fft, cfg.fs, cfg.bands_hz)
        )
        self.register_buffer("win", torch.hann_window(cfg.stft_n_fft))

    def _stft_power(self, x):
        """|STFT|^2 per channel -> [G, C, F, N]  (Eqs. 7-8), G = batch."""
        G, C, L = x.shape
        spec = torch.stft(
            x.reshape(G * C, L),
            n_fft=self.cfg.stft_n_fft, hop_length=self.cfg.stft_hop,
            win_length=self.cfg.stft_n_fft, window=self.win,
            center=False, return_complex=True,
        )                                             # [G*C, F, N]
        F_, N = spec.shape[-2:]
        return spec.abs().pow(2).view(G, C, F_, N)

    def _band_power(self, power):
        """Integrate power over each band's bins -> [G, B, C, N]  (Eq. 8)."""
        # power: [G, C, F, N]; band_masks: [B, F]
        return torch.einsum("gcfn,bf->gbcn", power, self.band_masks.float())

    def forward(self, x_tilde: torch.Tensor) -> torch.Tensor:
        """x_tilde: [G, C, L] (batch of windows) -> views [G, B, V, C, N]."""
        cfg = self.cfg
        power = self._stft_power(x_tilde)                     # [G, C, F, N]
        bp = self._band_power(power)                          # [G, B, C, N]
        logbp = torch.log1p(bp)
        N = bp.shape[-1]

        views = [robust_normalize(logbp)]                     # view 1 (Eqs. 8-9)

        if cfg.use_hilbert:
            G, C, L = x_tilde.shape
            env = hilbert_envelope(x_tilde)                   # [G, C, L]
            env_p = env.pow(2).reshape(G * C, 1, L)
            env_frames = torch.nn.functional.adaptive_avg_pool1d(env_p, N)
            env_frames = env_frames.view(G, 1, C, N)          # [G, 1, C, N]
            hview = robust_normalize(
                torch.log1p(env_frames).expand(-1, cfg.num_bands, -1, -1)
            )
            views.append(hview)                               # view 2

        if cfg.use_sclahe:
            views.append(sclahe(logbp, cfg.sclahe_clip))      # view 3

        return torch.stack(views, dim=2)                      # [G, B, V, C, N]
