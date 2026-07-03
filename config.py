# config.py
"""
Configuration for EEG-Harmonizer (paper-exact architecture).

EEG-Harmonizer: an electrode-aware, multi-spectral EEG tokenizer with
Electrode-Importance Attention (EIA), developed by Amin Amiri.

The DEFAULT ("paper") configs (`paper_seedv()` / `paper_deap()`) document the
settings used in the manuscript for SEED-V (62 channels, 200 Hz) and DEAP
(32 channels, 128 Hz) on 2xA100 GPUs (Tables I-V of the paper).  The TINY config
keeps the *exact same architecture* -- multi-band STFT/Hilbert/SCLAHE front-end,
robust normalization, learned spatial projection, FluxFormer encoder, Fusion
Quantizer (residual + hierarchical VQ), Transformer classifier with EIA and DANN
-- but shrinks channel count / window length / embedding width so the whole
two-stage pipeline (forward + backward) runs on a CPU in a few seconds.  This is
what the local dummy-data smoke test uses.

Only geometry (channels, window, STFT size, token grid) and width
(embedding/codebook sizes, depths) differ between tiny and paper; every
architectural component and every loss term is identical.
"""
from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class HarmonizerConfig:
    # ------------------------------------------------------------------ #
    # Signal / windowing geometry (Eqs. 1-2, Table IV)                   #
    # ------------------------------------------------------------------ #
    dataset: str = "tiny"           # "tiny" | "seedv" | "deap"
    num_channels: int = 8           # C  (electrodes used)
    fs: float = 200.0               # sampling rate (Hz)
    window_samples: int = 256       # L  (4 s = 800 @200Hz / 512 @128Hz in paper)
    hop_samples: int = 128          # S  (50% overlap in the paper)

    # ------------------------------------------------------------------ #
    # Multi-band decomposition + STFT front-end (Eqs. 7-8, Table IV)     #
    # ------------------------------------------------------------------ #
    # Standard neurophysiological bands delta, theta, alpha, beta, gamma (Hz).
    bands_hz: Tuple[Tuple[float, float], ...] = (
        (0.5, 4.0), (4.0, 8.0), (8.0, 14.0), (14.0, 30.0), (30.0, 50.0)
    )
    stft_n_fft: int = 64
    stft_hop: int = 16
    # auxiliary spectral views (Hilbert analytic envelope + SCLAHE contrast)
    use_hilbert: bool = True
    use_sclahe: bool = True
    sclahe_clip: float = 3.0        # contrast-limit for the SCLAHE proxy

    # ------------------------------------------------------------------ #
    # Robust normalization + spatial projection + token assembly         #
    # (Eqs. 9-12, Table V: 16-dim learned projection per band)           #
    # ------------------------------------------------------------------ #
    spatial_dim: int = 16           # r_b (per-band learned spatial projection)
    band_specific_projection: bool = True   # band-specific, not shared (Table V)
    segments_per_window: int = 4    # M_b temporal pooling segments (Eq. 11)

    # ------------------------------------------------------------------ #
    # FluxFormer streaming encoder (Eqs. 12, Table V)                    #
    # ------------------------------------------------------------------ #
    embed_dim: int = 64             # d  (shared token embedding dim; 256 in paper)
    fluxformer_depth: int = 6       # 6-layer encoder (Table V)
    fluxformer_heads: int = 8       # 8-head self-attention (Table V)
    fluxformer_ffn: int = 256       # feed-forward width (1024 in paper)
    streaming_causal: bool = True   # streaming design enabled (Table V)

    # ------------------------------------------------------------------ #
    # Fusion Quantizer: residual + hierarchical VQ (Eqs. 12, Table V)    #
    # ------------------------------------------------------------------ #
    codebook_size: int = 1024       # entries per codebook (Table V)
    residual_stages: int = 2        # 2-stage quantization (Table V)
    hier_levels: int = 2            # 2-level hierarchy (Table V)
    commit_beta: float = 0.25       # commitment coefficient (Table V)

    # ------------------------------------------------------------------ #
    # Transformer classifier + EIA (Eqs. 14-24, Table V)                 #
    # ------------------------------------------------------------------ #
    clf_depth: int = 4              # 4-layer sequence encoder (Table V)
    clf_heads: int = 8              # 8-head attention (Table V)
    elec_embed_dim: int = 64        # electrode embeddings 64-dim (Table V)
    graph_layers: int = 2           # 2 graph-convolution layers (Table V)
    graph_knn: int = 4              # k for the electrode k-NN graph
    num_classes: int = 2            # binary valence (K=2, Sec. IV-A)
    regression_dim: int = 2         # continuous valence + arousal (DEAP)

    # ------------------------------------------------------------------ #
    # Loss coefficients (Eqs. 4-6, 13, 21, 24; Table III)                #
    # ------------------------------------------------------------------ #
    # Multi-task classifier weights (Eq. 6)
    lambda_reg: float = 0.5
    lambda_clf: float = 0.5
    # Tokenizer objective (Eq. 13, Table III)
    alpha_align: float = 0.20
    alpha_graph: float = 0.15
    alpha_ortho: float = 0.10
    alpha_tok_sparse: float = 0.05
    alpha_rec: float = 0.30
    alpha_hilbert: float = 0.10
    alpha_sclahe: float = 0.10
    # Classifier objective (Eqs. 21, 24, Table III)
    lambda_dann: float = 0.10       # ramped during training (Sec. IV-F)
    lambda_elec_sparse: float = 0.05
    lambda_wd: float = 1e-4

    # ------------------------------------------------------------------ #
    # Optimization (Table II)                                            #
    # ------------------------------------------------------------------ #
    tok_lr: float = 1e-4
    clf_lr: float = 3e-4
    tok_warmup: int = 10
    clf_warmup: int = 5
    tok_epochs: int = 120
    clf_epochs: int = 80
    tok_batch: int = 64
    clf_batch: int = 32
    dropout: float = 0.1

    # ---- derived (filled in __post_init__) ----
    stft_frames: int = field(init=False, default=0)
    num_bands: int = field(init=False, default=0)
    tokens_per_window: int = field(init=False, default=0)

    def __post_init__(self):
        assert self.window_samples >= self.stft_n_fft, "window must cover one STFT frame"
        self.num_bands = len(self.bands_hz)
        # torch.stft with center=False frame count
        self.stft_frames = 1 + (self.window_samples - self.stft_n_fft) // self.stft_hop
        assert self.stft_frames >= self.segments_per_window, \
            "need at least segments_per_window STFT frames"
        # tokens are indexed by (electrode, temporal-segment) so EIA (Eqs. 17-22)
        # and Top-xi electrode masking (Eq. 23) retain per-electrode attribution.
        self.tokens_per_window = self.num_channels * self.segments_per_window

    @property
    def num_views(self) -> int:
        """Spectral views concatenated per band: STFT (+Hilbert)(+SCLAHE)."""
        return 1 + int(self.use_hilbert) + int(self.use_sclahe)

    @property
    def raw_token_feat(self) -> int:
        """Per (electrode, segment) raw feature width before projection U (Eq. 12)."""
        return self.num_bands * self.num_views


# ---------------------------------------------------------------------------- #
# Presets                                                                       #
# ---------------------------------------------------------------------------- #
def tiny_config() -> HarmonizerConfig:
    """Small CPU-runnable config (identical architecture, tiny geometry)."""
    return HarmonizerConfig()


def paper_seedv() -> HarmonizerConfig:
    """SEED-V settings from the paper (62 channels, 200 Hz, 4 s windows)."""
    return HarmonizerConfig(
        dataset="seedv",
        num_channels=62,
        fs=200.0,
        window_samples=800,     # 4 s @ 200 Hz (Table IV)
        hop_samples=400,        # 50% overlap
        stft_n_fft=256,
        stft_hop=64,
        spatial_dim=16,
        segments_per_window=8,
        embed_dim=256,
        fluxformer_ffn=1024,
        clf_heads=8,
        num_classes=2,          # binary valence
    )


def paper_deap() -> HarmonizerConfig:
    """DEAP settings from the paper (32 channels, 128 Hz, 4 s windows)."""
    return HarmonizerConfig(
        dataset="deap",
        num_channels=32,
        fs=128.0,
        window_samples=512,     # 4 s @ 128 Hz (Table IV)
        hop_samples=256,        # 50% overlap
        bands_hz=((4.0, 8.0), (8.0, 14.0), (14.0, 30.0), (30.0, 45.0)),  # DEAP 4-45 Hz
        stft_n_fft=128,
        stft_hop=32,
        spatial_dim=16,
        segments_per_window=8,
        embed_dim=256,
        fluxformer_ffn=1024,
        num_classes=2,          # binary valence / arousal
        regression_dim=2,       # continuous valence + arousal
    )


def get_config(name: str) -> HarmonizerConfig:
    return {
        "tiny": tiny_config,
        "seedv": paper_seedv,
        "deap": paper_deap,
    }[name]()
