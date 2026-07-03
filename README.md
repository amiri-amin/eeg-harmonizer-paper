# EEG-Harmonizer (paper-exact implementation)

A from-scratch, architecture-faithful implementation of **EEG-Harmonizer**, the
electrode-aware, multi-spectral EEG tokenizer with **Electrode-Importance
Attention (EIA)** developed by **Amin Amiri**, following the IEEE Transactions on
Artificial Intelligence manuscript
(`20260517_IEEE_Transactions_AI_EEG_Tokenization_AminAmiri_10pages_RevisedFirstRound.pdf`).

Every module maps directly to the paper's equations. The default **tiny** config
runs the *complete* two-stage architecture on a CPU in seconds; the **paper**
configs (`seedv` / `deap`) keep the identical architecture at the scale reported
in the manuscript (2×A100).

---

## Architecture → equation map

| Stage | Component | Module | Paper |
|-------|-----------|--------|-------|
| Windowing | Segment `X ∈ R^{C×T}` into length-`L`, hop-`S` windows | `eeg_data/eeg_dataset.py` | Eq. 1 |
| Preprocess `P` | Band-pass + per-channel z-score → `X̃` | `eeg_data/eeg_dataset.py` · `zscore_norm` | Eq. 2 |
| Multi-band decomposition | `δ, θ, α, β, γ` filterbank via STFT bins | `models/spectral.py` · `_band_bins` | Eq. 7 |
| Short-time band power | `P^(b)(c,n) = Σ_f |STFT|²` | `spectral.MultiSpectralFrontEnd` | Eq. 8 |
| Auxiliary views | Hilbert analytic envelope + SCLAHE contrast | `spectral.hilbert_envelope` · `sclahe` | Sec. IV-B.1 |
| Robust normalization | Per-channel median/MAD | `spectral.robust_normalize` | Eq. 9 |
| Spatial projection | Learned per-band projection + electrode mixing | `models/eeg_harmonizer.py` · `band_proj`, `spatial_mix` | Eq. 10 |
| Temporal pooling | Pool `N` frames → `M` segments | `eeg_harmonizer._pool_segments` | Eq. 11 |
| Token assembly | `Z = Concat(·)U + E_pos` (+ electrode id) | `eeg_harmonizer.assemble_tokens` | Eq. 12 |
| Streaming encoder | FluxFormer (6-layer, 8-head, causal) | `models/fluxformer.py` | Table V |
| Fusion Quantizer | Residual + hierarchical VQ, commitment `β` | `models/fusion_quantizer.py` | Table V |
| Tokenizer loss | align + graph + ortho + sparse + rec + Hilbert + SCLAHE | `models/losses.py` · `TokenizerLoss` | Eq. 13 |
| Classifier embeddings | `H0 = Z + E_tok + E_pos` | `models/classifier.py` | Eq. 14 |
| Transformer encoder | Pre-norm MHA + FFN blocks | `models/attention.py` · `classifier.py` | Eqs. 15–16 |
| EIA — mean activation | `m̄_r` per electrode group | `models/eia.py` | Eq. 17 |
| EIA — scoring | `u_r = tanh(W_m m̄_r + W_e E_elec + GraphConv(G))` | `eia.py` · `graph.py` | Eq. 18 |
| EIA — importance | `α_r = softmax(vᵀu_r)` | `eia.ElectrodeImportanceAttention` | Eq. 19 |
| EIA — fusion | `z_t = Σ_r α_r H_LT[r,t]` | `eia.py` | Eq. 20 |
| DANN + sparsity | Gradient reversal + electrode-entropy term | `classifier.GradReverse` · `losses.py` | Eq. 21 |
| Electrode importance | `π_e`, `π̃_e` aggregation | `eia.py` · `test_harmonizer.py` | Eq. 22 |
| Top-ξ inference | Retain top-ξ electrodes' tokens | `test_harmonizer.py` | Eq. 23 |
| Stage-2 objective | `L_total = L_clf + λ_wd‖θ‖²` (AdamW WD) | `train_classifier.py` | Eq. 24 |
| Regression / CE / multi-task | `L_MSE`, `L_CE`, `λ_reg L_MSE + λ_clf L_CE` | `models/losses.py` | Eqs. 4–6 |

Key paper settings reproduced (Tables II–V): **5 bands** `δθαβγ`; FluxFormer
**6-layer / 8-head / 256-dim / 1024-FFN**; Fusion Quantizer **1024-entry
codebook, 2-stage residual + 2-level hierarchy, commitment 0.25**; classifier
**4-layer / 8-head / 256-dim** with **CLS** token; EIA **64-dim electrode
embeddings + 2 GraphConv layers**; **16-dim band-specific spatial projection**;
loss weights `λ_reg=λ_clf=0.5`, `α_align=0.20, α_graph=0.15, α_ortho=0.10,
α_tok_sparse=0.05, α_rec=0.30, α_Hilbert=α_SCLAHE=0.10, λ_elec_sparse=0.05,
λ_wd=1e-4`, `λ_dann` ramped; two-stage optimization with the tokenizer **frozen**
in Stage 2.

---

## Design note — electrode-preserving Eq. 10

The paper's Eq. 10 learns `W_b ∈ R^{C×r_b}` mapping channels to `r_b` spatial
components. Because EIA (Eqs. 17–22) and Top-ξ masking (Eq. 23) require
**per-electrode** attribution, this implementation keeps electrode identity: the
learned spatial projection is applied as a band-specific per-electrode feature
encoder (`V_views → r_b`), while a learned electrode-mixing matrix
`spatial_mix ∈ R^{B×C×C}` — regularized by the orthogonality term `L_ortho` and
the graph-Laplacian term `L_graph` — injects the inter-electrode dependencies of
Eq. 10. Tokens therefore remain indexed by `(electrode, segment)`, preserving the
attribution the EIA and Top-ξ stages depend on.

---

## Quick start (dummy CPU run)

```bash
# 1. build a small synthetic multi-subject dataset (6 subjects, 8 channels)
python make_dummy_data.py --out_dir data/dummy --config tiny --subjects 6

# 2. verify the whole two-stage architecture forward+backward in seconds
python smoke_test.py

# 3. Stage 1 — train the tokenizer (multi-objective loss, Eq. 13)
python train_tokenizer.py --data_dir data/dummy --config tiny --epochs 25

# 4. Stage 2 — train the EIA classifier on frozen tokens (LOSO hold-out)
python train_classifier.py --data_dir data/dummy --config tiny \
    --tokenizer checkpoints/eeg_harmonizer_tokenizer.pth \
    --epochs 30 --test_subject 0

# 5. evaluate — fidelity, accuracy/F1, RMSE/MAE/corr, Top-ξ reduction curve
python test_harmonizer.py --data_dir data/dummy --config tiny \
    --tokenizer checkpoints/eeg_harmonizer_tokenizer.pth \
    --classifier checkpoints/eeg_classifier_loso0.pth --test_subject 0
```

On this machine the tiny config runs under the `myenvTrans` conda env
(`conda run -n myenvTrans --no-capture-output python <script>.py`), CPU-only.

The tiny config is a **functional demonstration** ("the model works"), not a
performance result: with 6 synthetic subjects, a ~0.57 M-param tokenizer +
~0.28 M-param classifier, and a few dozen CPU epochs, the absolute LOSO accuracy
is modest. What it demonstrates is that the full paper architecture runs
end-to-end — the tokenizer reconstruction loss decreases, the Fusion Quantizer
commitment loss converges, the graph/orthogonality regularizers are active, the
DANN coefficient ramps, EIA emits a valid per-electrode importance distribution,
and Top-ξ electrode masking runs. Reaching the paper's 99.9%+ LOSO accuracy
requires the real SEED-V / DEAP data at the paper scale.

## Scaling to the paper (SEED-V / DEAP, GPU)

Pass `--config seedv` (62 ch, 200 Hz, 4 s = 800 samples) or `--config deap`
(32 ch, 128 Hz, 4 s = 512 samples) to the training/eval scripts for the
manuscript-scale settings (`embed_dim=256`, `fluxformer_ffn=1024`,
`codebook_size=1024`, 8 temporal segments). Per the paper the tokenizer is
trained on **SEED-V EEG only** and transferred to **DEAP without fine-tuning**;
both stages use AdamW + cosine-warmup with mixed precision on 2×A100 80 GB.
To use real data, drop per-subject `.pt` files
(`{windows:[N,C,L], y_cls:[N], y_reg:[N,2], subject:int}`) into the data
directory — the loader and LOSO folds handle the rest.

## Files

```
config.py                 tiny_config() / paper_seedv() / paper_deap()
models/
  spectral.py             multi-band STFT + Hilbert + SCLAHE front-end (Eqs. 7–9)
  graph.py                electrode graph, Laplacian, GraphConv (Eqs. 13, 18)
  attention.py            pre-norm Transformer block (Eqs. 15–16)
  fluxformer.py           streaming FluxFormer encoder (Table V)
  fusion_quantizer.py     residual + hierarchical VQ (Table V)
  eeg_harmonizer.py       full tokenizer pipeline (Eqs. 10–13)
  eia.py                  Electrode-Importance Attention (Eqs. 17–22)
  classifier.py           Transformer classifier + EIA + DANN (Eqs. 14–24)
  losses.py               tokenizer loss (Eq. 13) + classifier loss (Eqs. 4–6, 21)
eeg_data/eeg_dataset.py   windowed loader + LOSO folds (Eqs. 1–2)
make_dummy_data.py        synthetic multi-subject EEG generator
smoke_test.py             end-to-end forward+backward self-check
train_tokenizer.py        Stage 1 (Eq. 13)
train_classifier.py       Stage 2 (Eqs. 21, 24), frozen tokenizer
test_harmonizer.py        fidelity + accuracy/F1 + RMSE/MAE/corr + Top-ξ curve
```

---

*EEG-Harmonizer is the original work of Amin Amiri; this repository is a
clean, equation-faithful reference implementation of that work.*
