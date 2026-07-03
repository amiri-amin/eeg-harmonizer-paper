# test_harmonizer.py
"""
Evaluation: tokenizer reconstruction fidelity + downstream classification /
regression + Electrode-Importance (EIA) Top-xi reduction curve.

Reports (Sec. VI):
  * Tokenizer fidelity: MSE, Pearson correlation, cosine similarity between
    reconstructed and ground-truth multi-view spectral features (Eqs. 8-9, 13).
  * Classification: accuracy and macro-F1 (Sec. VI-C).
  * Regression: RMSE, MAE, Pearson correlation for valence & arousal (Sec. VI-F).
  * Top-xi electrode reduction: accuracy vs. number of retained electrodes,
    using the learned importance pi_e (Eqs. 22-23, Table VII).

    python test_harmonizer.py --data_dir data/dummy --config tiny \
        --tokenizer checkpoints/eeg_harmonizer_tokenizer.pth \
        --classifier checkpoints/eeg_classifier.pth --test_subject 0
"""
import argparse
import os
import torch
from torch.utils.data import DataLoader

from config import get_config
from eeg_data import EEGWindows, all_subject_ids
from models import EEGHarmonizer, EEGClassifier


def pearson(a, b):
    a = a.flatten().float(); b = b.flatten().float()
    a = a - a.mean(); b = b - b.mean()
    return (a @ b / (a.norm() * b.norm() + 1e-8)).item()


def cosine(a, b):
    a = a.flatten().float(); b = b.flatten().float()
    return (a @ b / (a.norm() * b.norm() + 1e-8)).item()


def macro_f1(pred, true, k):
    f1s = []
    for c in range(k):
        tp = ((pred == c) & (true == c)).sum().item()
        fp = ((pred == c) & (true != c)).sum().item()
        fn = ((pred != c) & (true == c)).sum().item()
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1s.append(2 * prec * rec / (prec + rec + 1e-8))
    return sum(f1s) / len(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/dummy")
    ap.add_argument("--config", default="tiny")
    ap.add_argument("--tokenizer", default="checkpoints/eeg_harmonizer_tokenizer.pth")
    ap.add_argument("--classifier", default="checkpoints/eeg_classifier.pth")
    ap.add_argument("--test_subject", type=int, default=None)
    args = ap.parse_args()

    cfg = get_config(args.config)
    C, M = cfg.num_channels, cfg.segments_per_window

    subs = [args.test_subject] if args.test_subject is not None else all_subject_ids(args.data_dir)
    ds = EEGWindows(args.data_dir, subjects=subs, zscore=True)
    dl = DataLoader(ds, batch_size=32, shuffle=False)
    print(f"evaluating on subjects {subs}: {len(ds)} windows")

    tok = EEGHarmonizer(cfg)
    if os.path.exists(args.tokenizer):
        tok.load_state_dict(torch.load(args.tokenizer, map_location="cpu")["model"])
    tok.eval()

    clf = EEGClassifier(cfg, num_subjects=max(2, len(all_subject_ids(args.data_dir))))
    have_clf = os.path.exists(args.classifier)
    if have_clf:
        clf.load_state_dict(torch.load(args.classifier, map_location="cpu")["model"])
    clf.eval()

    recon_all, target_all = [], []
    z_all, ycls_all, yreg_all, pi_all = [], [], [], []
    with torch.no_grad():
        for x, y_cls, y_reg, _ in dl:
            out = tok(x)
            recon_all.append(out["recon"][:, :, 0])
            target_all.append(out["target"][:, :, 0])
            z_all.append(out["tokens"])
            ycls_all.append(y_cls); yreg_all.append(y_reg)
            if have_clf:
                pi_all.append(clf(out["tokens"])["pi"])
    recon = torch.cat(recon_all); target = torch.cat(target_all)
    Z = torch.cat(z_all); y_cls = torch.cat(ycls_all); y_reg = torch.cat(yreg_all)

    # ---- tokenizer fidelity ----
    mse = torch.mean((recon - target) ** 2).item()
    print("\n== Tokenizer fidelity (Sec. VI-A) ==")
    print(f"  MSE={mse:.6f}  Pearson={pearson(recon, target):.4f}  "
          f"cosine={cosine(recon, target):.4f}")
    print(f"  tokens/window={cfg.tokens_per_window}  codes/token="
          f"{cfg.residual_stages + cfg.hier_levels}")

    if not have_clf:
        print("\n(no classifier checkpoint; skipping downstream metrics)")
        return

    # ---- classification + regression ----
    with torch.no_grad():
        out = clf(Z)
    pred = out["logits"].argmax(-1)
    acc = (pred == y_cls).float().mean().item()
    f1 = macro_f1(pred, y_cls, cfg.num_classes)
    print("\n== Classification (Sec. VI-C) ==")
    print(f"  accuracy={acc*100:.2f}%  macro-F1={f1:.3f}")

    reg = out["regression"]
    rmse = torch.sqrt(((reg - y_reg) ** 2).mean(0))
    mae = (reg - y_reg).abs().mean(0)
    print("\n== Regression (Sec. VI-F) ==")
    for i, name in enumerate(["valence", "arousal"][:cfg.regression_dim]):
        print(f"  {name}: RMSE={rmse[i]:.3f}  MAE={mae[i]:.3f}  "
              f"corr={pearson(reg[:, i], y_reg[:, i]):.3f}")

    # ---- Top-xi electrode reduction (Eqs. 22-23, Table VII) ----
    pi = torch.cat(pi_all).mean(0)                    # mean electrode importance
    order = pi.argsort(descending=True)
    print("\n== Top-xi electrode reduction (Eqs. 22-23) ==")
    xis = sorted(set([1, max(2, C // 4), max(3, C // 2), C]))
    for xi in xis:
        keep = set(order[:xi].tolist())
        mask = torch.tensor([1.0 if e in keep else 0.0 for e in range(C)])
        mask = mask.repeat_interleave(M).view(1, C * M, 1)   # zero dropped electrodes
        with torch.no_grad():
            out_xi = clf(Z * mask)
        acc_xi = (out_xi["logits"].argmax(-1) == y_cls).float().mean().item()
        print(f"  retain {xi:3d}/{C} electrodes  acc={acc_xi*100:.2f}%")


if __name__ == "__main__":
    main()
