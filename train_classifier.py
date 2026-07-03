# train_classifier.py
"""
Stage 2 -- train the Electrode-Aware Transformer classifier on frozen tokens
(Eqs. 21, 24), with AdamW + cosine-warmup, weight decay lambda_wd, and a
gradually ramped DANN coefficient (Sec. IV-F, Table II).

Leave-one-subject-out: pass --test_subject to hold one subject out.

    python train_classifier.py --data_dir data/dummy --config tiny \
        --tokenizer checkpoints/eeg_harmonizer_tokenizer.pth --epochs 40
"""
import argparse
import math
import os
import torch
from torch.utils.data import DataLoader

from config import get_config
from eeg_data import EEGWindows, all_subject_ids
from models import EEGHarmonizer, EEGClassifier, classifier_loss


def cosine_warmup(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/dummy")
    ap.add_argument("--config", default="tiny")
    ap.add_argument("--tokenizer", default="checkpoints/eeg_harmonizer_tokenizer.pth")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--test_subject", type=int, default=None)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    cfg = get_config(args.config)
    bs = args.batch_size or cfg.clf_batch
    lr = args.lr or cfg.clf_lr

    all_ids = all_subject_ids(args.data_dir)
    if args.test_subject is not None:
        train_ids = [s for s in all_ids if s != args.test_subject]
    else:
        train_ids = all_ids
    n_subjects = len(all_ids)

    ds = EEGWindows(args.data_dir, subjects=train_ids, zscore=True)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
    print(f"classifier training: {len(ds)} windows, train subjects {train_ids}, "
          f"held-out {args.test_subject}")

    # frozen tokenizer (Stage 2, Sec. IV-F)
    tok = EEGHarmonizer(cfg)
    if os.path.exists(args.tokenizer):
        tok.load_state_dict(torch.load(args.tokenizer, map_location="cpu")["model"])
        print("loaded tokenizer", args.tokenizer)
    else:
        print("WARNING: tokenizer checkpoint not found; using random tokenizer")
    tok.eval()
    for p in tok.parameters():
        p.requires_grad_(False)

    clf = EEGClassifier(cfg, num_subjects=n_subjects)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=cfg.lambda_wd)  # Eq. 24
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_warmup(s, args.epochs, cfg.clf_warmup)
    )

    for ep in range(args.epochs):
        # ramp DANN coefficient smoothly 0 -> lambda_dann (Sec. IV-F)
        prog = ep / max(1, args.epochs - 1)
        dann_lambda = cfg.lambda_dann * (2.0 / (1.0 + math.exp(-5 * prog)) - 1.0)
        clf.train()
        agg, correct, seen = {}, 0, 0
        for x, y_cls, y_reg, subj in dl:
            with torch.no_grad():
                z, _ = tok.encode(x)
            opt.zero_grad()
            out = clf(z, dann_lambda=dann_lambda)
            ld = classifier_loss(cfg, out, y_cls, y_reg, subj, dann_lambda=dann_lambda)
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
            opt.step()
            for k, v in ld.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            correct += (out["logits"].argmax(-1) == y_cls).sum().item()
            seen += y_cls.numel()
        sched.step()
        n = len(dl)
        print(f"epoch {ep+1:3d}/{args.epochs}  L={agg['total']/n:.4f}  "
              f"ce={agg['ce']/n:.4f}  mse={agg['mse']/n:.4f}  "
              f"dann={agg['dann']/n:.4f}(λ={dann_lambda:.3f})  "
              f"train_acc={correct/seen:.3f}")

    os.makedirs(args.out, exist_ok=True)
    tag = "" if args.test_subject is None else f"_loso{args.test_subject}"
    path = os.path.join(args.out, f"eeg_classifier{tag}.pth")
    torch.save({"model": clf.state_dict(), "config": args.config}, path)
    print("saved", path)


if __name__ == "__main__":
    main()
