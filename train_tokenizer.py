# train_tokenizer.py
"""
Stage 1 -- train the EEG-Harmonizer tokenizer with the multi-objective loss
L_tok (Eq. 13), using AdamW + cosine-with-warmup (Table II).

After convergence the tokenizer is frozen and reused to emit deterministic
tokens for Stage 2 (Sec. IV-F).  In the paper the tokenizer is trained on
SEED-V EEG only and transferred to DEAP without fine-tuning.

    python train_tokenizer.py --data_dir data/dummy --config tiny --epochs 40
"""
import argparse
import math
import os
import torch
from torch.utils.data import DataLoader

from config import get_config
from eeg_data import EEGWindows
from models import EEGHarmonizer, TokenizerLoss


def cosine_warmup(step, total, warmup):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/dummy")
    ap.add_argument("--config", default="tiny")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    cfg = get_config(args.config)
    bs = args.batch_size or min(cfg.tok_batch, 16)
    lr = args.lr or cfg.tok_lr

    ds = EEGWindows(args.data_dir, zscore=True)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
    print(f"tokenizer training: {len(ds)} windows, batch {bs}, lr {lr}")

    model = EEGHarmonizer(cfg)
    loss_fn = TokenizerLoss(cfg)
    params = list(model.parameters()) + list(loss_fn.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.lambda_wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_warmup(s, args.epochs, cfg.tok_warmup)
    )

    model.train()
    for ep in range(args.epochs):
        agg = {}
        for x, *_ in dl:
            opt.zero_grad()
            out = model(x)
            ld = loss_fn(out, model)
            ld["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for k, v in ld.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        sched.step()
        n = len(dl)
        print(f"epoch {ep+1:3d}/{args.epochs}  "
              f"L_tok={agg['total']/n:.4f}  rec={agg['rec']/n:.4f}  "
              f"commit={agg['commit']/n:.4f}  graph={agg['graph']/n:.4f}  "
              f"ortho={agg['ortho']/n:.4f}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "eeg_harmonizer_tokenizer.pth")
    torch.save({"model": model.state_dict(), "config": args.config}, path)
    print("saved", path)


if __name__ == "__main__":
    main()
