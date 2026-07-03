# make_dummy_data.py
"""
Synthetic multi-subject EEG generator for the CPU smoke/dummy run.

Produces per-subject band-structured signals with a valence-dependent shift in
frontal-channel gamma/beta power (so the tokenizer + EIA classifier have real,
learnable structure), segmented into 4-s windows (Eq. 1).  This is a functional
demonstration only -- not SEED-V / DEAP.

Usage:
    python make_dummy_data.py --out_dir data/dummy --config tiny --subjects 6
"""
import argparse
import math
import os
import torch

from config import get_config


def synth_subject(cfg, n_trials, trial_secs, subject, seed):
    g = torch.Generator().manual_seed(seed)
    C, fs = cfg.num_channels, cfg.fs
    T = int(trial_secs * fs)
    t = torch.arange(T) / fs
    # band center frequencies to inject
    centers = [2.0, 6.0, 10.0, 20.0, 40.0]
    windows, y_cls, y_reg = [], [], []
    L, S = cfg.window_samples, cfg.hop_samples

    for trial in range(n_trials):
        label = trial % 2                                   # binary valence
        x = torch.zeros(C, T)
        for c in range(C):
            frontal = c < max(1, C // 3)                    # frontal cluster
            for fc in centers:
                amp = 1.0 + 0.5 * torch.rand(1, generator=g).item()
                # high-valence trials boost frontal beta/gamma (physiology cue)
                if label == 1 and frontal and fc >= 20.0:
                    amp *= 2.2
                phase = 2 * math.pi * torch.rand(1, generator=g).item()
                x[c] += amp * torch.sin(2 * math.pi * fc * t + phase)
            x[c] += 0.3 * torch.randn(T, generator=g)       # measurement noise
        # subject-specific gain (domain shift for DANN)
        x *= (0.8 + 0.4 * (subject % 5) / 5.0)

        # segment into windows (Eq. 1)
        start = 0
        while start + L <= T:
            windows.append(x[:, start:start + L].clone())
            y_cls.append(label)
            val = 0.7 if label == 1 else 0.3
            aro = 0.6 if label == 1 else 0.4
            y_reg.append([val + 0.05 * torch.randn(1, generator=g).item(),
                          aro + 0.05 * torch.randn(1, generator=g).item()])
            start += S

    return {
        "windows": torch.stack(windows),
        "y_cls": torch.tensor(y_cls, dtype=torch.long),
        "y_reg": torch.tensor(y_reg, dtype=torch.float32),
        "subject": subject,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="data/dummy")
    ap.add_argument("--config", default="tiny")
    ap.add_argument("--subjects", type=int, default=6)
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--trial_secs", type=float, default=6.0)
    args = ap.parse_args()

    cfg = get_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)
    for s in range(args.subjects):
        d = synth_subject(cfg, args.trials, args.trial_secs, subject=s, seed=1000 + s)
        path = os.path.join(args.out_dir, f"subject_{s:02d}.pt")
        torch.save(d, path)
        print(f"[{path}] windows={d['windows'].shape} "
              f"pos={int(d['y_cls'].sum())}/{len(d['y_cls'])}")
    print(f"Done. {args.subjects} subjects in {args.out_dir}")


if __name__ == "__main__":
    main()
