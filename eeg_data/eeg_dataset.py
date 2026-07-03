# datasets/eeg_dataset.py
"""
Windowed EEG dataset with leave-one-subject-out (LOSO) support.

Each subject file is a torch .pt dict:
    { "windows": FloatTensor [N, C, L],   # preprocessed 4-s windows (Eq. 1)
      "y_cls":   LongTensor  [N],         # binary valence/arousal label
      "y_reg":   FloatTensor [N, 2],      # continuous valence, arousal (DEAP)
      "subject": int }

The deterministic preprocessing operator P (Eq. 2: band-pass + per-channel
z-score) is applied here when `zscore=True`, matching Sec. V-C.

Developed by Amin Amiri.
"""
import glob
import os
import torch
from torch.utils.data import Dataset


def zscore_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-channel z-score over time (Sec. V-C)."""
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True) + 1e-6
    return (x - mu) / sd


class EEGWindows(Dataset):
    def __init__(self, data_dir, subjects=None, zscore=True):
        self.zscore = zscore
        files = sorted(glob.glob(os.path.join(data_dir, "subject_*.pt")))
        self.windows, self.y_cls, self.y_reg, self.subj = [], [], [], []
        self._subj_ids = []
        for f in files:
            d = torch.load(f, map_location="cpu")
            sid = int(d["subject"])
            if subjects is not None and sid not in subjects:
                continue
            self._subj_ids.append(sid)
            n = d["windows"].shape[0]
            self.windows.append(d["windows"].float())
            self.y_cls.append(d["y_cls"].long())
            self.y_reg.append(d.get("y_reg", torch.zeros(n, 2)).float())
            self.subj.append(torch.full((n,), sid, dtype=torch.long))
        if not self.windows:
            raise RuntimeError(f"No subject files matched in {data_dir}")
        self.windows = torch.cat(self.windows, 0)
        self.y_cls = torch.cat(self.y_cls, 0)
        self.y_reg = torch.cat(self.y_reg, 0)
        self.subj = torch.cat(self.subj, 0)

    @property
    def subject_ids(self):
        return sorted(set(self._subj_ids))

    def __len__(self):
        return self.windows.shape[0]

    def __getitem__(self, i):
        x = self.windows[i]
        if self.zscore:
            x = zscore_norm(x)
        return x, self.y_cls[i], self.y_reg[i], self.subj[i]


def all_subject_ids(data_dir):
    ids = []
    for f in sorted(glob.glob(os.path.join(data_dir, "subject_*.pt"))):
        ids.append(int(torch.load(f, map_location="cpu")["subject"]))
    return sorted(set(ids))


def loso_folds(data_dir):
    """Yield (train_subjects, test_subject) for leave-one-subject-out."""
    ids = all_subject_ids(data_dir)
    for held in ids:
        yield [s for s in ids if s != held], held
