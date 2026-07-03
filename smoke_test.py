# smoke_test.py
"""
End-to-end forward + backward self-check of the whole EEG-Harmonizer pipeline.

Exercises both stages on random data with the tiny config and asserts that the
tokenizer objective (Eq. 13) and the classifier objective (Eqs. 21, 24) produce
finite losses and gradients.  Runs on CPU in a few seconds.

    python smoke_test.py
"""
import torch

from config import tiny_config
from models import EEGHarmonizer, EEGClassifier, TokenizerLoss, classifier_loss


def main():
    torch.manual_seed(0)
    cfg = tiny_config()
    G = 4  # batch

    print("== config ==")
    print(f"  C={cfg.num_channels} L={cfg.window_samples} bands={cfg.num_bands} "
          f"views={cfg.num_views} frames={cfg.stft_frames}")
    print(f"  tokens/window = C*M = {cfg.tokens_per_window}  d={cfg.embed_dim}")

    x = torch.randn(G, cfg.num_channels, cfg.window_samples)

    # ---- Stage 1: tokenizer ----
    tok = EEGHarmonizer(cfg)
    tok_loss_fn = TokenizerLoss(cfg)
    out = tok(x)
    print("\n== tokenizer forward ==")
    print(f"  tokens   {tuple(out['tokens'].shape)}")
    print(f"  indices  {tuple(out['indices'].shape)}")
    print(f"  recon    {tuple(out['recon'].shape)}  target {tuple(out['target'].shape)}")
    tl = tok_loss_fn(out, tok)
    print("  L_tok =", round(tl["total"].item(), 5),
          "| rec", round(tl["rec"].item(), 4),
          "commit", round(tl["commit"].item(), 4),
          "graph", round(tl["graph"].item(), 4),
          "ortho", round(tl["ortho"].item(), 4))
    tl["total"].backward()
    gtok = sum(p.grad.abs().sum() for p in tok.parameters() if p.grad is not None)
    assert torch.isfinite(tl["total"]) and gtok > 0, "tokenizer backward failed"
    print("  tokenizer backward OK  (grad-sum =", round(gtok.item(), 3), ")")

    # ---- Stage 2: classifier on frozen tokens ----
    tok.eval()
    with torch.no_grad():
        z, _ = tok.encode(x)
    clf = EEGClassifier(cfg, num_subjects=3)
    y_cls = torch.randint(0, cfg.num_classes, (G,))
    y_reg = torch.rand(G, cfg.regression_dim)
    y_dom = torch.randint(0, 3, (G,))
    cout = clf(z, dann_lambda=0.5)
    print("\n== classifier forward ==")
    print(f"  logits {tuple(cout['logits'].shape)}  reg {tuple(cout['regression'].shape)}"
          f"  pi {tuple(cout['pi'].shape)}")
    cl = classifier_loss(cfg, cout, y_cls, y_reg, y_dom, dann_lambda=0.5)
    print("  L_clf =", round(cl["total"].item(), 5),
          "| ce", round(cl["ce"].item(), 4),
          "mse", round(cl["mse"].item(), 4),
          "dann", round(cl["dann"].item(), 4),
          "elec_sparse", round(cl["elec_sparse"].item(), 4))
    cl["total"].backward()
    gclf = sum(p.grad.abs().sum() for p in clf.parameters() if p.grad is not None)
    assert torch.isfinite(cl["total"]) and gclf > 0, "classifier backward failed"
    print("  classifier backward OK  (grad-sum =", round(gclf.item(), 3), ")")

    n_tok = sum(p.numel() for p in tok.parameters())
    n_clf = sum(p.numel() for p in clf.parameters())
    print(f"\nparams: tokenizer {n_tok/1e6:.3f}M  classifier {n_clf/1e6:.3f}M")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
