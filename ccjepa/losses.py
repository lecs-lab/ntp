"""Loss terms for CC-JEPA: JEPA cosine prediction, VICReg anti-collapse, and a
gradient-reversal adversary for nonlinear gender removal."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function


# --- gradient reversal (for the adversary) ---------------------------------
class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


# --- JEPA prediction loss --------------------------------------------------
def jepa_cosine(pred, target):
    """1 - cos(pred, stop-grad target), averaged. target should be detached."""
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    return (1.0 - (pred * target).sum(-1)).mean()


# --- VICReg variance + covariance (anti-collapse) --------------------------
def vicreg(z, eps=1e-4):
    """z: (N, d). Variance hinge keeps each dim's std >= 1 (anti-collapse); the
    covariance term decorrelates dims. The cov term is computed on *standardized*
    features (i.e. the correlation matrix) so it stays scale-invariant — raw LM
    hidden states have large, outlier-heavy norms that otherwise make a plain
    covariance term explode and dominate the loss. Returns (var_loss, cov_loss)."""
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0) + eps)
    var_loss = F.relu(1.0 - std).mean()
    n, d = z.shape
    corr = ((z / std).T @ (z / std)) / max(n - 1, 1)      # correlation matrix
    off_diag = corr - torch.diag(torch.diag(corr))
    # mean squared off-diagonal correlation: bounded in [0,1], so the term stays
    # comparable across dim and batch (a plain /d blows up when d >> batch).
    cov_loss = (off_diag ** 2).sum() / (d * (d - 1))
    return var_loss, cov_loss
