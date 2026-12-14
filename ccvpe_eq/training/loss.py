"""CCVPE training loss: heatmap CE + multi-level InfoNCE + orientation loss."""

import torch
import torch.nn.functional as F

from ..constants import SAT_PX


def info_nce(scores, labels, temp=0.1):
    e = torch.exp(scores / temp)
    p = e / e.sum(1, keepdim=True)
    m = labels > 1e-2
    return -(torch.log(p[m]) * labels[m]).sum() / labels[m].sum()


def ccvpe_loss(out, b, w_nce, w_ori):
    """out = (logits, heatmap, ori, *binned scores)."""
    gt, gt_s = b["gt"].cuda(), b["gt_ori"].cuda()
    g = gt.flatten(1)
    ce = -(g / g.sum(1, keepdim=True) * F.log_softmax(out[0].float(), 1)).sum(1).mean()
    nce = sum(
        info_nce(s.float().flatten(1), F.max_pool2d(gt_s, SAT_PX // s.shape[-1]).flatten(1)) for s in out[3:]
    ) / len(out[3:])
    ori = ((out[2].float() - b["ang"].cuda()[:, :, None, None]) ** 2).sum(1, keepdim=True).mul(gt).sum() / gt.shape[
        0
    ]  # weighted by the GT heatmap
    return ce + w_nce * nce + w_ori * ori, ce.item(), nce.item()
