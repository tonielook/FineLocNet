"""The pretrained model's Gaussian-KDE and masked offset objectives."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def GaussianKernel(shape=(7, 5, 5), sigma=1, normfactor=1):
    """Return a peak-normalized 3D Gaussian kernel on CUDA."""
    (m, n, p) = [(ss - 1.0) / 2.0 for ss in shape]
    (y, x, z) = np.ogrid[-m : m + 1, -n : n + 1, -p : p + 1]
    h = np.exp(-(x * x + y * y + z * z) / (2 * sigma**2))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    maxh = h.max()
    if maxh != 0:
        h /= maxh
        h = h * normfactor
    h = torch.from_numpy(h).type(torch.FloatTensor).cuda()
    h = h.unsqueeze(0)
    h = h.unsqueeze(1)
    return h


class MSE3D(nn.Module):
    def __init__(self, opt):
        super(MSE3D, self).__init__()
        self.kernel = GaussianKernel()
        self.factor = opt.scaling_factor

    def forward(self, pred_bol, target_bol, gt_im=None):
        (N, C, D, H, W) = self.kernel.size()
        target_bol = target_bol.unsqueeze(1)
        pred_bol = pred_bol.unsqueeze(1)
        Din = F.conv3d(
            pred_bol, self.kernel, padding=(int(np.round((D - 1) / 2)), 0, 0)
        )
        Dtar = F.conv3d(
            target_bol, self.kernel, padding=(int(np.round((D - 1) / 2)), 0, 0)
        )
        kde_loss = nn.MSELoss()(Din, Dtar)
        return kde_loss


class SubPixelOffsetLoss(nn.Module):
    """
    Loss for sub-pixel offset prediction.

    Only computes loss at locations where there is a true particle (target > 0).
    Uses masked MSE loss so that offsets at empty cells don't matter.

    Supports both 2-channel (dx, dy) and 3-channel (dx, dy, dz) offsets.

    Args:
        opt: options (not used currently but included for consistency)
    """

    def __init__(self, opt):
        super(SubPixelOffsetLoss, self).__init__()

    def forward(self, pred_offset, gt_offset, gt_intensity):
        """
        Args:
            pred_offset: [B, C, H, W] predicted sub-pixel offsets (C=2 for dx,dy or C=3 for dx,dy,dz)
            gt_offset: [B, C, H, W] ground truth offsets (same C as pred_offset)
            gt_intensity: [B, D, H, W] intensity grid (used to find particle locations)

        Returns:
            loss: scalar, MSE loss only at particle locations
        """
        particle_mask = (gt_intensity.sum(dim=1, keepdim=True) > 0).float()
        particle_mask = particle_mask.expand_as(pred_offset)
        diff = (pred_offset - gt_offset) * particle_mask
        num_particles = particle_mask.sum() + 1e-06
        offset_loss = (diff**2).sum() / num_particles
        return offset_loss
