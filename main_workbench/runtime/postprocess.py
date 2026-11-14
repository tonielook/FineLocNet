"""Subpixel coordinate extraction with MATLAB-style cluster averaging."""

import numpy as np
import torch
from torch.nn import Module


def tensor_to_np(x):
    return np.squeeze(x.cpu().numpy())


class FineLocNetPostprocess(Module):
    """
    Post-processing for FineLocNet.
    Uses predicted sub-pixel offsets to refine coordinates.

    Supports two coordinate systems:
    - Centered: x, y in [-W/2, W/2] (default, for simulation data)
    - Absolute: x, y in [0, W] (for calibrated image data)
    """

    def __init__(self, opt):
        super().__init__()
        self.postpro = opt.postpro
        self.device = opt.device
        self.psize_xy = 1 / opt.upsampling_factor
        self.psize_z = opt.pixel_size_axial
        self.zmin = opt.zmin
        self.upsampling_shift = 0
        self.zero = torch.FloatTensor([0.0]).to(self.device)
        self.absolute_coords = getattr(opt, "absolute_coords", False)
        if self.postpro:
            self.thresh = opt.postpro_params["thresh"]
            self.r = opt.postpro_params["radius"]
            self.zr = opt.postpro_params.get("z_radius", self.r)
            self.edge_width = opt.postpro_params.get("edge_width", 1)
            self.rel_thresh = opt.postpro_params.get("rel_thresh", 0.05)

    @staticmethod
    def _squeeze_single_prediction(pred_vol, pred_offset):
        if pred_vol.dim() == 5 and pred_vol.shape[1] == 1:
            pred_vol = pred_vol[:, 0]
        if pred_vol.dim() != 4:
            raise ValueError(
                f"Expected pred_vol shape [B,D,H,W], got {tuple(pred_vol.shape)}"
            )
        if pred_vol.shape[0] != 1:
            raise ValueError(
                f"FineLocNetPostprocess expects one sample at a time, got batch={pred_vol.shape[0]}"
            )
        if pred_offset.dim() == 5 and pred_offset.shape[1] == 1:
            pred_offset = pred_offset[:, 0]
        if (
            pred_offset.dim() != 4
            or pred_offset.shape[0] != 1
            or pred_offset.shape[1] != 3
        ):
            raise ValueError(
                f"Expected pred_offset shape [B,3,H,W], got {tuple(pred_offset.shape)}"
            )
        return (pred_vol[0], pred_offset[0])

    def _collect_matlab_cluster(self, volume, start_idx, visited, xyr, zr):
        """Collect one MATLAB-style connected cluster around the current peak."""
        (D, H, W) = volume.shape
        stack = [start_idx]
        cluster = []
        visited[start_idx] = True
        while stack:
            (zc, yc, xc) = stack.pop()
            cluster.append((zc, yc, xc))
            center_val = volume[zc, yc, xc]
            z1 = max(0, zc - zr)
            z2 = min(D, zc + zr + 1)
            y1 = max(0, yc - xyr)
            y2 = min(H, yc + xyr + 1)
            x1 = max(0, xc - xyr)
            x2 = min(W, xc + xyr + 1)
            for zn in range(z1, z2):
                for yn in range(y1, y2):
                    for xn in range(x1, x2):
                        if zn == zc and yn == yc and (xn == xc):
                            continue
                        if visited[zn, yn, xn]:
                            continue
                        neighbor_val = volume[zn, yn, xn]
                        if neighbor_val > 0 and neighbor_val <= center_val:
                            visited[zn, yn, xn] = True
                            stack.append((zn, yn, xn))
        return cluster

    def no_postpro_implement(self, pred_vol, pred_offset):
        """
        Post-processing without local averaging.
        Uses predicted offset to refine positions.

        Args:
            pred_vol: [B, D, H, W] intensity prediction
            pred_offset: [B, 3, H, W] offset prediction (dx, dy, dz)
        """
        (conf_input, offset_input) = self._squeeze_single_prediction(
            pred_vol, pred_offset
        )
        pred_thresh = torch.where(conf_input > self.zero, conf_input, self.zero)
        conf_vol = torch.squeeze(pred_thresh)
        batch_indices = torch.nonzero(conf_vol)
        (zbool, ybool, xbool) = (
            batch_indices[:, 0],
            batch_indices[:, 1],
            batch_indices[:, 2],
        )
        if len(zbool) == 0:
            xyz_rec = None
            conf_rec = None
            xyz_bool = None
        else:
            (D, H, W) = conf_vol.size()
            pred_offset_sq = offset_input
            dx = tensor_to_np(pred_offset_sq[0, ybool, xbool])
            dy = tensor_to_np(pred_offset_sq[1, ybool, xbool])
            dz = tensor_to_np(pred_offset_sq[2, ybool, xbool])
            (xbool_np, ybool_np, zbool_np) = (
                tensor_to_np(xbool),
                tensor_to_np(ybool),
                tensor_to_np(zbool),
            )
            if self.absolute_coords:
                xrec = (xbool_np + dx) * self.psize_xy
                yrec = (ybool_np + dy) * self.psize_xy
            else:
                xrec = (xbool_np + dx - np.floor(W / 2)) * self.psize_xy
                yrec = (ybool_np + dy - np.floor(H / 2)) * self.psize_xy
            zrec = (zbool_np + dz + 0.5) * self.psize_z + self.zmin
            xyz_rec = np.column_stack((xrec, yrec, zrec))
            xyz_bool = np.column_stack((xbool_np, ybool_np, zbool_np))
            conf_rec = conf_vol[zbool, ybool, xbool]
            conf_rec = tensor_to_np(conf_rec)
        return (xyz_rec, conf_rec, xyz_bool)

    def postpro_implement(self, pred_vol, pred_offset):
        """
        MATLAB-style sub-pixel post-processing.

        Mirrors local_3Dmax_large_subpixel_v4.m: cluster positive voxels in a
        configurable 3D neighborhood, sum cluster intensity, use intensity-
        weighted grid positions plus network offsets, prune dim clusters, and
        remove edge detections.

        Args:
            pred_vol: [B, D, H, W] intensity prediction
            pred_offset: [B, 3, H, W] offset prediction (dx, dy, dz)
        """
        (conf_input, offset_input) = self._squeeze_single_prediction(
            pred_vol, pred_offset
        )
        pred_thresh = torch.where(conf_input > self.thresh, conf_input, self.zero)
        conf_vol = torch.squeeze(pred_thresh).detach().cpu().numpy().astype(np.float32)
        if conf_vol.ndim != 3 or not np.any(conf_vol > 0):
            return (None, None, None)
        offset_np = offset_input.detach().cpu().numpy().astype(np.float32)
        (D, H, W) = conf_vol.shape
        visited = np.zeros_like(conf_vol, dtype=bool)
        work_vol = conf_vol.copy()
        clusters = []
        while True:
            peak_flat = int(np.argmax(work_vol))
            peak_val = float(work_vol.reshape(-1)[peak_flat])
            if peak_val <= 0:
                break
            peak_idx = np.unravel_index(peak_flat, work_vol.shape)
            if visited[peak_idx]:
                work_vol[peak_idx] = 0
                continue
            cluster = self._collect_matlab_cluster(
                work_vol, peak_idx, visited, int(self.r), int(self.zr)
            )
            z_idx = np.array([pt[0] for pt in cluster], dtype=np.int64)
            y_idx = np.array([pt[1] for pt in cluster], dtype=np.int64)
            x_idx = np.array([pt[2] for pt in cluster], dtype=np.int64)
            weights = work_vol[z_idx, y_idx, x_idx].astype(np.float64)
            photons = float(weights.sum())
            work_vol[z_idx, y_idx, x_idx] = 0
            if photons <= 0:
                continue
            x_mean = float((x_idx * weights).sum() / photons)
            y_mean = float((y_idx * weights).sum() / photons)
            z_mean = float((z_idx * weights).sum() / photons)
            dx_mean = float((offset_np[0, y_idx, x_idx] * weights).sum() / photons)
            dy_mean = float((offset_np[1, y_idx, x_idx] * weights).sum() / photons)
            dz_mean = float((offset_np[2, y_idx, x_idx] * weights).sum() / photons)
            x_round = int(np.floor(x_mean + 0.5))
            y_round = int(np.floor(y_mean + 0.5))
            z_round = int(np.floor(z_mean + 0.5))
            x_round = max(0, min(W - 1, x_round))
            y_round = max(0, min(H - 1, y_round))
            z_round = max(0, min(D - 1, z_round))
            dx_cluster = x_mean - x_round + dx_mean
            dy_cluster = y_mean - y_round + dy_mean
            dz_cluster = z_mean - z_round + dz_mean
            clusters.append(
                (z_round, y_round, x_round, dx_cluster, dy_cluster, dz_cluster, photons)
            )
        if not clusters:
            return (None, None, None)
        max_photons = max((cluster[6] for cluster in clusters))
        min_photons = max_photons * float(self.rel_thresh)
        edge_width = int(self.edge_width)
        kept = []
        for cluster in clusters:
            (z_round, y_round, x_round) = cluster[:3]
            photons = cluster[6]
            if photons <= min_photons:
                continue
            if edge_width > 0 and (
                x_round < edge_width
                or x_round >= W - edge_width
                or y_round < edge_width
                or (y_round >= H - edge_width)
            ):
                continue
            kept.append(cluster)
        if not kept:
            return (None, None, None)
        zbool_np = np.array([cluster[0] for cluster in kept], dtype=np.float32)
        ybool_np = np.array([cluster[1] for cluster in kept], dtype=np.float32)
        xbool_np = np.array([cluster[2] for cluster in kept], dtype=np.float32)
        dx = np.array([cluster[3] for cluster in kept], dtype=np.float32)
        dy = np.array([cluster[4] for cluster in kept], dtype=np.float32)
        dz = np.array([cluster[5] for cluster in kept], dtype=np.float32)
        conf_rec = np.array([cluster[6] for cluster in kept], dtype=np.float32)
        if self.absolute_coords:
            xrec = (xbool_np + dx + self.upsampling_shift) * self.psize_xy
            yrec = (ybool_np + dy + self.upsampling_shift) * self.psize_xy
        else:
            xrec = (
                xbool_np + dx - np.floor(W / 2) + self.upsampling_shift
            ) * self.psize_xy
            yrec = (
                ybool_np + dy - np.floor(H / 2) + self.upsampling_shift
            ) * self.psize_xy
        zrec = (zbool_np + dz + 0.5) * self.psize_z + self.zmin
        xyz_rec = np.column_stack((xrec, yrec, zrec))
        xyz_bool = np.column_stack((xbool_np, ybool_np, zbool_np))
        return (xyz_rec, conf_rec, xyz_bool)

    def forward(self, pred_vol, pred_offset):
        """
        Forward pass for sub-pixel post-processing.

        Args:
            pred_vol: [B, D, H, W] intensity prediction
            pred_offset: [B, 3, H, W] offset prediction (dx, dy, dz)

        Returns:
            xyz_rec: Nx3 array of recovered positions
            conf_rec: N array of confidence values
            xyz_bool: Nx3 array of grid indices
        """
        if self.postpro:
            (xyz_rec, conf_rec, xyz_bool) = self.postpro_implement(
                pred_vol, pred_offset
            )
        else:
            (xyz_rec, conf_rec, xyz_bool) = self.no_postpro_implement(
                pred_vol, pred_offset
            )
        return (xyz_rec, conf_rec, xyz_bool)


PostprocessSubPixel = FineLocNetPostprocess
