"""Convert calibrated ground truth into FineLocNet training targets."""

import numpy as np
import torch


def batch_xyz_to_boolean_grid_with_offsets(xyz_np, opt):
    """
    Converts continuous xyz locations to a boolean grid PLUS sub-pixel offsets.

    FineLocNet predicts offsets instead of spatial upsampling.
    Uses upsampling_factor=1 (original grid resolution), but captures the fractional
    part of positions as offset ground truth.

    Args:
        xyz_np: [batch_size, num_particles, 4] array with (x, y, z, intensity)
        opt: options with H, W, D, pixel_size_axial, zmin
             If opt.absolute_coords is True, coordinates are in [0, W] and [0, H] range
             Otherwise, coordinates are centered in [-W/2, W/2] and [-H/2, H/2] range

    Returns:
        boolean_grid: [D, H, W] or [batch, D, H, W] intensity grid (upsampling_factor=1)
        offset_grid: [3, H, W] or [batch, 3, H, W] sub-pixel offsets (dx, dy, dz)
    """
    pixel_size_axial = opt.pixel_size_axial
    upsampling_factor = 1
    (H, W, D) = (opt.H, opt.W, opt.D)
    zshift = xyz_np[:, :, 2] - opt.zmin
    (batch_size, num_particles) = zshift.shape
    absolute_coords = getattr(opt, "absolute_coords", False)
    if absolute_coords:
        x_exact = xyz_np[:, :, 0] * upsampling_factor
        y_exact = xyz_np[:, :, 1] * upsampling_factor
    else:
        x_exact = (xyz_np[:, :, 0] + W / 2) * upsampling_factor
        y_exact = (xyz_np[:, :, 1] + H / 2) * upsampling_factor
    z_exact = zshift / pixel_size_axial
    xg = np.round(x_exact).astype("int")
    yg = np.round(y_exact).astype("int")
    zg = np.floor(z_exact).astype("int")
    dx = x_exact - xg
    dy = y_exact - yg
    dz = z_exact - zg - 0.5
    xg = np.clip(xg, 0, W - 1)
    yg = np.clip(yg, 0, H - 1)
    zg = np.clip(zg, 0, D - 1)
    (indX, indY, indZ) = (
        xg.flatten("F").tolist(),
        yg.flatten("F").tolist(),
        zg.flatten("F").tolist(),
    )
    dx_flat = dx.flatten("F")
    dy_flat = dy.flatten("F")
    dz_flat = dz.flatten("F")
    vals = torch.ones(batch_size * num_particles) * xyz_np[:, :, 3].squeeze()
    if batch_size > 1:
        indS = (
            np.kron(np.ones(num_particles), np.arange(0, batch_size, 1))
            .astype("int")
            .tolist()
        )
        ibool = torch.LongTensor([indS, indZ, indY, indX])
        boolean_grid = torch.sparse.FloatTensor(
            ibool, vals, torch.Size([batch_size, D, H, W])
        ).to_dense()
    else:
        ibool = torch.LongTensor([indZ, indY, indX])
        boolean_grid = torch.sparse.FloatTensor(
            ibool, vals, torch.Size([D, H, W])
        ).to_dense()
        boolean_grid = boolean_grid.type(torch.FloatTensor)
    if batch_size > 1:
        offset_grid = torch.zeros(batch_size, 3, H, W)
        count_grid = torch.zeros(batch_size, 1, H, W)
        for i in range(batch_size * num_particles):
            s = int(indS[i]) if batch_size > 1 else 0
            (y, x) = (indY[i], indX[i])
            offset_grid[s, 0, y, x] += dx_flat[i]
            offset_grid[s, 1, y, x] += dy_flat[i]
            offset_grid[s, 2, y, x] += dz_flat[i]
            count_grid[s, 0, y, x] += 1
        count_grid = torch.clamp(count_grid, min=1)
        offset_grid = offset_grid / count_grid
    else:
        offset_grid = torch.zeros(3, H, W)
        count_grid = torch.zeros(H, W)
        for i in range(batch_size * num_particles):
            (y, x) = (indY[i], indX[i])
            offset_grid[0, y, x] += dx_flat[i]
            offset_grid[1, y, x] += dy_flat[i]
            offset_grid[2, y, x] += dz_flat[i]
            count_grid[y, x] += 1
        count_grid = torch.clamp(count_grid, min=1)
        offset_grid[0] = offset_grid[0] / count_grid
        offset_grid[1] = offset_grid[1] / count_grid
        offset_grid[2] = offset_grid[2] / count_grid
        offset_grid = offset_grid.type(torch.FloatTensor)
    return (boolean_grid, offset_grid)
