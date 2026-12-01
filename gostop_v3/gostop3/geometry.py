"""Oriented boxes and the separating-axis overlap test (after minisim/geometry.py)."""
import torch


def box_corners(cx, cy, yaw, length, width):
    """Corners of an oriented box, shape (..., 4, 2): front-left, front-right, rear-right, rear-left."""
    cx, cy, yaw, length, width = torch.broadcast_tensors(
        *[torch.as_tensor(v, dtype=torch.float32) for v in (cx, cy, yaw, length, width)])
    c, s = torch.cos(yaw), torch.sin(yaw)
    hl, hw = length / 2, width / 2
    px = torch.stack([hl, hl, -hl, -hl], -1)
    py = torch.stack([hw, -hw, -hw, hw], -1)
    x = cx[..., None] + c[..., None] * px - s[..., None] * py
    y = cy[..., None] + s[..., None] * px + c[..., None] * py
    return torch.stack([x, y], -1)


def _proj_radius(yaw, length, width, nx, ny):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return (length / 2) * (c * nx + s * ny).abs() + (width / 2) * (-s * nx + c * ny).abs()


def obb_overlap(ax, ay, ayaw, al, aw, bx, by, byaw, bl, bw):
    """Separating-axis test for two oriented boxes; bool tensor of the broadcast shape."""
    dx, dy = bx - ax, by - ay
    sep = None
    for yaw in (ayaw, byaw):
        c, s = torch.cos(yaw), torch.sin(yaw)
        for nx, ny in ((c, s), (-s, c)):
            gap = (dx * nx + dy * ny).abs() - (_proj_radius(ayaw, al, aw, nx, ny)
                                               + _proj_radius(byaw, bl, bw, nx, ny))
            sep = gap > 0 if sep is None else (sep | (gap > 0))
    return ~sep
