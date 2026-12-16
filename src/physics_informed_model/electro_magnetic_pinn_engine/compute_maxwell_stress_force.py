import torch
import numpy as np
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def compute_maxwell_stress_force(pinn_instance, segments, points_per_segment=200):
    device = getattr(pinn_instance, 'computation_device', torch.device('cuda'))
    total_fx = 0.0
    total_fy = 0.0

    for seg in segments:
        p0 = np.asarray(seg[0], dtype=np.float64)
        p1 = np.asarray(seg[1], dtype=np.float64)
        vec = p1 - p0
        seg_len = float(np.linalg.norm(vec))
        if seg_len <= 1e-12:
            continue

        tangent = vec / seg_len
        normal = np.array([tangent[1], -tangent[0]], dtype=np.float64)

        n_pts = max(int(points_per_segment), 2)
        ds = seg_len / float(n_pts)
        u = (np.arange(n_pts, dtype=np.float64) + 0.5) / float(n_pts)
        pts_np = p0[None, :] + u[:, None] * vec[None, :]

        pts_tensor = torch.tensor(pts_np, dtype=torch.float32, device=device)
        _, bx_np, by_np = pinn_instance.evaluate_fields(pts_tensor, return_numpy=True)
        bx = bx_np.reshape(-1).astype(np.float64)
        by = by_np.reshape(-1).astype(np.float64)

        bn = bx * normal[0] + by * normal[1]
        b_sq = bx * bx + by * by

        tx = VACUUM_RELUCTIVITY * (bn * bx - 0.5 * b_sq * normal[0])
        ty = VACUUM_RELUCTIVITY * (bn * by - 0.5 * b_sq * normal[1])

        total_fx += float(np.sum(tx) * ds)
        total_fy += float(np.sum(ty) * ds)

    return total_fx, total_fy
