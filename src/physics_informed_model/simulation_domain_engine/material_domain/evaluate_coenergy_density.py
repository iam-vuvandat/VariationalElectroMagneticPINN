import torch
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def precompute_bh_coenergy_table(self):
    bh_data = getattr(self.physics_config, 'bh_curve_data', None)
    if not isinstance(bh_data, (list, tuple)) or len(bh_data) != 2:
        self.bh_b_tensor = None
        self.bh_h_tensor = None
        self.bh_w_tensor = None
        return

    b_vals = [float(v) for v in bh_data[0]]
    h_vals = [float(v) for v in bh_data[1]]
    w_vals = [0.0]
    for i in range(len(b_vals) - 1):
        db = b_vals[i + 1] - b_vals[i]
        dw = 0.5 * (h_vals[i] + h_vals[i + 1]) * db
        w_vals.append(w_vals[-1] + dw)

    device = self.outline_tensor.device if self.outline_tensor is not None else torch.device('cpu')
    self.bh_b_tensor = torch.tensor(b_vals, dtype=torch.float32, device=device)
    self.bh_h_tensor = torch.tensor(h_vals, dtype=torch.float32, device=device)
    self.bh_w_tensor = torch.tensor(w_vals, dtype=torch.float32, device=device)


def evaluate_coenergy_density(self, points_tensor, B_magnitude_tensor, is_nonlinear=None):
    if is_nonlinear is None:
        is_nonlinear = getattr(self.physics_config, 'is_nonlinear', False)

    if not is_nonlinear:
        mu_r = float(getattr(self.physics_config, 'relative_permeability', 1.0))
        const_nu = VACUUM_RELUCTIVITY / max(mu_r, 1e-6)
        return 0.5 * const_nu * (B_magnitude_tensor ** 2)

    if getattr(self, 'bh_b_tensor', None) is None:
        self._precompute_bh_coenergy_table()

    if self.bh_b_tensor is None:
        raise ValueError(f"Domain '{self.domain_name}' is missing valid bh_curve_data.")

    device = points_tensor.device
    dtype = points_tensor.dtype
    b_pts = self.bh_b_tensor.to(device=device, dtype=dtype)
    h_pts = self.bh_h_tensor.to(device=device, dtype=dtype)
    w_pts = self.bh_w_tensor.to(device=device, dtype=dtype)

    b_flat = B_magnitude_tensor.view(-1)
    indices = torch.bucketize(b_flat, b_pts, right=True) - 1
    indices = torch.clamp(indices, 0, len(b_pts) - 2)

    b0, b1 = b_pts[indices], b_pts[indices + 1]
    h0, h1 = h_pts[indices], h_pts[indices + 1]
    w0 = w_pts[indices]

    slope = (h1 - h0) / (b1 - b0 + 1e-12)
    db = torch.clamp(b_flat - b0, min=0.0)
    w_interp = w0 + h0 * db + 0.5 * slope * (db ** 2)

    b_max = b_pts[-1]
    h_max = h_pts[-1]
    w_max = w_pts[-1]
    db_sat = torch.clamp(b_flat - b_max, min=0.0)
    w_sat = w_max + h_max * db_sat + 0.5 * VACUUM_RELUCTIVITY * (db_sat ** 2)

    w_total = torch.where(b_flat > b_max, w_sat, w_interp)
    return w_total.view(-1, 1)
