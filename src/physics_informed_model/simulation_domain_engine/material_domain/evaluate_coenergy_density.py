import torch
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def _compute_fritsch_carlson_tangents(b_vals, h_vals):
    n = len(b_vals)
    if n < 2:
        return [0.0] * n
    if n == 2:
        slope = (h_vals[1] - h_vals[0]) / max(b_vals[1] - b_vals[0], 1e-12)
        return [slope, slope]

    h_step = [max(b_vals[i + 1] - b_vals[i], 1e-12) for i in range(n - 1)]
    delta = [(h_vals[i + 1] - h_vals[i]) / h_step[i] for i in range(n - 1)]

    m = [0.0] * n
    m[0] = delta[0]
    m[-1] = delta[-1]

    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            m[i] = 0.0
        else:
            m[i] = 0.5 * (delta[i - 1] + delta[i])

    for i in range(n - 1):
        if abs(delta[i]) <= 1e-15:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            alpha = m[i] / delta[i]
            beta = m[i + 1] / delta[i]
            hypot_ab = (alpha * alpha + beta * beta) ** 0.5
            if hypot_ab > 3.0:
                tau = 3.0 / hypot_ab
                m[i] = tau * alpha * delta[i]
                m[i + 1] = tau * beta * delta[i]

    return m


def precompute_bh_coenergy_table(self):
    bh_data = getattr(self.physics_config, 'bh_curve_data', None)
    if not isinstance(bh_data, (list, tuple)) or len(bh_data) != 2:
        self.bh_b_tensor = None
        self.bh_h_tensor = None
        self.bh_w_tensor = None
        self.bh_c0_tensor = None
        self.bh_c1_tensor = None
        self.bh_c2_tensor = None
        self.bh_c3_tensor = None
        return

    b_vals = [float(v) for v in bh_data[0]]
    h_vals = [float(v) for v in bh_data[1]]
    n = len(b_vals)
    m_vals = _compute_fritsch_carlson_tangents(b_vals, h_vals)

    c0_list = []
    c1_list = []
    c2_list = []
    c3_list = []
    w_vals = [0.0]

    for i in range(n - 1):
        dx = max(b_vals[i + 1] - b_vals[i], 1e-12)
        delta_i = (h_vals[i + 1] - h_vals[i]) / dx
        c0 = h_vals[i]
        c1 = m_vals[i]
        c2 = (3.0 * delta_i - 2.0 * m_vals[i] - m_vals[i + 1]) / dx
        c3 = (m_vals[i] + m_vals[i + 1] - 2.0 * delta_i) / (dx * dx)

        c0_list.append(c0)
        c1_list.append(c1)
        c2_list.append(c2)
        c3_list.append(c3)

        dw = (
            c0 * dx
            + 0.5 * c1 * (dx ** 2)
            + (1.0 / 3.0) * c2 * (dx ** 3)
            + 0.25 * c3 * (dx ** 4)
        )
        w_vals.append(w_vals[-1] + dw)

    device = self.outline_tensor.device if self.outline_tensor is not None else torch.device('cpu')
    self.bh_b_tensor = torch.tensor(b_vals, dtype=torch.float32, device=device)
    self.bh_h_tensor = torch.tensor(h_vals, dtype=torch.float32, device=device)
    self.bh_w_tensor = torch.tensor(w_vals, dtype=torch.float32, device=device)
    self.bh_c0_tensor = torch.tensor(c0_list, dtype=torch.float32, device=device)
    self.bh_c1_tensor = torch.tensor(c1_list, dtype=torch.float32, device=device)
    self.bh_c2_tensor = torch.tensor(c2_list, dtype=torch.float32, device=device)
    self.bh_c3_tensor = torch.tensor(c3_list, dtype=torch.float32, device=device)


def evaluate_coenergy_density(self, points_tensor, B_magnitude_tensor, is_nonlinear=None):
    if is_nonlinear is None:
        is_nonlinear = getattr(self.physics_config, 'is_nonlinear', False)

    if not is_nonlinear:
        mu_r = float(getattr(self.physics_config, 'relative_permeability', 1.0))
        const_nu = VACUUM_RELUCTIVITY / max(mu_r, 1e-6)
        return 0.5 * const_nu * (B_magnitude_tensor ** 2)

    if getattr(self, 'bh_b_tensor', None) is None or getattr(self, 'bh_c0_tensor', None) is None:
        self._precompute_bh_coenergy_table()

    if self.bh_b_tensor is None:
        raise ValueError(f"Domain '{self.domain_name}' is missing valid bh_curve_data.")

    device = points_tensor.device
    dtype = points_tensor.dtype
    b_pts = self.bh_b_tensor.to(device=device, dtype=dtype)
    h_pts = self.bh_h_tensor.to(device=device, dtype=dtype)
    w_pts = self.bh_w_tensor.to(device=device, dtype=dtype)

    b_flat = B_magnitude_tensor.view(-1)
    interp_mode = str(getattr(self.physics_config, 'bh_interpolation', 'cubic_spline')).lower()

    indices = torch.bucketize(b_flat, b_pts, right=True) - 1
    indices = torch.clamp(indices, 0, len(b_pts) - 2)

    b0 = b_pts[indices]
    w0 = w_pts[indices]
    db = torch.clamp(b_flat - b0, min=0.0)

    if interp_mode == 'linear':
        b1 = b_pts[indices + 1]
        h0, h1 = h_pts[indices], h_pts[indices + 1]
        slope = (h1 - h0) / (b1 - b0 + 1e-12)
        w_interp = w0 + h0 * db + 0.5 * slope * (db ** 2)
    else:
        c0 = self.bh_c0_tensor.to(device=device, dtype=dtype)[indices]
        c1 = self.bh_c1_tensor.to(device=device, dtype=dtype)[indices]
        c2 = self.bh_c2_tensor.to(device=device, dtype=dtype)[indices]
        c3 = self.bh_c3_tensor.to(device=device, dtype=dtype)[indices]
        db2 = db * db
        w_interp = (
            w0
            + c0 * db
            + 0.5 * c1 * db2
            + (1.0 / 3.0) * c2 * (db2 * db)
            + 0.25 * c3 * (db2 * db2)
        )

    b_max = b_pts[-1]
    h_max = h_pts[-1]
    w_max = w_pts[-1]
    db_sat = torch.clamp(b_flat - b_max, min=0.0)
    w_sat = w_max + h_max * db_sat + 0.5 * VACUUM_RELUCTIVITY * (db_sat ** 2)

    w_total = torch.where(b_flat > b_max, w_sat, w_interp)

    if b_pts.shape[0] >= 2 and b_pts[0].item() == 0.0 and b_pts[1].item() > 0.0:
        b_min = b_pts[1]
        nu_init = h_pts[1] / b_min
        w_low = 0.5 * nu_init * (b_flat ** 2)
        w_total = torch.where(b_flat < b_min, w_low, w_total)

    return w_total.view(-1, 1)
