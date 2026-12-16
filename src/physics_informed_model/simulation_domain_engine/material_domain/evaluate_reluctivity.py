import torch
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def evaluate_reluctivity(self, points_tensor, B_magnitude_tensor=None, is_nonlinear=None):
    if is_nonlinear is None:
        is_nonlinear = getattr(self.physics_config, 'is_nonlinear', False)

    if not is_nonlinear:
        mu_r = float(getattr(self.physics_config, 'relative_permeability', 1.0))
        const_nu = VACUUM_RELUCTIVITY / max(mu_r, 1e-6)
        return torch.full(
            (points_tensor.shape[0], 1),
            const_nu,
            dtype=points_tensor.dtype,
            device=points_tensor.device
        )

    if getattr(self, 'bh_b_tensor', None) is None or getattr(self, 'bh_c0_tensor', None) is None:
        self._precompute_bh_coenergy_table()

    if self.bh_b_tensor is not None:
        device = points_tensor.device
        dtype = points_tensor.dtype
        b_pts = self.bh_b_tensor.to(device=device, dtype=dtype)
        h_pts = self.bh_h_tensor.to(device=device, dtype=dtype)

        if B_magnitude_tensor is None:
            B_magnitude_tensor = torch.zeros(
                (points_tensor.shape[0], 1),
                dtype=dtype,
                device=device
            )

        b_flat = B_magnitude_tensor.view(-1)
        interp_mode = str(getattr(self.physics_config, 'bh_interpolation', 'cubic_spline')).lower()

        indices = torch.bucketize(b_flat, b_pts, right=True) - 1
        indices = torch.clamp(indices, 0, len(b_pts) - 2)

        b0 = b_pts[indices]
        db = torch.clamp(b_flat - b0, min=0.0)

        if interp_mode == 'linear':
            b1 = b_pts[indices + 1]
            h0, h1 = h_pts[indices], h_pts[indices + 1]
            t = db / (b1 - b0 + 1e-12)
            h_interp = h0 + t * (h1 - h0)
        else:
            c0 = self.bh_c0_tensor.to(device=device, dtype=dtype)[indices]
            c1 = self.bh_c1_tensor.to(device=device, dtype=dtype)[indices]
            c2 = self.bh_c2_tensor.to(device=device, dtype=dtype)[indices]
            c3 = self.bh_c3_tensor.to(device=device, dtype=dtype)[indices]
            db2 = db * db
            h_interp = c0 + c1 * db + c2 * db2 + c3 * (db2 * db)

        h_sat = h_pts[-1] + VACUUM_RELUCTIVITY * (b_flat - b_pts[-1])
        h_eff = torch.where(b_flat > b_pts[-1], h_sat, h_interp)

        nu_zero = h_pts[1] / max(b_pts[1].item(), 1e-12)
        if b_pts.shape[0] >= 2 and b_pts[0].item() == 0.0 and b_pts[1].item() > 0.0:
            nu_tensor = torch.where(b_flat >= b_pts[1], h_eff / torch.clamp(b_flat, min=1e-7), nu_zero)
        else:
            nu_tensor = torch.where(b_flat > 1e-7, h_eff / torch.clamp(b_flat, min=1e-7), nu_zero)
        return nu_tensor.view(-1, 1)

    raise ValueError(f"Domain '{self.domain_name}' is missing valid bh_curve_data.")
