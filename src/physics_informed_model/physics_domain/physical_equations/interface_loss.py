import torch


class ALMInterfaceLoss:
    def __init__(self, electro_magnetic_pinn=None, rho=10.0):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.rho = float(rho)
        self.lagrange_multipliers = {}

    def _get_or_init_lambda(self, pair_key, num_points, device, dtype):
        lam = self.lagrange_multipliers.get(pair_key)
        if lam is None or lam.shape[0] != num_points or lam.device != device or lam.dtype != dtype:
            lam = torch.zeros((num_points, 1), device=device, dtype=dtype)
            self.lagrange_multipliers[pair_key] = lam
        return lam

    def reset_multipliers(self):
        self.lagrange_multipliers.clear()

    def compute_alm_pair_loss(self, pair_key, key_a, key_b, pts):
        if pts is None or pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device if pts is not None else "cpu")
            return zero, zero

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        az_a = model.forward_network(key_a, pts)
        az_b = model.forward_network(key_b, pts)
        diff = az_a - az_b

        lam = self._get_or_init_lambda(pair_key, pts.shape[0], pts.device, pts.dtype)
        t_cfg = getattr(self.electro_magnetic_pinn, "training_config", None)
        rho = float(getattr(t_cfg, "alm_rho", self.rho))

        alm_term = torch.mean(lam * diff + 0.5 * rho * (diff ** 2))
        mse_az = torch.mean(diff ** 2)
        return alm_term, mse_az

    @torch.no_grad()
    def update_lagrange_multipliers(self, domains_data):
        model = self.electro_magnetic_pinn.pinn_architecture_instance
        device = next(model.parameters()).device
        t_cfg = getattr(self.electro_magnetic_pinn, "training_config", None)
        rho = float(getattr(t_cfg, "alm_rho", self.rho))

        domains_dict = domains_data.get("domains", domains_data)
        shared_dict = domains_data.get("shared_interfaces", {})
        max_jump = 0.0

        for key, data in domains_dict.items():
            if key == "background":
                continue
            outer_pts = data.get("outer_surface_points", data.get("surface_points"))
            if outer_pts is None or outer_pts.shape[0] == 0:
                continue
            pts_dev = outer_pts.to(device)
            pair_key = f"{key}_vs_background"
            az_a = model.forward_network(key, pts_dev)
            az_b = model.forward_network("background", pts_dev)
            diff = az_a - az_b
            lam = self._get_or_init_lambda(pair_key, pts_dev.shape[0], pts_dev.device, pts_dev.dtype)
            lam.add_(rho * diff)
            max_jump = max(max_jump, float(torch.max(torch.abs(diff)).item()))

        for pair_key, pair_data in shared_dict.items():
            pts = pair_data.get("interface_points")
            if pts is None or pts.shape[0] == 0:
                continue
            pts_dev = pts.to(device)
            az_a = model.forward_network(pair_data["key_a"], pts_dev)
            az_b = model.forward_network(pair_data["key_b"], pts_dev)
            diff = az_a - az_b
            lam = self._get_or_init_lambda(pair_key, pts_dev.shape[0], pts_dev.device, pts_dev.dtype)
            lam.add_(rho * diff)
            max_jump = max(max_jump, float(torch.max(torch.abs(diff)).item()))

        return max_jump
