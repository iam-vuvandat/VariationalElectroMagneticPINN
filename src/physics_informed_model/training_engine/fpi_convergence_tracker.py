import torch


class FPIConvergenceTracker:
    def __init__(self, electro_magnetic_pinn):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.eval_points_by_domain = {}
        self.prev_nu_star = {}
        self.prev_mu_r = {}
        self.history = []
        self._initialize_eval_points()

    def _initialize_eval_points(self):
        pinn = self.electro_magnetic_pinn
        arch = pinn.pinn_architecture_instance
        sampler = pinn.collocation_sampler_instance
        sim_domain = pinn.simulation_domain_engine_instance
        n_pts = int(getattr(pinn.training_config, 'fpi_eval_points_per_domain', 2000))
        bb = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)

        if arch is None or not hasattr(arch, 'nu_domain_map'):
            return

        for net_key, domain in arch.nu_domain_map.items():
            pts = sampler.sample_domain_interior_points(domain, bb, n_pts)
            self.eval_points_by_domain[net_key] = pts.detach()

    def snapshot_before_fpi_step(self):
        arch = self.electro_magnetic_pinn.pinn_architecture_instance
        if arch is None or not hasattr(arch, 'nu_networks'):
            return

        with torch.no_grad():
            for net_key, pts in self.eval_points_by_domain.items():
                if net_key in arch.nu_networks and pts.shape[0] > 0:
                    nu_star = arch.forward_nu_network(net_key, pts)
                    self.prev_nu_star[net_key] = nu_star.detach().clone()
                    self.prev_mu_r[net_key] = (1.0 / torch.clamp(nu_star, min=1e-8)).detach().clone()

    def evaluate_after_fpi_step(self, f_iter, fit_metrics):
        pinn = self.electro_magnetic_pinn
        arch = pinn.pinn_architecture_instance
        t_cfg = pinn.training_config

        rel_l2_nu_max = 0.0
        rel_l2_mu_max = 0.0

        with torch.no_grad():
            for net_key, pts in self.eval_points_by_domain.items():
                if net_key not in arch.nu_networks or net_key not in self.prev_nu_star:
                    continue
                nu_curr = arch.forward_nu_network(net_key, pts)
                mu_curr = 1.0 / torch.clamp(nu_curr, min=1e-8)

                nu_prev = self.prev_nu_star[net_key]
                mu_prev = self.prev_mu_r[net_key]

                err_nu = float((torch.norm(nu_curr - nu_prev) / (torch.norm(nu_prev) + 1e-12)).item())
                err_mu = float((torch.norm(mu_curr - mu_prev) / (torch.norm(mu_prev) + 1e-12)).item())

                rel_l2_nu_max = max(rel_l2_nu_max, err_nu)
                rel_l2_mu_max = max(rel_l2_mu_max, err_mu)

        metric_name = str(getattr(t_cfg, 'fpi_convergence_metric', 'mu_r')).lower()
        if metric_name == 'nu_star':
            metric_val = rel_l2_nu_max
        elif metric_name == 'max_diff':
            metric_val = float(fit_metrics.get('max_nu_diff', 0.0))
        else:
            metric_val = rel_l2_mu_max

        fpi_tol = float(getattr(t_cfg, 'fpi_tolerance', 1e-5))
        net_fit_tol = float(getattr(t_cfg, 'fpi_net_fit_tolerance', 1e-2))
        net_fit_err = max(
            float(fit_metrics.get('max_net_rel_l2_nu', 0.0)),
            float(fit_metrics.get('max_net_rel_l2_mu', 0.0))
        )
        net_fit_ok = net_fit_err < net_fit_tol
        converged = (f_iter > 0) and (metric_val < fpi_tol) and net_fit_ok

        record = {
            "f_iter": int(f_iter),
            "fpi_rel_l2_nu": rel_l2_nu_max,
            "fpi_rel_l2_mu": rel_l2_mu_max,
            "max_nu_diff": float(fit_metrics.get("max_nu_diff", 0.0)),
            "net_rel_l2_nu": float(fit_metrics.get("max_net_rel_l2_nu", 0.0)),
            "net_rel_l2_mu": float(fit_metrics.get("max_net_rel_l2_mu", 0.0)),
            "metric_name": metric_name,
            "metric_val": metric_val,
            "converged": converged
        }
        self.history.append(record)
        return record

    def evaluate_against_bh_reference(self):
        pinn = self.electro_magnetic_pinn
        arch = pinn.pinn_architecture_instance
        sim_domain = pinn.simulation_domain_engine_instance

        if arch is None or not hasattr(arch, 'nu_networks') or len(arch.nu_networks) == 0:
            return {}

        results = {}
        arch.eval()

        for net_key, pts_raw in self.eval_points_by_domain.items():
            domain = arch.nu_domain_map[net_key]
            pts = pts_raw.detach().clone().requires_grad_(True)
            if hasattr(arch, 'forward_network'):
                Az_star = arch.forward_network(net_key, pts)
            else:
                Az_star = arch(pts)

            grad_star = torch.autograd.grad(
                outputs=Az_star,
                inputs=pts,
                grad_outputs=torch.ones_like(Az_star),
                create_graph=False
            )[0]

            with torch.no_grad():
                Bx_star = grad_star[:, 1:2] * sim_domain.L0
                By_star = -grad_star[:, 0:1] * sim_domain.L0
                B_mag_phys = torch.sqrt(Bx_star ** 2 + By_star ** 2 + 1e-12) * sim_domain.B0

                nu_ref_star = domain.evaluate_reluctivity(
                    pts, B_magnitude_tensor=B_mag_phys, is_nonlinear=True
                ) / sim_domain.nu0
                nu_pred_star = arch.forward_nu_network(net_key, pts)

                mu_ref = 1.0 / torch.clamp(nu_ref_star, min=1e-8)
                mu_pred = 1.0 / torch.clamp(nu_pred_star, min=1e-8)

                rel_l2_nu = float((torch.norm(nu_pred_star - nu_ref_star) / (torch.norm(nu_ref_star) + 1e-12)).item())
                rel_l2_mu = float((torch.norm(mu_pred - mu_ref) / (torch.norm(mu_ref) + 1e-12)).item())

                results[net_key] = {
                    "domain_name": domain.domain_name,
                    "rel_l2_nu": rel_l2_nu,
                    "rel_l2_mu": rel_l2_mu
                }
                print(
                    f"Post-FPI Reference Check [{domain.domain_name}]: "
                    f"rel_L2(nu*) = {rel_l2_nu:.3e}, rel_L2(mu_r) = {rel_l2_mu:.3e}"
                )

        arch.train()
        return results

    def state_dict(self):
        return {
            "eval_points_by_domain": {k: v.detach().cpu() for k, v in self.eval_points_by_domain.items()},
            "prev_nu_star": {k: v.detach().cpu() for k, v in self.prev_nu_star.items()},
            "prev_mu_r": {k: v.detach().cpu() for k, v in self.prev_mu_r.items()},
            "history": list(self.history)
        }

    def load_state_dict(self, state):
        if not state:
            return
        device = self.electro_magnetic_pinn.computation_device
        self.eval_points_by_domain = {
            k: v.to(device) for k, v in state.get("eval_points_by_domain", {}).items()
        }
        self.prev_nu_star = {
            k: v.to(device) for k, v in state.get("prev_nu_star", {}).items()
        }
        self.prev_mu_r = {
            k: v.to(device) for k, v in state.get("prev_mu_r", {}).items()
        }
        self.history = list(state.get("history", []))
