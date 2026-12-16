import torch


class VariationalEnergyLoss:
    def __init__(self, electro_magnetic_pinn=None, L0=0.1, H0=800000.0, nu0=795774.715459):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self._L0 = L0
        self._H0 = H0
        self._nu0 = nu0

    @property
    def L0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.L0
        return self._L0

    @property
    def H0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.H0
        return self._H0

    @property
    def nu0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.nu0
        return self._nu0

    @property
    def B0(self):
        return self.H0 / self.nu0

    @property
    def E0(self):
        return self.H0 * self.B0

    def compute_pointwise_energy_terms(self, xy, A_z_star, domain, J_z, H_cx, H_cy):
        grad_Az = torch.autograd.grad(
            outputs=A_z_star,
            inputs=xy,
            grad_outputs=torch.ones_like(A_z_star),
            create_graph=True
        )[0]

        Bx_star = grad_Az[:, 1:2] * self.L0
        By_star = -grad_Az[:, 0:1] * self.L0
        B_mag_phys = torch.sqrt(Bx_star ** 2 + By_star ** 2 + 1e-16) * self.B0

        w_mag_phys = domain.evaluate_coenergy_density(xy, B_magnitude_tensor=B_mag_phys)
        w_mag_star = w_mag_phys / self.E0

        H_cx_star = H_cx / self.H0
        H_cy_star = H_cy / self.H0
        J_z_star = (J_z * self.L0) / self.H0

        source_work_star = J_z_star * A_z_star + (H_cx_star * Bx_star + H_cy_star * By_star)
        energy_density_star = w_mag_star - source_work_star
        return energy_density_star, w_mag_star, source_work_star

    def compute_domain_energy_functional(self, xy, A_z_star, domain, J_z, H_cx, H_cy):
        energy_density_star, w_mag_star, source_work_star = self.compute_pointwise_energy_terms(
            xy=xy, A_z_star=A_z_star, domain=domain, J_z=J_z, H_cx=H_cx, H_cy=H_cy
        )
        area_star = float(domain.section_area) / (self.L0 ** 2)
        domain_energy = area_star * torch.mean(energy_density_star)
        domain_coenergy = area_star * torch.mean(w_mag_star)
        domain_source_work = area_star * torch.mean(source_work_star)
        return domain_energy, domain_coenergy, domain_source_work
