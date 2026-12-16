import math
import torch

TWO_PI = 2.0 * math.pi


def _compute_hard_dirichlet_ansatz(sim_domain, xy, raw_output):
    boundary_obj = getattr(sim_domain, 'boundary', None)
    if boundary_obj is None:
        return raw_output

    b_type = str(getattr(boundary_obj, 'boundary_type', 'dirichlet')).lower()
    use_hard_bc = bool(getattr(boundary_obj.physics_config, 'hard_boundary_condition', True))
    if b_type != 'dirichlet' or not use_hard_bc:
        return raw_output

    x_min, x_max = sim_domain.x_boundaries_tuple
    y_min, y_max = sim_domain.y_boundaries_tuple
    dx = max(x_max - x_min, 1e-12)
    dy = max(y_max - y_min, 1e-12)

    u_x = (xy[:, 0:1] - x_min) / dx
    u_y = (xy[:, 1:2] - y_min) / dy
    envelope = 16.0 * u_x * (1.0 - u_x) * u_y * (1.0 - u_y)

    pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
    return pot_val_star + envelope * raw_output


def forward(self, xy):
    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    xy_normalized = xy / sim_domain.L0
    config = self.network_config

    if getattr(config, 'fourier_features', False):
        B_matrix = getattr(self, 'B_matrix', None)
        if B_matrix is not None:
            projected = (TWO_PI * xy_normalized) @ B_matrix.T
            x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        else:
            x_input = xy_normalized
    else:
        x_input = xy_normalized

    raw_output = self.network(x_input)
    return _compute_hard_dirichlet_ansatz(sim_domain, xy, raw_output)
