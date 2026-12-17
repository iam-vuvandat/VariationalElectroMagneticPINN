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


def _compute_tensor_product_fourier_encoding(sim_domain, xy_normalized, harmonics):
    x_min, x_max = sim_domain.x_boundaries_tuple
    y_min, y_max = sim_domain.y_boundaries_tuple
    l0 = max(sim_domain.L0, 1e-12)
    lambda_x = max((x_max - x_min) / l0, 1e-12)
    lambda_y = max((y_max - y_min) / l0, 1e-12)

    x_bar = xy_normalized[:, 0:1]
    y_bar = xy_normalized[:, 1:2]

    ones = torch.ones_like(x_bar)
    phi_x_list = [ones]
    phi_y_list = [ones]

    for j in range(1, harmonics + 1):
        arg_x = (TWO_PI * float(j) * x_bar) / lambda_x
        arg_y = (TWO_PI * float(j) * y_bar) / lambda_y
        phi_x_list.append(torch.cos(arg_x))
        phi_x_list.append(torch.sin(arg_x))
        phi_y_list.append(torch.cos(arg_y))
        phi_y_list.append(torch.sin(arg_y))

    phi_x = torch.cat(phi_x_list, dim=-1)
    phi_y = torch.cat(phi_y_list, dim=-1)
    outer_prod = phi_x.unsqueeze(2) * phi_y.unsqueeze(1)
    return outer_prod.reshape(xy_normalized.shape[0], -1)


def _compute_sdf_features(sim_domain, xy, sdf_mode="both"):
    mat_domains = [
        d for d in sim_domain.domains_list
        if getattr(d, 'domain_name', '') != 'background'
        and bool(getattr(getattr(d, 'geometry_config', None), 'use_in_sdf_features', True))
    ]
    if not mat_domains:
        return None

    l0 = max(sim_domain.L0, 1e-12)
    mode = str(sdf_mode).lower()
    feats = []
    for dom in mat_domains:
        sdf_norm = dom.compute_signed_distance_field(xy).view(-1, 1) / l0
        if mode == "abs":
            feats.append(torch.abs(sdf_norm))
        elif mode == "signed":
            feats.append(sdf_norm)
        else:
            feats.append(sdf_norm)
            feats.append(torch.abs(sdf_norm))
    return torch.cat(feats, dim=-1)


def forward(self, xy):
    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    xy_normalized = xy / sim_domain.L0
    config = self.network_config

    if getattr(config, 'fourier_features', False):
        f_mode = str(getattr(config, 'fourier_mode', 'tensor_product')).lower()
        if f_mode == 'tensor_product':
            harmonics = int(getattr(config, 'fourier_harmonics', 3))
            x_input = _compute_tensor_product_fourier_encoding(sim_domain, xy_normalized, harmonics)
        else:
            B_matrix = getattr(self, 'B_matrix', None)
            if B_matrix is not None:
                projected = (TWO_PI * xy_normalized) @ B_matrix.T
                x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
            else:
                x_input = xy_normalized
    else:
        x_input = xy_normalized

    if getattr(config, 'use_sdf_features', False):
        sdf_mode = getattr(config, 'sdf_feature_mode', 'both')
        sdf_feats = _compute_sdf_features(sim_domain, xy, sdf_mode=sdf_mode)
        if sdf_feats is not None:
            x_input = torch.cat([x_input, sdf_feats], dim=-1)

    raw_output = self.network(x_input)
    return _compute_hard_dirichlet_ansatz(sim_domain, xy, raw_output)
