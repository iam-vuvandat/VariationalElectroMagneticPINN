import math
import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace


TWO_PI = 2.0 * math.pi


class VariationalXPINNArchitecture(nn.Module):
    def __init__(self, electro_magnetic_pinn, input_dim=2, output_dim=1, domain_scale=None):
        super().__init__()
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.input_dim = input_dim
        self.output_dim = output_dim

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        self.domain_scale = domain_scale if domain_scale is not None else sim_domain.L0

        self.networks = nn.ModuleDict()
        self.nu_networks = nn.ModuleDict()
        self.domain_map = {}
        self.key_alias_map = {}
        self.nu_domain_map = {}
        self.nu_key_alias_map = {}

        self.domain_count = sim_domain.get_domain_count()
        for domain in sim_domain.domains_list:
            d_name = getattr(domain, "domain_name", "")
            net_key = "background" if d_name == "background" else f"domain_{domain.domain_id}"

            self.domain_map[net_key] = domain
            self.key_alias_map[net_key] = net_key
            if d_name:
                self.key_alias_map[d_name] = net_key
            if getattr(domain, "domain_id", None) is not None:
                self.key_alias_map[f"domain_{domain.domain_id}"] = net_key

            config = domain.network_config
            actual_input_dim = self._setup_fourier(net_key, config, prefix="B_matrix")
            self.networks[net_key] = self._build_single_network(actual_input_dim, config)

            is_nonlinear = bool(getattr(domain.physics_config, "is_nonlinear", False))
            if net_key != "background" and is_nonlinear:
                self.nu_domain_map[net_key] = domain
                self.nu_key_alias_map[net_key] = net_key
                if d_name:
                    self.nu_key_alias_map[d_name] = net_key
                nu_config = getattr(
                    domain,
                    "nu_network_config",
                    SimpleNamespace(
                        hidden_layers=2,
                        hidden_neurons=32,
                        activation_function=nn.SiLU(),
                        fourier_features=False,
                        fourier_sigma=1.0,
                        fourier_mapping_size=32,
                    ),
                )
                actual_nu_input_dim = self._setup_fourier(net_key, nu_config, prefix="B_matrix_nu")
                self.nu_networks[net_key] = self._build_single_network(actual_nu_input_dim, nu_config)
                self._initialize_nu_network_constant(domain, net_key)

        self._initialize_weights()

    def _setup_fourier(self, net_key, config, prefix="B_matrix"):
        if not getattr(config, "fourier_features", False):
            return self.input_dim
        mode = str(getattr(config, "fourier_mode", "gaussian")).lower()
        if mode == "tensor_product":
            m = max(int(getattr(config, "fourier_harmonics", 2)), 1)
            return (2 * m + 1) * (2 * m + 1)
        mapping_size = int(getattr(config, "fourier_mapping_size", 128))
        sigma = float(getattr(config, "fourier_sigma", 1.0))
        b_mat = torch.randn((mapping_size, self.input_dim)) * sigma
        self.register_buffer(f"{prefix}_{net_key}", b_mat)
        return mapping_size * 2

    def _build_single_network(self, actual_input_dim, config):
        hidden_neurons = int(getattr(config, "hidden_neurons", 64))
        hidden_layers = int(getattr(config, "hidden_layers", 4))
        activation = getattr(config, "activation_function", nn.Tanh())

        layers = [nn.Linear(actual_input_dim, hidden_neurons), activation]
        for _ in range(1, hidden_layers):
            layers.append(nn.Linear(hidden_neurons, hidden_neurons))
            layers.append(activation)
        layers.append(nn.Linear(hidden_neurons, self.output_dim))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for network in self.networks.values():
            for module in network:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight)
                    nn.init.zeros_(module.bias)

    def _initialize_nu_network_constant(self, domain, net_key):
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        dummy_pts = torch.zeros((1, 2))
        nu_target_phys = domain.evaluate_reluctivity(dummy_pts, is_nonlinear=False).item()
        nu_target_star = max(nu_target_phys / sim_domain.nu0, 1e-6)
        target_raw = np.log(max(np.expm1(nu_target_star), 1e-12)) if nu_target_star < 20.0 else nu_target_star

        net = self.nu_networks[net_key]
        for module in net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=0.50)
                nn.init.zeros_(module.bias)
        last_linear = [m for m in net if isinstance(m, nn.Linear)][-1]
        nn.init.constant_(last_linear.bias, target_raw)

    def _encode_features(self, xy_norm, net_key, config, prefix="B_matrix"):
        if not getattr(config, "fourier_features", False):
            return xy_norm
        mode = str(getattr(config, "fourier_mode", "gaussian")).lower()
        if mode == "tensor_product":
            m = max(int(getattr(config, "fourier_harmonics", 2)), 1)
            x_val = xy_norm[:, 0:1]
            y_val = xy_norm[:, 1:2]
            bx = [torch.ones_like(x_val)]
            by = [torch.ones_like(y_val)]
            for k in range(1, m + 1):
                ang_x = math.pi * float(k) * x_val
                ang_y = math.pi * float(k) * y_val
                bx.extend([torch.cos(ang_x), torch.sin(ang_x)])
                by.extend([torch.cos(ang_y), torch.sin(ang_y)])
            bx_t = torch.cat(bx, dim=1)
            by_t = torch.cat(by, dim=1)
            return torch.einsum("bi,bj->bij", bx_t, by_t).reshape(xy_norm.shape[0], -1)
        b_mat = getattr(self, f"{prefix}_{net_key}", None)
        if b_mat is not None:
            proj = (TWO_PI * xy_norm) @ b_mat.T
            return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return xy_norm

    def _boundary_envelope(self, xy):
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        x_min, x_max = sim_domain.x_boundaries_tuple
        y_min, y_max = sim_domain.y_boundaries_tuple
        x_hat = (2.0 * xy[:, 0:1] - (x_max + x_min)) / max(x_max - x_min, 1e-12)
        y_hat = (2.0 * xy[:, 1:2] - (y_max + y_min)) / max(y_max - y_min, 1e-12)
        return (1.0 - x_hat ** 2) * (1.0 - y_hat ** 2)

    def forward_network(self, network_key, xy):
        actual_key = self.key_alias_map.get(network_key, network_key)
        if actual_key not in self.networks:
            raise ValueError(f"Sub-network '{network_key}' was not found in VariationalXPINNArchitecture.")

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        target_domain = self.domain_map.get(actual_key)
        xy_norm = xy / sim_domain.L0
        x_in = self._encode_features(xy_norm, actual_key, target_domain.network_config, prefix="B_matrix")
        out = self.networks[actual_key](x_in)

        boundary_obj = getattr(sim_domain, "boundary", None)
        hard_bc = bool(getattr(getattr(boundary_obj, "physics_config", None), "hard_boundary_condition", False))
        if hard_bc and actual_key == "background":
            pot_val_star = float(getattr(boundary_obj.physics_config, "potential_value", 0.0)) / max(sim_domain.A0, 1e-12)
            out = pot_val_star + self._boundary_envelope(xy) * out
        return out

    def forward_nu_network(self, network_key, xy):
        actual_key = self.key_alias_map.get(network_key, network_key)
        if actual_key not in self.nu_networks:
            return None

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        target_domain = self.domain_map.get(actual_key)
        nu_config = getattr(target_domain, "nu_network_config", None) if target_domain else None
        xy_norm = xy / sim_domain.L0
        if nu_config is not None:
            x_in = self._encode_features(xy_norm, actual_key, nu_config, prefix="B_matrix_nu")
        else:
            x_in = xy_norm
        raw_nu = self.nu_networks[actual_key](x_in)
        return torch.nn.functional.softplus(raw_nu) + 1e-6

    def forward(self, xy):
        return self.forward_network("background", xy)
