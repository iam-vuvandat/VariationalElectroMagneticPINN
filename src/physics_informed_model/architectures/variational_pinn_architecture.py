import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .build_single_network import _build_single_network
from .initialize_weights import _initialize_weights
from .forward import forward, TWO_PI


class VariationalPINNArchitecture(nn.Module):
    _build_single_network = _build_single_network
    _initialize_weights = _initialize_weights
    forward = forward

    def __init__(self, electro_magnetic_pinn, input_dim=2, output_dim=1, domain_scale=None):
        super().__init__()

        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.input_dim = input_dim
        self.output_dim = output_dim

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        self.domain_scale = domain_scale if domain_scale is not None else sim_domain.L0
        self.network_config = self.electro_magnetic_pinn.network_config

        if getattr(self.network_config, 'fourier_features', False):
            f_mode = str(getattr(self.network_config, 'fourier_mode', 'tensor_product')).lower()
            if f_mode == 'tensor_product':
                harmonics = int(getattr(self.network_config, 'fourier_harmonics', 3))
                base_input_dim = (2 * harmonics + 1) ** 2
            else:
                base_input_dim = self.network_config.fourier_mapping_size * 2
                B_mat = torch.randn((self.network_config.fourier_mapping_size, self.input_dim)) * self.network_config.fourier_sigma
                self.register_buffer('B_matrix', B_mat)
        else:
            base_input_dim = self.input_dim

        num_mat_domains = sum(
            1 for d in sim_domain.domains_list
            if getattr(d, 'domain_name', '') != 'background'
            and bool(getattr(getattr(d, 'geometry_config', None), 'use_in_sdf_features', True))
        )
        if getattr(self.network_config, 'use_sdf_features', False) and num_mat_domains > 0:
            sdf_mode = str(getattr(self.network_config, 'sdf_feature_mode', 'both')).lower()
            per_dom_dim = 2 if sdf_mode == 'both' else 1
            sdf_input_dim = num_mat_domains * per_dom_dim
        else:
            sdf_input_dim = 0

        actual_input_dim = base_input_dim + sdf_input_dim
        self.network = self._build_single_network(actual_input_dim, self.network_config)
        self._initialize_weights()

        self.nu_networks = nn.ModuleDict()
        self.nu_domain_map = {}
        self.nu_key_alias_map = {}

        for domain in sim_domain.domains_list:
            d_name = getattr(domain, 'domain_name', '')
            if d_name == 'background':
                continue
            if not getattr(domain.physics_config, 'is_nonlinear', False):
                continue

            net_key = f'domain_{domain.domain_id}'
            self.nu_domain_map[net_key] = domain
            self.nu_key_alias_map[net_key] = net_key
            if d_name:
                self.nu_key_alias_map[d_name] = net_key

            nu_cfg = getattr(domain, 'nu_network_config', None)
            if nu_cfg is None:
                from types import SimpleNamespace
                nu_cfg = SimpleNamespace(
                    architecture_type="mlp",
                    hidden_layers=2,
                    hidden_neurons=32,
                    activation_function=nn.SiLU(),
                    fourier_features=False,
                    fourier_sigma=1.0,
                    fourier_mapping_size=32
                )
                domain.nu_network_config = nu_cfg

            if getattr(nu_cfg, 'fourier_features', False):
                nu_in_dim = nu_cfg.fourier_mapping_size * 2
                nu_b_mat = torch.randn((nu_cfg.fourier_mapping_size, self.input_dim)) * nu_cfg.fourier_sigma
                self.register_buffer(f'B_matrix_nu_{net_key}', nu_b_mat)
            else:
                nu_in_dim = self.input_dim

            nu_net = self._build_single_network(nu_in_dim, nu_cfg)
            self._initialize_nu_network_constant(nu_net, domain, sim_domain)
            self.nu_networks[net_key] = nu_net

    def _initialize_nu_network_constant(self, nu_net, domain, sim_domain):
        mu_init = max(float(getattr(domain.physics_config, 'relative_permeability', 1.0)), 1e-6)
        nu_init_phys = sim_domain.nu0 / mu_init
        nu_target_star = max(nu_init_phys / sim_domain.nu0, 1e-6)

        if nu_target_star < 20.0:
            raw_bias = math.log(math.expm1(nu_target_star))
        else:
            raw_bias = nu_target_star

        linear_layers = [m for m in nu_net.modules() if isinstance(m, nn.Linear)]
        for idx, layer in enumerate(linear_layers):
            nn.init.xavier_normal_(layer.weight, gain=0.50)
            if idx < len(linear_layers) - 1:
                nn.init.zeros_(layer.bias)
            else:
                nn.init.constant_(layer.bias, raw_bias)

    def forward_nu_network(self, network_key, xy):
        actual_key = self.nu_key_alias_map.get(network_key, network_key)
        if actual_key not in self.nu_networks:
            raise ValueError(f"Auxiliary reluctivity network '{network_key}' was not found.")

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        xy_normalized = xy / sim_domain.L0
        target_domain = self.nu_domain_map[actual_key]
        nu_cfg = target_domain.nu_network_config

        if getattr(nu_cfg, 'fourier_features', False):
            b_mat = getattr(self, f'B_matrix_nu_{actual_key}', None)
            if b_mat is not None:
                projected = (TWO_PI * xy_normalized) @ b_mat.T
                x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
            else:
                x_input = xy_normalized
        else:
            x_input = xy_normalized

        raw_nu = self.nu_networks[actual_key](x_input)
        return F.softplus(raw_nu) + 1e-6
