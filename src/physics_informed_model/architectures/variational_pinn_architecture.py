import torch
import torch.nn as nn

from .build_single_network import _build_single_network
from .initialize_weights import _initialize_weights
from .forward import forward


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
                actual_input_dim = (2 * harmonics + 1) ** 2
            else:
                actual_input_dim = self.network_config.fourier_mapping_size * 2
                B_mat = torch.randn((self.network_config.fourier_mapping_size, self.input_dim)) * self.network_config.fourier_sigma
                self.register_buffer('B_matrix', B_mat)
        else:
            actual_input_dim = self.input_dim

        self.network = self._build_single_network(actual_input_dim, self.network_config)
        self._initialize_weights()
