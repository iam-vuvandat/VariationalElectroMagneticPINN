import torch.nn as nn
from .modresnet import ModResNet


def _build_single_network(self, actual_input_dim, network_config):
    arch_type = str(getattr(network_config, 'architecture_type', 'modresnet')).lower()
    hidden_neurons = network_config.hidden_neurons
    hidden_layers = network_config.hidden_layers
    activation = network_config.activation_function

    if arch_type == 'modresnet':
        return ModResNet(
            input_dim=actual_input_dim,
            output_dim=self.output_dim,
            hidden_neurons=hidden_neurons,
            hidden_layers=hidden_layers,
            activation_function=activation
        )

    layers = []
    layers.append(nn.Linear(actual_input_dim, hidden_neurons))
    layers.append(activation)

    for _ in range(1, hidden_layers):
        layers.append(nn.Linear(hidden_neurons, hidden_neurons))
        layers.append(activation)

    layers.append(nn.Linear(hidden_neurons, self.output_dim))
    return nn.Sequential(*layers)
