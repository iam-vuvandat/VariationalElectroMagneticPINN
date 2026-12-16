import torch.nn as nn


class ModResNet(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_neurons, hidden_layers, activation_function):
        super().__init__()
        self.hidden_layers = int(hidden_layers)
        self.activation = activation_function

        self.u_layer = nn.Linear(input_dim, hidden_neurons)
        self.v_layer = nn.Linear(input_dim, hidden_neurons)

        self.z_layers = nn.ModuleList()
        self.z_layers.append(nn.Linear(input_dim, hidden_neurons))
        for _ in range(1, self.hidden_layers):
            self.z_layers.append(nn.Linear(hidden_neurons, hidden_neurons))

        self.out_layer = nn.Linear(hidden_neurons, output_dim)

    def forward(self, x):
        u = self.activation(self.u_layer(x))
        v = self.activation(self.v_layer(x))
        h = x
        for z_layer in self.z_layers:
            gate = self.activation(z_layer(h))
            h = (1.0 - gate) * u + gate * v
        return self.out_layer(h)
