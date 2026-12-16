import torch.nn as nn


def _initialize_weights(self):
    for module in self.network.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)
