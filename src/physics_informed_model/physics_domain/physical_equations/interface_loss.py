import torch


class InterfaceLoss:
    def __init__(self, electro_magnetic_pinn=None):
        self.electro_magnetic_pinn = electro_magnetic_pinn

    def compute_pointwise_potential_continuity(self, key_a, key_b, pts):
        if pts.shape[0] == 0:
            return torch.empty((0, 1), device=pts.device, dtype=pts.dtype)

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        Az_a = model.forward_network(key_a, pts)
        Az_b = model.forward_network(key_b, pts)
        return (Az_a - Az_b) ** 2

    def compute_pair_potential_loss(self, key_a, domain_a, key_b, domain_b, pts):
        if pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device)
            return zero, zero

        err_val = self.compute_pointwise_potential_continuity(key_a, key_b, pts)
        loss_val = torch.mean(err_val)

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            w_az = 0.5 * (
                float(getattr(domain_a.training_config, 'interface_potential_weight', 10.0))
                + float(getattr(domain_b.training_config, 'interface_potential_weight', 10.0))
            )
        else:
            w_az = float(getattr(domain_a.training_config, 'interface_potential_weight', 10.0))

        return w_az * loss_val, loss_val
