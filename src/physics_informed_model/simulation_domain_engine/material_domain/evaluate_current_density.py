import torch


def evaluate_current_density(self, points_tensor):
    current_cfg = self.physics_config.current
    if callable(current_cfg):
        val = current_cfg(points_tensor)
        return val.view(-1, 1).to(device=points_tensor.device, dtype=points_tensor.dtype)
    j_val = float(current_cfg) / self.section_area if self.section_area > 0.0 else 0.0
    self.current_density = j_val
    return torch.full((points_tensor.shape[0], 1), j_val, dtype=points_tensor.dtype, device=points_tensor.device)
