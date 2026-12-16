import torch
from types import SimpleNamespace
from simulation_domain_engine.boundary.build_boundary import build_boundary


class Boundary:
    build_boundary = build_boundary

    def __init__(self, simulation_domain=None, boundary_name="outer_boundary", boundary_type="dirichlet"):
        self.simulation_domain = simulation_domain
        self.boundary_name = boundary_name
        self.boundary_type = boundary_type

        self.geometry_config = SimpleNamespace(
            x_boundaries_tuple=(-0.05, 0.05),
            y_boundaries_tuple=(-0.05, 0.05),
            shape="box"
        )

        self.physics_config = SimpleNamespace(
            potential_value=0.0,
            hard_boundary_condition=True
        )

        self.training_config = SimpleNamespace(
            boundary_loss_weight=100.0,
            number_of_boundary_points=1000
        )

        self.bounding_box = None
        self.outline_tensor = None

    def sample_boundary_points(self, device=torch.device('cuda')):
        n_pts = int(self.training_config.number_of_boundary_points)
        if n_pts <= 0 or self.outline_tensor is None:
            return torch.empty((0, 2), dtype=torch.float32, device=device)

        outline = self.outline_tensor.to(device=device, dtype=torch.float32)
        edge_starts = outline
        edge_ends = torch.roll(edge_starts, shifts=-1, dims=0)
        edge_vectors = edge_ends - edge_starts
        edge_lengths = torch.sqrt(torch.sum(edge_vectors ** 2, dim=1))
        total_perimeter = torch.clamp(torch.sum(edge_lengths), min=1e-12)
        edge_probs = edge_lengths / total_perimeter

        sampled_edges = torch.multinomial(edge_probs, num_samples=n_pts, replacement=True)
        t_params = torch.rand((n_pts, 1), dtype=torch.float32, device=device)
        pts_sampled = edge_starts[sampled_edges] + t_params * edge_vectors[sampled_edges]
        return pts_sampled.detach().requires_grad_(True)
