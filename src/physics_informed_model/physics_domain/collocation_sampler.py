import torch
import numpy as np


class CollocationSampler:
    def __init__(self, electro_magnetic_pinn=None, device=None, seed=42, max_sampling_attempts=200):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.seed = seed
        self.max_sampling_attempts = max_sampling_attempts
        self.sobol_engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=self.seed)
        if device is not None:
            self.device = device
        elif electro_magnetic_pinn is not None and hasattr(electro_magnetic_pinn, 'computation_device'):
            self.device = electro_magnetic_pinn.computation_device
        else:
            self.device = torch.device('cuda')

    def _draw_sobol_box(self, count, x_min, x_max, y_min, y_max):
        uv = self.sobol_engine.draw(count).to(device=self.device, dtype=torch.float32)
        pts = torch.empty_like(uv)
        pts[:, 0] = uv[:, 0] * (x_max - x_min) + x_min
        pts[:, 1] = uv[:, 1] * (y_max - y_min) + y_min
        return pts

    def sample_domain_interior_points(self, domain_object, bounding_box, number_of_points):
        if number_of_points <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        if domain_object.geometry_config.outline is None or len(domain_object.geometry_config.outline) < 3:
            raise ValueError(f"Domain '{domain_object.domain_name}' has an invalid outline.")
        if domain_object.section_area <= 1e-12:
            raise ValueError(f"Domain '{domain_object.domain_name}' has zero section area.")

        outline = np.array(domain_object.geometry_config.outline)
        x_min, x_max = float(np.min(outline[:, 0])), float(np.max(outline[:, 0]))
        y_min, y_max = float(np.min(outline[:, 1])), float(np.max(outline[:, 1]))

        if x_max <= x_min or y_max <= y_min:
            raise ValueError(f"Degenerate bounding box for domain '{domain_object.domain_name}'.")

        collected_points = []
        collected_count = 0
        pool_size = max(number_of_points * 4, 500)
        attempts = 0

        while collected_count < number_of_points:
            if attempts >= self.max_sampling_attempts:
                raise RuntimeError(
                    f"Exceeded maximum sampling attempts ({self.max_sampling_attempts}) for domain '{domain_object.domain_name}'."
                )
            attempts += 1
            points_pool = self._draw_sobol_box(pool_size, x_min, x_max, y_min, y_max)
            sdf = domain_object.compute_signed_distance_field(points_pool).view(-1)
            inside_mask = sdf <= 0.0

            if inside_mask.any():
                valid = points_pool[inside_mask]
                collected_points.append(valid)
                collected_count += valid.shape[0]

        pts = torch.cat(collected_points, dim=0)[:number_of_points, :]
        return pts

    def _sample_air_box(self, simulation_domain_object, target_count, x_min, x_max, y_min, y_max):
        if target_count <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)
        collected_points = []
        collected_count = 0
        pool_size = max(target_count * 2, 1000)
        attempts = 0
        while collected_count < target_count:
            if attempts >= self.max_sampling_attempts:
                raise RuntimeError(
                    f"Exceeded maximum sampling attempts ({self.max_sampling_attempts}) for the background domain."
                )
            attempts += 1
            points_pool = self._draw_sobol_box(pool_size, x_min, x_max, y_min, y_max)
            global_sdf = simulation_domain_object.compute_global_signed_distance_field(points_pool).view(-1)
            air_mask = global_sdf > 0.0
            if air_mask.any():
                valid = points_pool[air_mask]
                collected_points.append(valid)
                collected_count += valid.shape[0]
        return torch.cat(collected_points, dim=0)[:target_count, :]

    def sample_background_interior_points(self, simulation_domain_object, number_of_points):
        if number_of_points <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        x_min, x_max = simulation_domain_object.x_boundaries_tuple
        y_min, y_max = simulation_domain_object.y_boundaries_tuple
        if x_max <= x_min or y_max <= y_min:
            raise ValueError("Invalid bounding box in SimulationDomain.")

        return self._sample_air_box(simulation_domain_object, number_of_points, x_min, x_max, y_min, y_max)

    def sample_outer_boundary_points(self, simulation_domain_object, override_count=None):
        boundary_obj = getattr(simulation_domain_object, 'boundary', None)
        if boundary_obj is None:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        if override_count is not None:
            if int(override_count) <= 0:
                return torch.empty((0, 2), dtype=torch.float32, device=self.device)
            orig_count = boundary_obj.training_config.number_of_boundary_points
            try:
                boundary_obj.training_config.number_of_boundary_points = int(override_count)
                pts = boundary_obj.sample_boundary_points(device=self.device)
            finally:
                boundary_obj.training_config.number_of_boundary_points = orig_count
            return pts

        return boundary_obj.sample_boundary_points(device=self.device)

    def generate_all_domain_points(self, simulation_domain_object=None):
        if simulation_domain_object is None:
            simulation_domain_object = self.electro_magnetic_pinn.simulation_domain_engine_instance

        domains_data = {
            "domains": {},
            "boundary_points": self.sample_outer_boundary_points(simulation_domain_object)
        }
        bb = (simulation_domain_object.x_boundaries_tuple, simulation_domain_object.y_boundaries_tuple)

        for domain in simulation_domain_object.domains_list:
            mult = float(getattr(domain.training_config, 'sampling_density_multiplier', 1.0))
            base_interior = int(domain.training_config.number_of_interior_points)
            actual_interior = int(round(base_interior * mult)) if base_interior > 0 else 0

            if getattr(domain, 'domain_name', '') == 'background':
                interior_pts = self.sample_background_interior_points(simulation_domain_object, actual_interior)
            else:
                interior_pts = self.sample_domain_interior_points(domain, bb, actual_interior)

            key = 'background' if getattr(domain, 'domain_name', '') == 'background' else f'domain_{domain.domain_id}'
            domains_data["domains"][key] = {
                "domain_object": domain,
                "interior_points": interior_pts.detach().clone().requires_grad_(True)
            }

        return domains_data

    def get_training_points_count(self, domains_data=None):
        from physics_domain.get_training_points_count import get_training_points_count
        return get_training_points_count(self, domains_data=domains_data)
