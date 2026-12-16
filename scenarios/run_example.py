import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "physics_informed_model"))

from electro_magnetic_pinn import ElectroMagneticPINN


def main():
    pinn = ElectroMagneticPINN()
    sim = pinn.simulation_domain_engine_instance

    sim.physics_config.auto_scale = True
    sim.boundary.physics_config.potential_value = 0.0
    sim.boundary.physics_config.hard_boundary_condition = True

    core_outline = [
        [-0.02, -0.02],
        [0.02, -0.02],
        [0.02, 0.02],
        [-0.02, 0.02]
    ]
    core_hole = [
        [-0.01, -0.01],
        [0.01, -0.01],
        [0.01, 0.01],
        [-0.01, 0.01]
    ]
    core = sim.create_material_domain(
        domain_name="iron_core",
        material_name="steel_1008",
        outline=core_outline,
        holes=[core_hole]
    )
    core.network_config.fourier_features = False
    core.training_config.number_of_interior_points = 4000
    core.training_config.number_of_surface_points = 1000
    core.training_config.interface_potential_weight = 50.0

    coil_left = sim.create_material_domain(
        domain_name="coil_left",
        material_name="copper",
        outline=[
            [-0.009, -0.008],
            [-0.003, -0.008],
            [-0.003, 0.008],
            [-0.009, 0.008]
        ]
    )
    coil_left.network_config.fourier_features = False
    coil_left.physics_config.current = 1500.0
    coil_left.training_config.number_of_interior_points = 1500
    coil_left.training_config.number_of_surface_points = 600
    coil_left.training_config.interface_potential_weight = 50.0

    coil_right = sim.create_material_domain(
        domain_name="coil_right",
        material_name="copper",
        outline=[
            [0.003, -0.008],
            [0.009, -0.008],
            [0.009, 0.008],
            [0.003, 0.008]
        ]
    )
    coil_right.network_config.fourier_features = False
    coil_right.physics_config.current = -1500.0
    coil_right.training_config.number_of_interior_points = 1500
    coil_right.training_config.number_of_surface_points = 600
    coil_right.training_config.interface_potential_weight = 50.0

    bg = sim.build_background_domain()
    bg.network_config.fourier_features = False
    bg.training_config.number_of_interior_points = 6000

    pinn.training_config.number_of_adam_epochs = 3000
    pinn.training_config.adam_learning_rate = 1e-3
    pinn.training_config.adam_eta_min = 1e-6
    pinn.sampler_config.dynamic_resampling = True
    pinn.sampler_config.resample_interval = 200

    pinn.execute_training_process()
    pinn.save_checkpoint("variational_pinn_checkpoint.pkl")
    pinn.plot_fields(resolution=180, save_path="variational_fields.png", show=False)


if __name__ == "__main__":
    main()
