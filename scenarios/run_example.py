import sys
from pathlib import Path
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "physics_informed_model"))

from electro_magnetic_pinn import ElectroMagneticPINN


def main():
    pinn = ElectroMagneticPINN()
    sim = pinn.simulation_domain_engine_instance

    sim.physics_config.auto_scale = True
    sim.boundary.physics_config.potential_value = 0.0
    sim.boundary.physics_config.hard_boundary_condition = True

    pinn.network_config.architecture_type = "modresnet"
    pinn.network_config.hidden_layers = 5
    pinn.network_config.hidden_neurons = 128
    pinn.network_config.activation_function = nn.Tanh()
    pinn.network_config.fourier_features = True
    pinn.network_config.fourier_mode = "tensor_product"
    pinn.network_config.fourier_harmonics = 2

    pinn.visualization_config.b_mag_unit = "mTesla"
    pinn.visualization_config.b_mag_vmin = 0.0
    pinn.visualization_config.b_mag_vmax = None
    pinn.visualization_config.b_mag_scale = "linear"
    pinn.visualization_config.mur_scale = "log"
    pinn.visualization_config.mur_vmin = 1.0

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
    core.training_config.number_of_interior_points = 6000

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
    coil_left.physics_config.current = 1500.0
    coil_left.build_domain()
    coil_left.training_config.number_of_interior_points = 2500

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
    coil_right.physics_config.current = -1500.0
    coil_right.build_domain()
    coil_right.training_config.number_of_interior_points = 2500

    bg = sim.build_background_domain()
    bg.training_config.number_of_interior_points = 10000

    pinn.training_config.number_of_adam_epochs = 5000
    pinn.training_config.adam_learning_rate = 3e-4
    pinn.training_config.adam_eta_min = 3e-6
    pinn.training_config.lr_scheduler_type = "exponential"
    pinn.training_config.enable_lbfgs_refinement = True
    pinn.training_config.lbfgs_max_iter = 300
    pinn.sampler_config.dynamic_resampling = False
    pinn.sampler_config.resample_interval = 500

    pinn.execute_training_process()
    pinn.save_checkpoint("variational_c0_checkpoint.pkl")
    pinn.plot_fields(resolution=180, save_path="variational_c0_fields.png", show=False)


if __name__ == "__main__":
    main()
