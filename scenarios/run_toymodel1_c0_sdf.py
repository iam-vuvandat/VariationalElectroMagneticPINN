import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import zipfile
from pathlib import Path
import torch
import torch.nn as nn

torch.set_float32_matmul_precision("high")

re_train_pinn = True

current_directory = os.path.dirname(os.path.abspath(__file__))
parent_directory = os.path.abspath(os.path.join(current_directory, ".."))
pinn_module_path = os.path.join(parent_directory, "src", "physics_informed_model")

if parent_directory not in sys.path:
    sys.path.insert(0, parent_directory)
if pinn_module_path not in sys.path:
    sys.path.insert(0, pinn_module_path)

from src.physics_informed_model.electro_magnetic_pinn import ElectroMagneticPINN
from src.physics_informed_model.checkpoint_engine.save_checkpoint import resolve_checkpoint_filepath


def main():
    output_dir = Path(parent_directory) / "figure_variational_c0_sdf"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "toymodel1_variational_c0_sdf_fpi"

    yoke_outline = [[-0.06, -0.03], [0.06, -0.03], [0.06, 0.0], [-0.06, 0.0]]
    magnet_left_outline = [[-0.05, 0.0], [-0.005, 0.0], [-0.005, 0.018], [-0.05, 0.018]]
    magnet_right_outline = [[0.005, 0.0], [0.05, 0.0], [0.05, 0.018], [0.005, 0.018]]
    near_air_outline = [[-0.075, -0.045], [0.075, -0.045], [0.075, 0.045], [-0.075, 0.045]]

    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.auto_scale = False
    sim_domain.physics_config.scale_L0 = 0.12
    sim_domain.physics_config.scale_H0 = 960000.0
    sim_domain.physics_config.scale_nu0 = 795774.715459
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.x_boundaries_tuple = (-0.12, 0.12)
    sim_domain.y_boundaries_tuple = (-0.12, 0.12)

    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.physics_config.hard_boundary_condition = True
    sim_domain.boundary.training_config.number_of_boundary_points = 2000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.network_config.architecture_type = "modresnet"
    pinn_model.network_config.hidden_layers = 5
    pinn_model.network_config.hidden_neurons = 128
    pinn_model.network_config.activation_function = nn.Tanh()
    pinn_model.network_config.fourier_features = True
    pinn_model.network_config.fourier_mode = "tensor_product"
    pinn_model.network_config.fourier_harmonics = 3
    pinn_model.network_config.fourier_sigma = 0.6
    pinn_model.network_config.fourier_mapping_size = 128
    pinn_model.network_config.use_sdf_features = True
    pinn_model.network_config.sdf_feature_mode = "both"

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 250

    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.update_interval = 500
    pinn_model.visualization_config.output_directory = "animation_frames"
    pinn_model.visualization_config.resolution = 120
    pinn_model.visualization_config.display_colab_frames = True
    pinn_model.visualization_config.generate_gif_animation = True
    pinn_model.visualization_config.generate_mp4_video = True
    pinn_model.visualization_config.b_mag_vmax = 1.8
    pinn_model.visualization_config.b_mag_vmin = 0.0
    pinn_model.visualization_config.b_mag_cmap = "ansys_fem"
    pinn_model.visualization_config.b_mag_unit = "Tesla"
    pinn_model.visualization_config.mur_vmin = 0.0
    pinn_model.visualization_config.mur_vmax = 3000.0
    pinn_model.visualization_config.mur_cmap = "turbo"

    pinn_model.training_config.adam_learning_rate = 1e-3
    pinn_model.training_config.adam_eta_min = 1e-5
    pinn_model.training_config.lr_scheduler_type = "exponential"
    pinn_model.training_config.number_of_adam_epochs = 40000
    pinn_model.training_config.enable_lbfgs_refinement = True
    pinn_model.training_config.lbfgs_max_iter = 500
    pinn_model.training_config.lbfgs_lr = 1.0
    pinn_model.training_config.grad_clip_max_norm = 1.0
    pinn_model.training_config.adam_log_interval = 100

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = True
    pinn_model.training_config.linear_warmup_epochs_ratio = 0.5
    pinn_model.training_config.fpi_outer_iterations = 15
    pinn_model.training_config.fpi_initial_alpha_damping = 1.0
    pinn_model.training_config.fpi_alpha_damping = 0.25
    pinn_model.training_config.fpi_tolerance = 1e-6
    pinn_model.training_config.fpi_net_fit_tolerance = 5e-3
    pinn_model.training_config.fpi_convergence_metric = "mu_r"
    pinn_model.training_config.enable_fpi_l2_evaluation = True
    pinn_model.training_config.fpi_eval_points_per_domain = 4000
    pinn_model.training_config.pretrain_nu_epochs = 500
    pinn_model.training_config.pretrain_nu_lr = 1e-2
    pinn_model.training_config.fit_nu_epochs = 400
    pinn_model.training_config.fit_nu_lr = 3e-3
    pinn_model.training_config.fpi_lr_begin = 3e-4
    pinn_model.training_config.fpi_lr_finish = 1e-5

    iron_yoke = sim_domain.create_material_domain(
        domain_name="iron_yoke",
        material_name="steel_1008",
        outline=yoke_outline,
    )
    iron_yoke.physics_config.relative_permeability = 1000.0
    iron_yoke.physics_config.bh_interpolation = "cubic_spline"
    iron_yoke.physics_config.is_nonlinear = True
    iron_yoke.training_config.energy_weight = 1.0
    iron_yoke.training_config.number_of_interior_points = 10000
    iron_yoke.nu_network_config.hidden_layers = 3
    iron_yoke.nu_network_config.hidden_neurons = 64
    iron_yoke.nu_network_config.activation_function = nn.SiLU()
    iron_yoke.nu_network_config.fourier_features = False
    iron_yoke.build_domain()

    magnet_left = sim_domain.create_material_domain(
        domain_name="magnet_left",
        material_name="NdFe30",
        outline=magnet_left_outline,
        coercive_direction=(0, 1),
    )
    magnet_left.physics_config.is_nonlinear = False
    magnet_left.training_config.energy_weight = 1.0
    magnet_left.training_config.number_of_interior_points = 5000
    magnet_left.build_domain()

    magnet_right = sim_domain.create_material_domain(
        domain_name="magnet_right",
        material_name="NdFe30",
        outline=magnet_right_outline,
        coercive_direction=(0, -1),
    )
    magnet_right.physics_config.is_nonlinear = False
    magnet_right.training_config.energy_weight = 1.0
    magnet_right.training_config.number_of_interior_points = 5000
    magnet_right.build_domain()

    near_air = sim_domain.create_material_domain(
        domain_name="near_air",
        material_name="air",
        outline=near_air_outline,
        holes=[yoke_outline, magnet_left_outline, magnet_right_outline],
    )
    near_air.geometry_config.use_in_sdf_features = False
    near_air.physics_config.is_nonlinear = False
    near_air.training_config.energy_weight = 1.0
    near_air.training_config.number_of_interior_points = 15000
    near_air.build_domain()

    bg_domain = sim_domain.build_background_domain(domain_name="background")
    bg_domain.training_config.energy_weight = 1.0
    bg_domain.training_config.number_of_interior_points = 12000

    pinn_model.update_electromagnetic_pinn()
    pinn_model.display_training_points_count()

    if re_train_pinn:
        pinn_model.execute_training_process()
        pinn_model.save_checkpoint(checkpoint_name)
    else:
        pinn_model.load_checkpoint(checkpoint_name)

    save_fig_path = output_dir / "variational_c0_sdf_fields.png"
    pinn_model.plot_fields(resolution=200, save_path=str(save_fig_path), show=True)
    print(f"Saved field solution plot to: {save_fig_path}")

    if "google.colab" in sys.modules:
        zip_path = Path(parent_directory) / f"{checkpoint_name}_results.zip"
        ckpt_path = resolve_checkpoint_filepath(checkpoint_name)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            if ckpt_path.exists():
                zf.write(ckpt_path, arcname=f"checkpoints/{ckpt_path.name}")
            if output_dir.exists():
                for item in output_dir.rglob("*"):
                    if item.is_file():
                        zf.write(item, arcname=f"{output_dir.name}/{item.relative_to(output_dir)}")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()
