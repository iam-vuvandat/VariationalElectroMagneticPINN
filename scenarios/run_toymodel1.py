import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import zipfile
from pathlib import Path
import matplotlib.pyplot as plt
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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})


def main():
    output_dir = Path(parent_directory) / "figure_variational_c0_simulation"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "toymodel1_variational_c0_fpi_physics"

    yoke_outline = [[-0.06, -0.03], [0.06, -0.03], [0.06, 0.0], [-0.06, 0.0]]
    magnet_left_outline = [[-0.05, 0.0], [-0.005, 0.0], [-0.005, 0.018], [-0.05, 0.018]]
    magnet_right_outline = [[0.005, 0.0], [0.05, 0.0], [0.05, 0.018], [0.005, 0.018]]

    magnet_left_coercive_dir = (0, 1)
    magnet_right_coercive_dir = (0, -1)

    magnet_material_name = "NdFe30"
    yoke_material_name = "steel_1008"

    print("[1/4] VARIATIONAL C0 CONTINUOUS PINN & FPI PHYSICS-FIRST SETUP")
    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.auto_scale = False
    sim_domain.physics_config.auto_scale_box_factor = 1.5
    sim_domain.physics_config.auto_scale_field_factor = 1.5
    sim_domain.physics_config.auto_scale_corner_factor = 1.25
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
    pinn_model.network_config.fourier_harmonics = 2
    pinn_model.network_config.fourier_sigma = 1.0
    pinn_model.network_config.fourier_mapping_size = 128

    pinn_model.sampler_config.dynamic_resampling = False
    pinn_model.sampler_config.resample_interval = 500

    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.update_interval = 1000
    pinn_model.visualization_config.output_directory = "animation_frames"
    pinn_model.visualization_config.resolution = 120
    pinn_model.visualization_config.generate_gif_animation = True
    pinn_model.visualization_config.gif_filename = "training_process.gif"
    pinn_model.visualization_config.generate_mp4_video = True
    pinn_model.visualization_config.mp4_filename = "training_process.mp4"
    pinn_model.visualization_config.animation_fps = 5
    pinn_model.visualization_config.mp4_codec = "libx264"
    pinn_model.visualization_config.mp4_quality = 8
    pinn_model.visualization_config.display_colab_frames = True
    pinn_model.visualization_config.contour_levels = 60
    pinn_model.visualization_config.energy_vmin = None
    pinn_model.visualization_config.energy_vmax = None
    pinn_model.visualization_config.energy_cmap = "coolwarm"
    pinn_model.visualization_config.bc_vmin = 1e-9
    pinn_model.visualization_config.bc_vmax = 1e-3
    pinn_model.visualization_config.bc_discrete_levels = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
    pinn_model.visualization_config.mur_scale = "linear"
    pinn_model.visualization_config.mur_vmin = 0.0
    pinn_model.visualization_config.mur_vmax = 3000.0
    pinn_model.visualization_config.mur_cmap = "turbo"
    pinn_model.visualization_config.az_scale = "linear"
    pinn_model.visualization_config.az_vmin = None
    pinn_model.visualization_config.az_vmax = None
    pinn_model.visualization_config.az_cmap = "jet"
    pinn_model.visualization_config.b_mag_scale = "linear"
    pinn_model.visualization_config.b_mag_vmin = 0.0
    pinn_model.visualization_config.b_mag_vmax = 1.8
    pinn_model.visualization_config.b_mag_cmap = "ansys_fem"
    pinn_model.visualization_config.b_mag_unit = "Tesla"
    pinn_model.visualization_config.b_mag_number_of_division = 100
    pinn_model.visualization_config.by_scale = "linear"
    pinn_model.visualization_config.by_vmin = None
    pinn_model.visualization_config.by_vmax = None
    pinn_model.visualization_config.by_cmap = "coolwarm"

    pinn_model.training_config.adam_learning_rate = 3e-4
    pinn_model.training_config.adam_eta_min = 3e-6
    pinn_model.training_config.lr_scheduler_type = "exponential"
    pinn_model.training_config.number_of_adam_epochs = 20000
    pinn_model.training_config.enable_lbfgs_refinement = True
    pinn_model.training_config.lbfgs_max_iter = 1000
    pinn_model.training_config.lbfgs_lr = 1.0
    pinn_model.training_config.energy_convergence_tol = 1e-8
    pinn_model.training_config.energy_patience = 1000
    pinn_model.training_config.grad_clip_max_norm = 1.0
    pinn_model.training_config.max_non_finite_streak = 5
    pinn_model.training_config.adam_log_interval = 100

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = True
    pinn_model.training_config.linear_warmup_epochs_ratio = 0.3
    pinn_model.training_config.fpi_outer_iterations = 20
    pinn_model.training_config.fpi_initial_alpha_damping = 1.0
    pinn_model.training_config.fpi_alpha_damping = 0.2
    pinn_model.training_config.fpi_tolerance = 1e-6
    pinn_model.training_config.fpi_net_fit_tolerance = 5e-3
    pinn_model.training_config.fpi_convergence_metric = "mu_r"
    pinn_model.training_config.enable_fpi_l2_evaluation = True
    pinn_model.training_config.fpi_eval_points_per_domain = 4000
    pinn_model.training_config.pretrain_nu_epochs = 500
    pinn_model.training_config.pretrain_nu_lr = 1e-2
    pinn_model.training_config.fit_nu_epochs = 500
    pinn_model.training_config.fit_nu_lr = 3e-3
    pinn_model.training_config.fpi_lr_begin = 3e-4
    pinn_model.training_config.fpi_lr_finish = 1e-5

    iron_yoke = sim_domain.create_material_domain(
        domain_name="iron_yoke",
        material_name=yoke_material_name,
        outline=yoke_outline
    )
    iron_yoke.physics_config.relative_permeability = 1000.0
    iron_yoke.physics_config.coercive = [0.0, 0.0]
    iron_yoke.physics_config.current = 0.0
    iron_yoke.physics_config.bh_interpolation = "cubic_spline"
    iron_yoke.physics_config.is_nonlinear = True
    iron_yoke.training_config.energy_weight = 1.0
    iron_yoke.training_config.sampling_density_multiplier = 1.0
    iron_yoke.training_config.number_of_interior_points = 12000
    iron_yoke.nu_network_config.architecture_type = "mlp"
    iron_yoke.nu_network_config.hidden_layers = 3
    iron_yoke.nu_network_config.hidden_neurons = 64
    iron_yoke.nu_network_config.activation_function = nn.SiLU()
    iron_yoke.nu_network_config.fourier_features = False
    iron_yoke.nu_network_config.fourier_sigma = 1.0
    iron_yoke.nu_network_config.fourier_mapping_size = 32
    iron_yoke.build_domain()

    magnet_left = sim_domain.create_material_domain(
        domain_name="magnet_left",
        material_name=magnet_material_name,
        outline=magnet_left_outline,
        coercive_direction=magnet_left_coercive_dir
    )
    magnet_left.physics_config.is_nonlinear = False
    magnet_left.training_config.energy_weight = 1.0
    magnet_left.training_config.sampling_density_multiplier = 1.0
    magnet_left.training_config.number_of_interior_points = 6000
    magnet_left.build_domain()

    magnet_right = sim_domain.create_material_domain(
        domain_name="magnet_right",
        material_name=magnet_material_name,
        outline=magnet_right_outline,
        coercive_direction=magnet_right_coercive_dir
    )
    magnet_right.physics_config.is_nonlinear = False
    magnet_right.training_config.energy_weight = 1.0
    magnet_right.training_config.sampling_density_multiplier = 1.0
    magnet_right.training_config.number_of_interior_points = 6000
    magnet_right.build_domain()

    bg_domain = sim_domain.build_background_domain(domain_name="background")
    bg_domain.training_config.energy_weight = 1.0
    bg_domain.training_config.sampling_density_multiplier = 1.0
    bg_domain.training_config.number_of_interior_points = 24000

    pinn_model.update_electromagnetic_pinn()

    print("\n[2/4] VERIFYING GEOMETRY & COLLOCATION SAMPLING")
    sim_domain.display(resolution=180)
    pinn_model.display_training_points_count()
    pinn_model.visualize_collocation_sampling(
        save_path=str(output_dir / "collocation_points_variational_c0.png"),
        show=True
    )

    print("\n[3/4] EXECUTING VARIATIONAL C0 FPI TRAINING / CHECKPOINT LOADING")
    if re_train_pinn:
        print("[*] re_train_pinn = True: Training Variational C0 FPI model...")
        pinn_model.execute_training_process()
        print(f"[*] Saving PINN checkpoint: '{checkpoint_name}'...")
        pinn_model.save_checkpoint(checkpoint_name)
    else:
        print(f"[*] re_train_pinn = False: Loading existing PINN checkpoint '{checkpoint_name}'...")
        pinn_model.load_checkpoint(checkpoint_name)

    print("\n[4/4] PLOTTING FIELDS")
    save_fig_path = output_dir / "variational_c0_fields.png"
    pinn_model.plot_fields(resolution=200, save_path=str(save_fig_path), show=True)
    print(f"[*] Saved field solution plot to: {save_fig_path}")

    if "google.colab" in sys.modules:
        zip_path = Path(parent_directory) / f"{checkpoint_name}_results.zip"
        checkpoint_path = resolve_checkpoint_filepath(checkpoint_name)
        if not checkpoint_path.exists() and Path(f"{checkpoint_path}.pkl").exists():
            checkpoint_path = Path(f"{checkpoint_path}.pkl")

        vis_dir = Path(pinn_model.visualization_config.output_directory)
        if not vis_dir.is_absolute() and not vis_dir.exists():
            alt_vis_dir = Path(parent_directory) / vis_dir
            if alt_vis_dir.exists():
                vis_dir = alt_vis_dir

        print(f"[*] Google Colab environment detected. Archiving all results to: {zip_path}...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            if checkpoint_path.exists():
                zf.write(checkpoint_path, arcname=f"checkpoints/{checkpoint_path.name}")
            if output_dir.exists():
                for file_item in output_dir.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{output_dir.name}/{file_item.relative_to(output_dir)}")
            if vis_dir.exists():
                for file_item in vis_dir.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{vis_dir.name}/{file_item.relative_to(vis_dir)}")

        print(f"[*] Preparing download: {zip_path}...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()