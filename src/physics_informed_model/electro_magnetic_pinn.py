import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')

from types import SimpleNamespace
from simulation_domain_engine.simulation_domain import SimulationDomain

from electro_magnetic_pinn_engine.build_system import _build_system
from electro_magnetic_pinn_engine.evaluate_fields import evaluate_fields
from electro_magnetic_pinn_engine.plot_fields import plot_fields
from electro_magnetic_pinn_engine.execute_training_process import execute_training_process
from electro_magnetic_pinn_engine.compute_maxwell_stress_force import compute_maxwell_stress_force

from checkpoint_engine.save_checkpoint import save_checkpoint
from checkpoint_engine.load_checkpoint import load_checkpoint


class ElectroMagneticPINN:
    def __init__(self):
        self.network_config = SimpleNamespace(
            architecture_type="modresnet",
            hidden_layers=5,
            hidden_neurons=128,
            activation_function=nn.Tanh(),
            fourier_features=True,
            fourier_mode="gaussian",
            fourier_harmonics=3,
            fourier_sigma=1.2,
            fourier_mapping_size=128,
            use_sdf_features=True,
            sdf_feature_mode="both"
        )

        self.sampler_config = SimpleNamespace(
            dynamic_resampling=False,
            resample_interval=200
        )

        self.training_config = SimpleNamespace(
            adam_learning_rate=1e-3,
            adam_eta_min=1e-5,
            lr_scheduler_type="exponential",
            number_of_adam_epochs=20000,
            enable_lbfgs_refinement=True,
            lbfgs_max_iter=500,
            lbfgs_lr=1.0,
            energy_convergence_tol=1e-7,
            energy_patience=500,
            grad_clip_max_norm=1.0,
            max_non_finite_streak=5,
            adam_log_interval=100,
            enable_linear_warmup_stage=True,
            enable_nonlinear_adaptation_stage=True,
            linear_warmup_epochs_ratio=0.5,
            fpi_outer_iterations=15,
            fpi_initial_alpha_damping=1.0,
            fpi_alpha_damping=0.25,
            fpi_tolerance=1e-6,
            fpi_net_fit_tolerance=5e-3,
            fpi_convergence_metric="mu_r",
            enable_fpi_l2_evaluation=True,
            fpi_eval_points_per_domain=4000,
            pretrain_nu_epochs=500,
            pretrain_nu_lr=1e-2,
            fit_nu_epochs=400,
            fit_nu_lr=3e-3,
            fpi_lr_begin=3e-4,
            fpi_lr_finish=1e-5
        )

        self.visualization_config = SimpleNamespace(
            active=False,
            update_interval=500,
            output_directory="animation_frames",
            resolution=120,
            generate_gif_animation=True,
            gif_filename="training_process.gif",
            generate_mp4_video=True,
            mp4_filename="training_process.mp4",
            animation_fps=5,
            mp4_codec="libx264",
            mp4_quality=8,
            display_colab_frames=True,

            contour_levels=60,

            energy_vmin=None,
            energy_vmax=None,
            energy_cmap="coolwarm",

            bc_vmin=1e-9,
            bc_vmax=1e-3,
            bc_discrete_levels=[1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3],

            mur_scale="linear",
            mur_vmin=0.0,
            mur_vmax=3000.0,
            mur_cmap="turbo",

            az_scale="linear",
            az_vmin=None,
            az_vmax=None,
            az_cmap="jet",

            b_mag_scale="linear",
            b_mag_vmin=0.0,
            b_mag_vmax=None,
            b_mag_cmap="ansys_fem",
            b_mag_unit="Tesla",
            b_mag_number_of_division=100,

            by_scale="linear",
            by_vmin=None,
            by_vmax=None,
            by_cmap="coolwarm"
        )

        self.simulation_domain_engine_instance = SimulationDomain(electro_magnetic_pinn=self)
        self.pinn_architecture_instance = None
        self.training_manager_instance = None
        self.variational_energy_loss_instance = None
        self.interface_loss_instance = None
        self.collocation_sampler_instance = None
        self.visualizer_instance = None
        self.fpi_tracker_instance = None
        self.current_fpi_step = 0

    @property
    def physics_config(self):
        return self.simulation_domain_engine_instance.physics_config

    @property
    def L0(self):
        return self.simulation_domain_engine_instance.L0

    @property
    def H0(self):
        return self.simulation_domain_engine_instance.H0

    @property
    def nu0(self):
        return self.simulation_domain_engine_instance.nu0

    @property
    def A0(self):
        return self.simulation_domain_engine_instance.A0

    @property
    def B0(self):
        return self.simulation_domain_engine_instance.B0

    def update_electromagnetic_pinn(self):
        self._build_system()

    def _build_system(self):
        return _build_system(self)

    def evaluate_fields(self, points_tensor, return_numpy=False):
        return evaluate_fields(self, points_tensor, return_numpy=return_numpy)

    def compute_electromagnetic_force(self, segments, points_per_segment=200):
        return compute_maxwell_stress_force(self, segments=segments, points_per_segment=points_per_segment)

    def plot_fields(self, resolution=180, save_path=None, show=False, figsize=(12, 10)):
        return plot_fields(self, resolution=resolution, save_path=save_path, show=show, figsize=figsize)

    def execute_training_process(self):
        return execute_training_process(self)

    def save_checkpoint(self, filepath=None):
        return save_checkpoint(self, filepath=filepath)

    def load_checkpoint(self, filepath=None):
        return load_checkpoint(self, filepath=filepath)

    @classmethod
    def from_checkpoint(cls, filepath=None):
        instance = cls()
        return instance.load_checkpoint(filepath=filepath)

    def visualize_collocation_sampling(self, domains_data=None, save_path=None, show=True):
        if domains_data is None:
            if self.collocation_sampler_instance is None:
                from physics_domain.collocation_sampler import CollocationSampler
                self.collocation_sampler_instance = CollocationSampler(
                    electro_magnetic_pinn=self,
                    device=getattr(self, 'computation_device', torch.device('cuda'))
                )
            domains_data = self.collocation_sampler_instance.generate_all_domain_points()

        from visualization.plot_collocation_sampling import plot_collocation_sampling
        return plot_collocation_sampling(domains_data=domains_data, save_path=save_path, show=show)

    def display_training_points_count(self, domains_data=None):
        if self.collocation_sampler_instance is None:
            from physics_domain.collocation_sampler import CollocationSampler
            self.collocation_sampler_instance = CollocationSampler(
                electro_magnetic_pinn=self,
                device=getattr(self, 'computation_device', torch.device('cuda'))
            )
        return self.collocation_sampler_instance.get_training_points_count(domains_data=domains_data)
