import torch.optim as optim

from training_engine.compute_loss import (
    compute_loss,
    materialize_loss_breakdown,
    materialize_domain_az_breakdown
)
from training_engine.train_adam import train_adam
from training_engine.train_lbfgs import train_lbfgs


class TrainingManager:
    def __init__(self, electro_magnetic_pinn):
        self.electro_magnetic_pinn = electro_magnetic_pinn

        t_cfg = self.electro_magnetic_pinn.training_config

        self.base_learning_rate_adam = getattr(t_cfg, 'adam_learning_rate', 1e-3)

        model = self.electro_magnetic_pinn.pinn_architecture_instance

        self.optimizer_adam = optim.Adam(
            model.networks.parameters(),
            lr=self.base_learning_rate_adam,
            fused=True
        )

        self.last_loss_breakdown = {}
        self.last_loss_tensors = {}
        self.last_domain_az_tensors = {}
        self.last_domain_az_breakdown = {}
        self.completed_adam_epochs = 0
        self.global_step = 0

    @property
    def model(self):
        return self.electro_magnetic_pinn.pinn_architecture_instance

    @property
    def energy_evaluator(self):
        return self.electro_magnetic_pinn.variational_energy_loss_instance

    @property
    def interface_evaluator(self):
        return self.electro_magnetic_pinn.interface_loss_instance

    @property
    def visualizer(self):
        return self.electro_magnetic_pinn.visualizer_instance

    @property
    def visualizer_update_interval(self):
        return self.electro_magnetic_pinn.visualization_config.update_interval

    def get_loss_breakdown(self):
        return materialize_loss_breakdown(self)

    def get_domain_az_breakdown(self):
        return materialize_domain_az_breakdown(self)

    def compute_loss(self, domains_data):
        return compute_loss(self, domains_data)

    def train_adam(
        self,
        epochs,
        domains_data,
        dynamic_resampling=False,
        resample_fn=None,
        resample_interval=200,
        lr_begin=None,
        lr_finish=None
    ):
        return train_adam(
            self,
            epochs,
            domains_data,
            dynamic_resampling=dynamic_resampling,
            resample_fn=resample_fn,
            resample_interval=resample_interval,
            lr_begin=lr_begin,
            lr_finish=lr_finish
        )

    def train_lbfgs(self, domains_data, max_iter=300, lr=1.0):
        return train_lbfgs(self, domains_data, max_iter=max_iter, lr=lr)
