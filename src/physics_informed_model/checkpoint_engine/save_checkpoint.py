import pickle
from pathlib import Path
from types import SimpleNamespace
import torch


def get_project_root():
    current_file = Path(__file__).resolve()
    return current_file.parents[3]


def resolve_checkpoint_filepath(filepath=None):
    root_dir = get_project_root()
    default_dir = root_dir / "checkpoints"

    if filepath is None:
        return default_dir / "variational_xpinn_checkpoint.pkl"

    path_obj = Path(filepath)

    if path_obj.is_absolute():
        return path_obj

    if path_obj.parent != Path("."):
        return (root_dir / path_obj).resolve()

    return default_dir / path_obj.name


def _move_tensors_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_tensors_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_cpu(v) for v in obj)
    if isinstance(obj, SimpleNamespace):
        return SimpleNamespace(**{k: _move_tensors_to_cpu(v) for k, v in vars(obj).items()})
    return obj


def _serialize_domains_specs(sim):
    if sim is None or not getattr(sim, "domains_list", None):
        return []

    specs = []
    for domain in sim.domains_list:
        spec = {
            "domain_id": getattr(domain, "domain_id", None),
            "domain_name": getattr(domain, "domain_name", ""),
            "geometry_config": getattr(domain, "geometry_config", None),
            "physics_config": getattr(domain, "physics_config", None),
            "training_config": getattr(domain, "training_config", None),
            "network_config": getattr(domain, "network_config", None),
            "nu_network_config": getattr(domain, "nu_network_config", None),
        }
        specs.append(spec)
    return specs


def save_checkpoint(pinn_instance, filepath=None):
    path = resolve_checkpoint_filepath(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    arch = pinn_instance.pinn_architecture_instance
    tm = pinn_instance.training_manager_instance
    sim = pinn_instance.simulation_domain_engine_instance
    vis = pinn_instance.visualizer_instance
    tracker = getattr(pinn_instance, "fpi_tracker_instance", None)
    boundary_obj = getattr(sim, "boundary", None) if sim else None

    checkpoint_data = {
        "checkpoint_format_version": 6,
        "formulation": "variational_xpinn_alm_fpi",
        "model_state_dict": arch.state_dict() if arch else None,
        "optimizer_adam_state_dict": (
            tm.optimizer_adam.state_dict() if tm and tm.optimizer_adam else None
        ),
        "completed_adam_epochs": getattr(tm, "completed_adam_epochs", 0) if tm else 0,
        "global_step": getattr(tm, "global_step", 0) if tm else 0,
        "current_fpi_step": getattr(pinn_instance, "current_fpi_step", 0),
        "fpi_tracker_state_dict": tracker.state_dict() if tracker is not None else None,
        "network_config": pinn_instance.network_config,
        "sampler_config": pinn_instance.sampler_config,
        "training_config": pinn_instance.training_config,
        "visualization_config": pinn_instance.visualization_config,
        "physics_config": sim.physics_config if sim else None,
        "x_boundaries_tuple": sim.x_boundaries_tuple if sim else None,
        "y_boundaries_tuple": sim.y_boundaries_tuple if sim else None,
        "boundary_geometry_config": boundary_obj.geometry_config if boundary_obj else None,
        "boundary_physics_config": boundary_obj.physics_config if boundary_obj else None,
        "boundary_training_config": boundary_obj.training_config if boundary_obj else None,
        "domains_specs": _serialize_domains_specs(sim),
        "visualizer_frame_paths": list(getattr(vis, "frame_paths", [])) if vis else [],
        "loss_history": vis.loss_history if vis else [],
        "epoch_history": vis.epoch_history if vis else [],
        "energy_history": getattr(vis, "energy_history", []) if vis else [],
        "coenergy_history": getattr(vis, "coenergy_history", []) if vis else [],
        "source_work_history": getattr(vis, "source_work_history", []) if vis else [],
        "bc_loss_history": getattr(vis, "bc_loss_history", []) if vis else [],
    }

    checkpoint_data = _move_tensors_to_cpu(checkpoint_data)

    with open(path, "wb") as f:
        pickle.dump(checkpoint_data, f)

    print(f"Checkpoint successfully saved to: {path}")
