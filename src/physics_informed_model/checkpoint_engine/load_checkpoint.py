import copy
import io
import pickle
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn

from simulation_domain_engine.material_domain.material_domain import MaterialDomain


class _DeviceUnpickler(pickle.Unpickler):
    def __init__(self, file, map_location="cuda"):
        super().__init__(file)
        self.map_location = map_location

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location=self.map_location)
        return super().find_class(module, name)


def get_project_root():
    current_file = Path(__file__).resolve()
    return current_file.parents[3]


def resolve_checkpoint_filepath(filepath=None):
    root_dir = get_project_root()
    default_dir = root_dir / "checkpoints"

    if filepath is None:
        return default_dir / "variational_pinn_checkpoint.pkl"

    path_obj = Path(filepath)

    if path_obj.is_absolute():
        return path_obj

    if path_obj.parent != Path("."):
        return (root_dir / path_obj).resolve()

    return default_dir / path_obj.name


def _copy_namespace(src_ns, dst_ns):
    if src_ns is None or dst_ns is None:
        return
    for key, val in vars(src_ns).items():
        setattr(dst_ns, key, copy.deepcopy(val))


def _infer_network_config_from_state_dict(state_dict, prefix, net_key):
    b_key = f"B_matrix_{net_key}"
    has_fourier = b_key in state_dict
    mapping_size = int(state_dict[b_key].shape[0]) if has_fourier else 32

    weight_indices = []
    full_prefix = f"{prefix}.{net_key}."
    for k in state_dict.keys():
        if k.startswith(full_prefix) and k.endswith(".weight"):
            parts = k[len(full_prefix):].split(".")
            if parts[0].isdigit():
                weight_indices.append(int(parts[0]))
    weight_indices.sort()

    hidden_layers = max(len(weight_indices) - 1, 1)
    first_w_key = f"{full_prefix}{weight_indices[0]}.weight"
    hidden_neurons = int(state_dict[first_w_key].shape[0])

    return SimpleNamespace(
        hidden_layers=hidden_layers,
        hidden_neurons=hidden_neurons,
        activation_function=nn.SiLU(),
        fourier_features=has_fourier,
        fourier_sigma=1.0,
        fourier_mapping_size=mapping_size,
    )


def _restore_domains_from_specs(sim, domains_specs):
    sim.domains_list = []
    sim.background_domain = None

    material_specs = [
        s for s in domains_specs if s.get("domain_name", "") != "background"
    ]
    material_specs.sort(key=lambda s: (s.get("domain_id") is None, s.get("domain_id", 0)))

    for spec in material_specs:
        dom = MaterialDomain(
            domain_name=spec.get("domain_name", "material_domain"),
            simulation_domain=sim,
        )
        _copy_namespace(spec.get("geometry_config"), dom.geometry_config)
        _copy_namespace(spec.get("physics_config"), dom.physics_config)
        _copy_namespace(spec.get("training_config"), dom.training_config)
        _copy_namespace(spec.get("network_config"), dom.network_config)
        dom.build_domain()
        sim.add_material_domain(dom)
        if spec.get("domain_id") is not None:
            dom.domain_id = int(spec["domain_id"])

    bg_specs = [
        s for s in domains_specs if s.get("domain_name", "") == "background"
    ]
    if bg_specs:
        bg_spec = bg_specs[0]
        bg_dom = sim.build_background_domain(
            domain_name=bg_spec.get("domain_name", "background"),
            training_config=bg_spec.get("training_config"),
            network_config=bg_spec.get("network_config"),
        )
        if bg_spec.get("physics_config") is not None:
            _copy_namespace(bg_spec.get("physics_config"), bg_dom.physics_config)
        if bg_spec.get("domain_id") is not None:
            bg_dom.domain_id = int(bg_spec["domain_id"])
    else:
        sim.build_background_domain()


def _restore_legacy_domains_from_state_dict(sim, state_dict):
    net_keys = []
    for k in state_dict.keys():
        if k.startswith("networks.") and k.endswith(".weight"):
            nk = k.split(".")[1]
            if nk not in net_keys:
                net_keys.append(nk)

    domain_keys = [k for k in net_keys if k != "background"]
    domain_keys.sort(key=lambda x: int(x.split("_")[1]) if x.startswith("domain_") and x.split("_")[1].isdigit() else 0)

    x_min, x_max = sim.x_boundaries_tuple
    y_min, y_max = sim.y_boundaries_tuple
    dx = (x_max - x_min) * 0.01
    dy = (y_max - y_min) * 0.01

    sim.domains_list = []
    sim.background_domain = None

    for idx, dk in enumerate(domain_keys):
        dom = MaterialDomain(domain_name=dk, simulation_domain=sim)
        x0 = x_min + (idx + 1) * dx * 2.0
        y0 = y_min + dy * 2.0
        dom.geometry_config.outline = [
            [x0, y0],
            [x0 + dx, y0],
            [x0 + dx, y0 + dy],
            [x0, y0 + dy],
        ]
        dom.network_config = _infer_network_config_from_state_dict(state_dict, "networks", dk)
        dom.build_domain()
        sim.add_material_domain(dom)
        if dk.startswith("domain_") and dk.split("_")[1].isdigit():
            dom.domain_id = int(dk.split("_")[1])

    bg_net_cfg = None
    if "background" in net_keys:
        bg_net_cfg = _infer_network_config_from_state_dict(state_dict, "networks", "background")
    sim.build_background_domain(network_config=bg_net_cfg)


def load_checkpoint(pinn_instance, filepath=None):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable GPU is required to load ElectroMagneticPINN checkpoints.")

    path = resolve_checkpoint_filepath(filepath)

    if not path.exists():
        pkl_candidate = Path(f"{path}.pkl")
        if pkl_candidate.exists():
            path = pkl_candidate
        elif path.suffix == ".pkl" and path.with_suffix("").exists():
            path = path.with_suffix("")

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found at: {path}")

    target_device = torch.device("cuda")

    with open(path, "rb") as f:
        checkpoint_data = _DeviceUnpickler(f, map_location=target_device).load()

    if "sampler_config" in checkpoint_data:
        pinn_instance.sampler_config = checkpoint_data["sampler_config"]
    if "training_config" in checkpoint_data:
        pinn_instance.training_config = checkpoint_data["training_config"]
    if "visualization_config" in checkpoint_data:
        pinn_instance.visualization_config = checkpoint_data["visualization_config"]

    sim = pinn_instance.simulation_domain_engine_instance
    if sim:
        if "physics_config" in checkpoint_data and checkpoint_data["physics_config"] is not None:
            sim.physics_config = checkpoint_data["physics_config"]
            sim.clear_scale_cache()
        if "x_boundaries_tuple" in checkpoint_data and checkpoint_data["x_boundaries_tuple"] is not None:
            sim.x_boundaries_tuple = checkpoint_data["x_boundaries_tuple"]
        if "y_boundaries_tuple" in checkpoint_data and checkpoint_data["y_boundaries_tuple"] is not None:
            sim.y_boundaries_tuple = checkpoint_data["y_boundaries_tuple"]
        boundary_obj = getattr(sim, "boundary", None)
        if boundary_obj:
            if checkpoint_data.get("boundary_geometry_config") is not None:
                boundary_obj.geometry_config = checkpoint_data["boundary_geometry_config"]
                boundary_obj.build_boundary()
            if checkpoint_data.get("boundary_physics_config") is not None:
                boundary_obj.physics_config = checkpoint_data["boundary_physics_config"]
            if checkpoint_data.get("boundary_training_config") is not None:
                boundary_obj.training_config = checkpoint_data["boundary_training_config"]

        domains_specs = checkpoint_data.get("domains_specs")
        if domains_specs:
            _restore_domains_from_specs(sim, domains_specs)
            pinn_instance.pinn_architecture_instance = None
        elif len(sim.domains_list) == 0 and checkpoint_data.get("model_state_dict"):
            _restore_legacy_domains_from_state_dict(sim, checkpoint_data["model_state_dict"])
            pinn_instance.pinn_architecture_instance = None

    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()
    else:
        pinn_instance.computation_device = target_device
        pinn_instance.pinn_architecture_instance.to(target_device)

    if (
        checkpoint_data.get("model_state_dict")
        and pinn_instance.pinn_architecture_instance
    ):
        pinn_instance.pinn_architecture_instance.load_state_dict(
            checkpoint_data["model_state_dict"]
        )

    tm = pinn_instance.training_manager_instance
    if tm:
        if checkpoint_data.get("optimizer_adam_state_dict") and tm.optimizer_adam:
            tm.optimizer_adam.load_state_dict(
                checkpoint_data["optimizer_adam_state_dict"]
            )
        tm.completed_adam_epochs = checkpoint_data.get("completed_adam_epochs", 0)
        tm.global_step = checkpoint_data.get("global_step", 0)

    vis = pinn_instance.visualizer_instance
    if vis:
        vis.frame_paths = list(checkpoint_data.get("visualizer_frame_paths", []))
        vis.loss_history = checkpoint_data.get("loss_history", [])
        vis.epoch_history = checkpoint_data.get("epoch_history", [])
        vis.energy_history = checkpoint_data.get("energy_history", [])
        vis.coenergy_history = checkpoint_data.get("coenergy_history", [])
        vis.source_work_history = checkpoint_data.get("source_work_history", [])
        vis.az_loss_history = checkpoint_data.get("az_loss_history", [])
        vis.bc_loss_history = checkpoint_data.get("bc_loss_history", [])

    print(f"Checkpoint successfully loaded from: {path}")
    return pinn_instance
