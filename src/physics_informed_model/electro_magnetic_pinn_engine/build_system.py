import torch
from architectures.variational_pinn_architecture import VariationalPINNArchitecture
from training_engine.training_manager import TrainingManager
from physics_domain.physical_equations.variational_energy_loss import VariationalEnergyLoss
from physics_domain.collocation_sampler import CollocationSampler
from training_visualizer.training_visualizer import TrainingVisualizer


def _move_domain_geometry_to_device(sim_domain, device):
    if getattr(sim_domain, "boundary", None) is not None:
        if sim_domain.boundary.outline_tensor is not None:
            sim_domain.boundary.outline_tensor = sim_domain.boundary.outline_tensor.to(device)
    for domain in sim_domain.domains_list:
        if domain.outline_tensor is not None:
            domain.outline_tensor = domain.outline_tensor.to(device)
        if getattr(domain, "hole_tensors", None):
            domain.hole_tensors = [h.to(device) for h in domain.hole_tensors]
        if getattr(domain, "all_vertices_tensor", None) is not None:
            domain.all_vertices_tensor = domain.all_vertices_tensor.to(device)
        if getattr(domain, "precomputed_edge_starts", None) is not None:
            domain.precomputed_edge_starts = domain.precomputed_edge_starts.to(device)
        if getattr(domain, "precomputed_edge_vecs", None) is not None:
            domain.precomputed_edge_vecs = domain.precomputed_edge_vecs.to(device)
        if getattr(domain, "precomputed_edge_lens", None) is not None:
            domain.precomputed_edge_lens = domain.precomputed_edge_lens.to(device)
        if getattr(domain, "precomputed_unit_tangents", None) is not None:
            domain.precomputed_unit_tangents = domain.precomputed_unit_tangents.to(device)
        if getattr(domain, "precomputed_unit_normals", None) is not None:
            domain.precomputed_unit_normals = domain.precomputed_unit_normals.to(device)
        if getattr(domain, "bh_b_tensor", None) is not None:
            domain.bh_b_tensor = domain.bh_b_tensor.to(device)
        if getattr(domain, "bh_h_tensor", None) is not None:
            domain.bh_h_tensor = domain.bh_h_tensor.to(device)
        if getattr(domain, "bh_w_tensor", None) is not None:
            domain.bh_w_tensor = domain.bh_w_tensor.to(device)
        if getattr(domain, "bh_c0_tensor", None) is not None:
            domain.bh_c0_tensor = domain.bh_c0_tensor.to(device)
        if getattr(domain, "bh_c1_tensor", None) is not None:
            domain.bh_c1_tensor = domain.bh_c1_tensor.to(device)
        if getattr(domain, "bh_c2_tensor", None) is not None:
            domain.bh_c2_tensor = domain.bh_c2_tensor.to(device)
        if getattr(domain, "bh_c3_tensor", None) is not None:
            domain.bh_c3_tensor = domain.bh_c3_tensor.to(device)


def _build_system(pinn_instance):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable GPU is required to run ElectroMagneticPINN.")

    sim_domain = pinn_instance.simulation_domain_engine_instance
    if getattr(sim_domain.physics_config, "auto_scale", False):
        if sim_domain.background_domain is not None:
            old_bounds = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)
            sim_domain.apply_auto_scale()
            new_bounds = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)
            if old_bounds != new_bounds:
                bg_dom = sim_domain.background_domain
                sim_domain.build_background_domain(
                    domain_name=getattr(bg_dom, "domain_name", "background"),
                    training_config=bg_dom.training_config
                )
        else:
            sim_domain.apply_auto_scale()

    for domain in sim_domain.domains_list:
        domain._compute_current_density()
    sim_domain.validate_non_overlapping_domains()
    pinn_instance.computation_device = torch.device("cuda")
    _move_domain_geometry_to_device(sim_domain, pinn_instance.computation_device)
    print(f"Variational C0 physics system initialized on GPU: {torch.cuda.get_device_name(0)}.")

    pinn_instance.collocation_sampler_instance = CollocationSampler(
        electro_magnetic_pinn=pinn_instance,
        device=pinn_instance.computation_device
    )

    pinn_instance.pinn_architecture_instance = VariationalPINNArchitecture(
        electro_magnetic_pinn=pinn_instance
    ).to(pinn_instance.computation_device)

    pinn_instance.variational_energy_loss_instance = VariationalEnergyLoss(electro_magnetic_pinn=pinn_instance)

    pinn_instance.visualizer_instance = None
    if pinn_instance.visualization_config.active:
        pinn_instance.visualizer_instance = TrainingVisualizer(electro_magnetic_pinn=pinn_instance)

    pinn_instance.training_manager_instance = TrainingManager(electro_magnetic_pinn=pinn_instance)
