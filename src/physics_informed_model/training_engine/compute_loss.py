import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def materialize_loss_breakdown(training_manager_instance):
    tensors = getattr(training_manager_instance, "last_loss_tensors", None)
    if not tensors:
        return getattr(training_manager_instance, "last_loss_breakdown", {})

    vals = torch.stack([
        tensors["variational_energy"],
        tensors["coenergy"],
        tensors["source_work"],
        tensors["interface_alm"],
        tensors["interface_Az"],
        tensors["boundary_loss"],
        tensors["total"],
    ]).tolist()

    breakdown = {
        "variational_energy": vals[0],
        "coenergy": vals[1],
        "magnetic_coenergy": vals[1],
        "source_work": vals[2],
        "interface_alm": vals[3],
        "interface_Az": vals[4],
        "boundary_loss": vals[5],
        "total": vals[6],
    }
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def compute_loss(training_manager_instance, domains_data):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    total_energy = zero_tensor
    total_coenergy = zero_tensor.detach()
    total_source_work = zero_tensor.detach()
    total_alm = zero_tensor
    total_if_az = zero_tensor.detach()
    total_bc = zero_tensor

    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    energy_eval = pinn.variational_energy_loss_instance
    if_eval = getattr(pinn, "interface_loss_instance", None)
    is_multi_net = hasattr(model, "networks")

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        net_key = data.get("_cached_net_key")
        if net_key is None:
            net_key = resolve_domain_net_key(domain, model)
            data["_cached_net_key"] = net_key

        pts = data["interior_points"]
        if pts.device != device:
            pts = pts.to(device)
            data["interior_points"] = pts

        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)
                data["interior_points"] = pts

            az_star = model.forward_network(net_key, pts) if is_multi_net else model(pts)

            cached_phys = data.get("_cached_interior_phys")
            if cached_phys is None:
                with torch.no_grad():
                    hx, hy = domain.evaluate_magnetization_vector(pts)
                    hx, hy = hx.detach(), hy.detach()
                    jz = domain.evaluate_current_density(pts).detach()
                cached_phys = (hx, hy, jz)
                data["_cached_interior_phys"] = cached_phys
            else:
                hx, hy, jz = cached_phys

            dom_energy, dom_coenergy, dom_source = energy_eval.compute_domain_energy_functional(
                xy=pts, A_z_star=az_star, domain=domain, J_z=jz, H_cx=hx, H_cy=hy
            )
            w_energy = float(getattr(domain.training_config, "energy_weight", 1.0))
            total_energy = total_energy + w_energy * dom_energy
            total_coenergy = total_coenergy + (w_energy * dom_coenergy).detach()
            total_source_work = total_source_work + (w_energy * dom_source).detach()

        if is_multi_net and if_eval is not None and net_key != "background":
            outer_pts = data.get("outer_surface_points", data.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0:
                if outer_pts.device != device:
                    outer_pts = outer_pts.to(device)
                    data["outer_surface_points"] = outer_pts
                pair_key = f"{net_key}_vs_background"
                alm_l, mse_az = if_eval.compute_alm_pair_loss(pair_key, net_key, "background", outer_pts)
                total_alm = total_alm + alm_l
                total_if_az = total_if_az + mse_az.detach()

    if is_multi_net and if_eval is not None:
        for pair_key, pair_data in shared_dict.items():
            pts = pair_data.get("interface_points")
            if pts is not None and pts.shape[0] > 0:
                if pts.device != device:
                    pts = pts.to(device)
                    pair_data["interface_points"] = pts
                alm_l, mse_az = if_eval.compute_alm_pair_loss(
                    pair_key, pair_data["key_a"], pair_data["key_b"], pts
                )
                total_alm = total_alm + alm_l
                total_if_az = total_if_az + mse_az.detach()

    boundary_obj = getattr(sim_domain, "boundary", None)
    hard_bc = bool(getattr(getattr(boundary_obj, "physics_config", None), "hard_boundary_condition", True))
    bc_pts = domains_data.get("boundary_points")
    if not hard_bc and boundary_obj is not None and bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(device)
        pot_val_star = float(getattr(boundary_obj.physics_config, "potential_value", 0.0)) / max(sim_domain.A0, 1e-12)
        az_bc = model.forward_network("background", bc_pts_dev) if is_multi_net else model(bc_pts_dev)
        w_bc = float(getattr(boundary_obj.training_config, "boundary_loss_weight", 1.0))
        total_bc = w_bc * torch.mean((az_bc - pot_val_star) ** 2)

    total_loss = total_energy + total_alm + total_bc

    training_manager_instance.last_loss_tensors = {
        "variational_energy": total_energy.detach(),
        "coenergy": total_coenergy,
        "source_work": total_source_work,
        "interface_alm": total_alm.detach(),
        "interface_Az": total_if_az,
        "boundary_loss": total_bc.detach(),
        "total": total_loss.detach(),
    }
    return total_loss
