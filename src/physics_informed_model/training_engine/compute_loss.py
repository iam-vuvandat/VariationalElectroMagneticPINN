import torch


def materialize_loss_breakdown(training_manager_instance):
    tensors = getattr(training_manager_instance, 'last_loss_tensors', None)
    if not tensors:
        return getattr(training_manager_instance, 'last_loss_breakdown', {})

    vals = torch.stack([
        tensors["variational_energy"],
        tensors["magnetic_coenergy"],
        tensors["source_work"],
        tensors["boundary_loss"],
        tensors["total"]
    ]).tolist()

    breakdown = {
        "variational_energy": vals[0],
        "magnetic_coenergy": vals[1],
        "source_work": vals[2],
        "boundary_loss": vals[3],
        "total": vals[4]
    }
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def compute_loss(training_manager_instance, domains_data):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    total_energy_tensor = zero_tensor
    total_coenergy_det = zero_tensor.detach()
    total_source_work_det = zero_tensor.detach()
    total_bc_tensor = zero_tensor

    domains_dict = domains_data.get("domains", domains_data)
    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    energy_eval = training_manager_instance.energy_evaluator

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        pts = data["interior_points"]
        if pts.device != device:
            pts = pts.to(device)
            data["interior_points"] = pts

        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)
                data["interior_points"] = pts

            A_z_star = model(pts)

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

            dom_energy, dom_coenergy, dom_source_work = energy_eval.compute_domain_energy_functional(
                xy=pts, A_z_star=A_z_star, domain=domain, J_z=jz, H_cx=hx, H_cy=hy
            )

            w_energy = float(getattr(domain.training_config, 'energy_weight', 1.0))
            total_energy_tensor = total_energy_tensor + (w_energy * dom_energy)
            total_coenergy_det = total_coenergy_det + dom_coenergy.detach()
            total_source_work_det = total_source_work_det + dom_source_work.detach()

    boundary_obj = getattr(sim_domain, 'boundary', None)
    bc_pts = domains_data.get("boundary_points")
    use_hard_bc = bool(getattr(boundary_obj.physics_config, 'hard_boundary_condition', True)) if boundary_obj else False

    if boundary_obj is not None and not use_hard_bc and bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(device)
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
        Az_bc_pred = model(bc_pts_dev)
        raw_bc_loss = torch.mean((Az_bc_pred - pot_val_star) ** 2)
        w_bc = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0))
        total_bc_tensor = w_bc * raw_bc_loss

    total_loss = total_energy_tensor + total_bc_tensor

    training_manager_instance.last_loss_tensors = {
        "variational_energy": total_energy_tensor.detach(),
        "magnetic_coenergy": total_coenergy_det,
        "source_work": total_source_work_det,
        "boundary_loss": total_bc_tensor.detach(),
        "total": total_loss.detach()
    }

    return total_loss
