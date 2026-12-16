import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def materialize_loss_breakdown(training_manager_instance):
    tensors = getattr(training_manager_instance, 'last_loss_tensors', None)
    if not tensors:
        return getattr(training_manager_instance, 'last_loss_breakdown', {})

    vals = torch.stack([
        tensors["variational_energy"],
        tensors["magnetic_coenergy"],
        tensors["source_work"],
        tensors["interface_Az"],
        tensors["boundary_loss"],
        tensors["weighted_interface"],
        tensors["total"]
    ]).tolist()

    breakdown = {
        "variational_energy": vals[0],
        "magnetic_coenergy": vals[1],
        "source_work": vals[2],
        "interface_Az": vals[3],
        "boundary_loss": vals[4],
        "weighted_interface": vals[5],
        "total": vals[6]
    }
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def materialize_domain_az_breakdown(training_manager_instance):
    az_tensors = getattr(training_manager_instance, 'last_domain_az_tensors', None)
    if not az_tensors:
        return getattr(training_manager_instance, 'last_domain_az_breakdown', {})

    model = getattr(training_manager_instance, 'model', None)
    domain_map = getattr(model, 'domain_map', {}) if model is not None else {}

    keys = list(az_tensors.keys())
    vals = torch.stack([az_tensors[k] for k in keys]).tolist()
    breakdown = {}
    for k, v in zip(keys, vals):
        dom = domain_map.get(k)
        label = getattr(dom, 'domain_name', k) if dom is not None else k
        breakdown[label] = v

    training_manager_instance.last_domain_az_breakdown = breakdown
    return breakdown


def compute_loss(training_manager_instance, domains_data):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    total_energy_tensor = zero_tensor
    total_coenergy_det = zero_tensor.detach()
    total_source_work_det = zero_tensor.detach()
    total_az_tensor = zero_tensor
    total_bc_tensor = zero_tensor

    az_if_sum = zero_tensor.detach()
    weighted_if_sum = zero_tensor.detach()

    domain_az_raw_sums = {nk: zero_tensor.detach() for nk in model.networks.keys()}

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    bg_domain = sim_domain.background_domain
    if_eval = training_manager_instance.interface_evaluator
    energy_eval = training_manager_instance.energy_evaluator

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

            A_z_star = model.forward_network(net_key, pts)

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

        outer_pts = data.get("outer_surface_points", data.get("surface_points"))
        if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
            if outer_pts.device != device:
                outer_pts = outer_pts.to(device)
                data["outer_surface_points"] = outer_pts

            w_az_weighted, val_l = if_eval.compute_pair_potential_loss(
                key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain, pts=outer_pts
            )
            w_if = float(getattr(domain.training_config, 'interface_weight', 1.0))
            total_az_tensor = total_az_tensor + (w_if * w_az_weighted)

            val_det = val_l.detach()
            az_if_sum = az_if_sum + val_det
            weighted_if_sum = weighted_if_sum + (w_if * w_az_weighted).detach()

            if net_key in domain_az_raw_sums:
                domain_az_raw_sums[net_key] = domain_az_raw_sums[net_key] + 0.5 * val_det
            if 'background' in domain_az_raw_sums:
                domain_az_raw_sums['background'] = domain_az_raw_sums['background'] + 0.5 * val_det

    for pair_key, pair_data in shared_dict.items():
        pts = pair_data["interface_points"]
        if pts.shape[0] > 0:
            if pts.device != device:
                pts = pts.to(device)
                pair_data["interface_points"] = pts

            key_a = pair_data["key_a"]
            key_b = pair_data["key_b"]
            dom_a = pair_data["domain_a"]
            dom_b = pair_data["domain_b"]

            w_az_weighted, val_l = if_eval.compute_pair_potential_loss(
                key_a=key_a, domain_a=dom_a, key_b=key_b, domain_b=dom_b, pts=pts
            )
            w_if = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_weight', 1.0))
            )
            total_az_tensor = total_az_tensor + (w_if * w_az_weighted)

            val_det = val_l.detach()
            az_if_sum = az_if_sum + val_det
            weighted_if_sum = weighted_if_sum + (w_if * w_az_weighted).detach()

            if key_a in domain_az_raw_sums:
                domain_az_raw_sums[key_a] = domain_az_raw_sums[key_a] + 0.5 * val_det
            if key_b in domain_az_raw_sums:
                domain_az_raw_sums[key_b] = domain_az_raw_sums[key_b] + 0.5 * val_det

    boundary_obj = getattr(sim_domain, 'boundary', None)
    bc_pts = domains_data.get("boundary_points")
    use_hard_bc = bool(getattr(boundary_obj.physics_config, 'hard_boundary_condition', True)) if boundary_obj else False

    if boundary_obj is not None and not use_hard_bc and bc_pts is not None and bc_pts.shape[0] > 0:
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
        cached_bc_groups = domains_data.get("_cached_bc_groups")
        if cached_bc_groups is None:
            bc_pts_dev = bc_pts.to(device)
            with torch.no_grad():
                phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
                mat_id = phys_props["material_classification"].view(-1)
                cached_bc_groups = []
                total_bc_count = 0
                for domain in sim_domain.domains_list:
                    d_id = domain.domain_id
                    net_key = resolve_domain_net_key(domain, model)
                    mask = (mat_id == float(d_id))
                    if mask.any():
                        sub_pts = bc_pts_dev[mask].detach()
                        cached_bc_groups.append((net_key, sub_pts))
                        total_bc_count += sub_pts.shape[0]
            domains_data["_cached_bc_groups"] = (cached_bc_groups, total_bc_count)
        else:
            cached_bc_groups, total_bc_count = cached_bc_groups

        if total_bc_count > 0:
            sq_err_sum = zero_tensor
            for net_key, sub_pts in cached_bc_groups:
                Az_bc_pred = model.forward_network(net_key, sub_pts)
                sq_err_sum = sq_err_sum + torch.sum((Az_bc_pred - pot_val_star) ** 2)
            raw_bc_loss = sq_err_sum / float(total_bc_count)
            w_bc = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0))
            total_bc_tensor = w_bc * raw_bc_loss

    total_loss = total_energy_tensor + total_az_tensor + total_bc_tensor

    training_manager_instance.last_domain_az_tensors = domain_az_raw_sums
    training_manager_instance.last_loss_tensors = {
        "variational_energy": total_energy_tensor.detach(),
        "magnetic_coenergy": total_coenergy_det,
        "source_work": total_source_work_det,
        "interface_Az": az_if_sum,
        "boundary_loss": total_bc_tensor.detach(),
        "weighted_interface": weighted_if_sum,
        "total": total_loss.detach()
    }

    return total_loss
