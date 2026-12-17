import torch
import torch.optim as optim


def fit_nu_network_step(pinn_instance, domains_data, f_iter):
    arch = pinn_instance.pinn_architecture_instance
    if arch is None or not hasattr(arch, 'nu_networks') or len(arch.nu_networks) == 0:
        return {"alpha": 0.0, "max_nu_diff": 0.0, "max_net_rel_l2_nu": 0.0, "max_net_rel_l2_mu": 0.0}

    t_cfg = pinn_instance.training_config
    sim_domain = pinn_instance.simulation_domain_engine_instance
    domains_dict = domains_data.get("domains", domains_data)

    if f_iter == 0:
        alpha = float(getattr(t_cfg, 'fpi_initial_alpha_damping', 1.0))
    else:
        alpha = float(getattr(t_cfg, 'fpi_alpha_damping', 0.3))

    fit_epochs = int(getattr(t_cfg, 'fit_nu_epochs', 250))
    fit_lr = float(getattr(t_cfg, 'fit_nu_lr', 3e-3))

    targets_by_key = {}
    max_nu_diff = 0.0

    arch.eval()
    for net_key, domain in arch.nu_domain_map.items():
        dom_entry = domains_dict.get(net_key)
        if dom_entry is None:
            continue
        pts = dom_entry["interior_points"].detach().clone().requires_grad_(True)
        if pts.shape[0] == 0:
            continue

        if hasattr(arch, 'forward_network'):
            Az_star = arch.forward_network(net_key, pts)
        else:
            Az_star = arch(pts)

        grad_star = torch.autograd.grad(
            outputs=Az_star,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_star),
            create_graph=False
        )[0]

        with torch.no_grad():
            Bx_star = grad_star[:, 1:2] * sim_domain.L0
            By_star = -grad_star[:, 0:1] * sim_domain.L0
            B_mag_phys = torch.sqrt(Bx_star ** 2 + By_star ** 2 + 1e-12) * sim_domain.B0

            nu_bh_phys = domain.evaluate_reluctivity(
                pts, B_magnitude_tensor=B_mag_phys, is_nonlinear=True
            )
            nu_bh_star = nu_bh_phys / sim_domain.nu0

            nu_old_star = arch.forward_nu_network(net_key, pts)
            nu_target_star = (1.0 - alpha) * nu_old_star + alpha * nu_bh_star

            diff_val = float(torch.max(torch.abs(nu_target_star - nu_old_star)).item())
            if diff_val > max_nu_diff:
                max_nu_diff = diff_val

            targets_by_key[net_key] = (pts.detach(), nu_target_star.detach())

    if not targets_by_key:
        arch.train()
        return {"alpha": alpha, "max_nu_diff": 0.0, "max_net_rel_l2_nu": 0.0, "max_net_rel_l2_mu": 0.0}

    for p in arch.nu_networks.parameters():
        p.requires_grad_(True)

    optimizer = optim.Adam(arch.nu_networks.parameters(), lr=fit_lr)

    for _ in range(fit_epochs):
        optimizer.zero_grad(set_to_none=True)
        total_fit_loss = None

        for net_key, (pts_det, nu_target) in targets_by_key.items():
            nu_pred = arch.forward_nu_network(net_key, pts_det)
            rel_err = ((nu_pred - nu_target) / (nu_target + 1e-6)) ** 2
            dom_loss = torch.mean(rel_err)
            total_fit_loss = dom_loss if total_fit_loss is None else (total_fit_loss + dom_loss)

        total_fit_loss.backward()
        optimizer.step()

    max_net_rel_l2_nu = 0.0
    max_net_rel_l2_mu = 0.0

    with torch.no_grad():
        for net_key, (pts_det, nu_target) in targets_by_key.items():
            nu_pred = arch.forward_nu_network(net_key, pts_det)
            rel_l2_nu = float(
                (torch.norm(nu_pred - nu_target) / (torch.norm(nu_target) + 1e-12)).item()
            )
            mu_pred = 1.0 / torch.clamp(nu_pred, min=1e-8)
            mu_target = 1.0 / torch.clamp(nu_target, min=1e-8)
            rel_l2_mu = float(
                (torch.norm(mu_pred - mu_target) / (torch.norm(mu_target) + 1e-12)).item()
            )
            max_net_rel_l2_nu = max(max_net_rel_l2_nu, rel_l2_nu)
            max_net_rel_l2_mu = max(max_net_rel_l2_mu, rel_l2_mu)

    for p in arch.nu_networks.parameters():
        p.requires_grad_(False)

    arch.train()
    return {
        "alpha": alpha,
        "max_nu_diff": max_nu_diff,
        "max_net_rel_l2_nu": max_net_rel_l2_nu,
        "max_net_rel_l2_mu": max_net_rel_l2_mu
    }
