import torch
import torch.optim as optim


def pretrain_nu_networks(pinn_instance, domains_data):
    arch = pinn_instance.pinn_architecture_instance
    if arch is None or not hasattr(arch, 'nu_networks') or len(arch.nu_networks) == 0:
        return

    t_cfg = pinn_instance.training_config
    epochs = int(getattr(t_cfg, 'pretrain_nu_epochs', 300))
    lr = float(getattr(t_cfg, 'pretrain_nu_lr', 1e-2))
    sim_domain = pinn_instance.simulation_domain_engine_instance
    domains_dict = domains_data.get("domains", domains_data)

    for p in arch.nu_networks.parameters():
        p.requires_grad_(True)

    optimizer = optim.Adam(arch.nu_networks.parameters(), lr=lr)
    total_loss = None

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        total_loss = None

        for net_key, domain in arch.nu_domain_map.items():
            dom_entry = domains_dict.get(net_key)
            if dom_entry is None:
                continue
            pts = dom_entry["interior_points"].detach()
            if pts.shape[0] == 0:
                continue

            mu_init = max(float(getattr(domain.physics_config, 'relative_permeability', 1.0)), 1e-6)
            nu_target_star = (sim_domain.nu0 / mu_init) / sim_domain.nu0

            nu_pred_star = arch.forward_nu_network(net_key, pts)
            rel_err = ((nu_pred_star - nu_target_star) / (nu_target_star + 1e-6)) ** 2
            dom_loss = torch.mean(rel_err)
            total_loss = dom_loss if total_loss is None else (total_loss + dom_loss)

        if total_loss is None:
            break

        total_loss.backward()
        optimizer.step()

    for p in arch.nu_networks.parameters():
        p.requires_grad_(False)

    final_val = float(total_loss.item()) if total_loss is not None else 0.0
    print(f"Stage 0: Pre-trained auxiliary nu_networks ({epochs} epochs, relative MSE = {final_val:.3e}).")
