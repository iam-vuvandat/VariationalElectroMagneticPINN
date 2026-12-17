import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def evaluate_fields(pinn_instance, points_tensor, return_numpy=False):
    pinn_arch = pinn_instance.pinn_architecture_instance
    sim_domain = pinn_instance.simulation_domain_engine_instance
    device = points_tensor.device

    if hasattr(pinn_arch, "networks"):
        with torch.no_grad():
            phys_props = sim_domain.evaluate_global_physical_properties(points_tensor)
            mat_id = phys_props["material_classification"].view(-1)

        A_z_phys = torch.zeros((points_tensor.shape[0], 1), dtype=points_tensor.dtype, device=device)
        B_x_phys = torch.zeros((points_tensor.shape[0], 1), dtype=points_tensor.dtype, device=device)
        B_y_phys = torch.zeros((points_tensor.shape[0], 1), dtype=points_tensor.dtype, device=device)

        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, pinn_arch)
            mask_flat = (mat_id == float(d_id))
            if mask_flat.any():
                sub_pts = points_tensor[mask_flat].detach().clone().requires_grad_(True)
                Az_star = pinn_arch.forward_network(net_key, sub_pts)
                grad_star = torch.autograd.grad(
                    outputs=Az_star,
                    inputs=sub_pts,
                    grad_outputs=torch.ones_like(Az_star),
                    create_graph=False,
                )[0]

                A_z_phys[mask_flat] = (Az_star * sim_domain.A0).detach()
                B_x_phys[mask_flat] = (grad_star[:, 1:2] * sim_domain.A0).detach()
                B_y_phys[mask_flat] = (-grad_star[:, 0:1] * sim_domain.A0).detach()
    else:
        pts_req = points_tensor.detach().clone().requires_grad_(True)
        Az_star = pinn_arch(pts_req)
        grad_star = torch.autograd.grad(
            outputs=Az_star,
            inputs=pts_req,
            grad_outputs=torch.ones_like(Az_star),
            create_graph=False,
        )[0]
        A_z_phys = (Az_star * sim_domain.A0).detach()
        B_x_phys = (grad_star[:, 1:2] * sim_domain.A0).detach()
        B_y_phys = (-grad_star[:, 0:1] * sim_domain.A0).detach()

    if return_numpy:
        return (
            A_z_phys.detach().cpu().numpy(),
            B_x_phys.detach().cpu().numpy(),
            B_y_phys.detach().cpu().numpy(),
        )
    return A_z_phys.detach(), B_x_phys.detach(), B_y_phys.detach()
