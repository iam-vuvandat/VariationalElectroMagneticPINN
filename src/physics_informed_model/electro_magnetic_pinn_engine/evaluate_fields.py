import torch


def evaluate_fields(pinn_instance, points_tensor, return_numpy=False):
    pinn_arch = pinn_instance.pinn_architecture_instance
    pts = points_tensor.detach().clone().requires_grad_(True)

    Az_star = pinn_arch(pts)
    grad_star = torch.autograd.grad(
        outputs=Az_star,
        inputs=pts,
        grad_outputs=torch.ones_like(Az_star),
        create_graph=False
    )[0]

    A_z_phys = (Az_star * pinn_instance.A0).detach()
    B_x_phys = (grad_star[:, 1:2] * pinn_instance.A0).detach()
    B_y_phys = (-grad_star[:, 0:1] * pinn_instance.A0).detach()

    if return_numpy:
        return (
            A_z_phys.cpu().numpy(),
            B_x_phys.cpu().numpy(),
            B_y_phys.cpu().numpy()
        )

    return A_z_phys, B_x_phys, B_y_phys
