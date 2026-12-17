import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import Normalize
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY
from training_engine.resolve_domain_net_key import resolve_domain_net_key

ANSYS_FEM_HEX_COLORS = [
    "#0000FF", "#0036FF", "#006BFF", "#00A1FF", "#00D7FF",
    "#00FFF2", "#00FFBC", "#00FF86", "#00FF51", "#00FF1B",
    "#1BFF00", "#51FF00", "#86FF00", "#BCFF00", "#F2FF00",
    "#FFD700", "#FFA100", "#FF6B00", "#FF3600", "#FF0000",
]


def _evaluate_domain_reluctivity_for_plot(pinn_instance, model, sim_domain, domain, net_key, sub_pts, sub_B_mag, device):
    t_cfg = getattr(pinn_instance, "training_config", None)
    use_fpi_energy = bool(getattr(t_cfg, "enable_nonlinear_adaptation_stage", True))
    if (
        bool(getattr(domain.physics_config, "is_nonlinear", False))
        and getattr(domain, "domain_name", "") != "background"
        and hasattr(model, "nu_networks")
        and net_key in model.nu_networks
    ):
        nu_star_net = model.forward_nu_network(net_key, sub_pts)
        energy_nu_star = nu_star_net.to(device) if use_fpi_energy else None
        return (nu_star_net * sim_domain.nu0).to(device), energy_nu_star

    if getattr(domain.physics_config, "is_nonlinear", False):
        return domain.evaluate_reluctivity(sub_pts, B_magnitude_tensor=sub_B_mag, is_nonlinear=True).to(device), None

    return domain.evaluate_reluctivity(sub_pts, is_nonlinear=False).to(device), None


def save_frame(visualizer_instance, epoch, loss_value, domains_data, loss_breakdown=None):
    tm = getattr(visualizer_instance.electro_magnetic_pinn, "training_manager_instance", None)
    if loss_breakdown is None and tm is not None:
        loss_breakdown = getattr(tm, "last_loss_breakdown", {})
    if loss_breakdown is None:
        loss_breakdown = {}

    if not visualizer_instance.epoch_history or visualizer_instance.epoch_history[-1] != int(epoch):
        visualizer_instance.record_history(epoch, loss_value, loss_breakdown=loss_breakdown)

    pinn_instance = visualizer_instance.electro_magnetic_pinn
    model = pinn_instance.pinn_architecture_instance
    energy_evaluator = pinn_instance.variational_energy_loss_instance
    sim_domain = pinn_instance.simulation_domain_engine_instance
    vis_cfg = pinn_instance.visualization_config

    model.eval()
    device = next(model.parameters()).device
    eval_points = visualizer_instance.eval_points_tensor.to(device)
    is_multi_net = hasattr(model, "networks")

    with torch.no_grad():
        phys_props = sim_domain.evaluate_global_physical_properties(eval_points)
        mat_id = phys_props["material_classification"].view(-1)

    A_z_phys = torch.zeros((eval_points.shape[0], 1), device=device)
    B_x_phys = torch.zeros((eval_points.shape[0], 1), device=device)
    B_y_phys = torch.zeros((eval_points.shape[0], 1), device=device)
    nu_phys_all = torch.full((eval_points.shape[0], 1), VACUUM_RELUCTIVITY, device=device)
    energy_density_all = torch.zeros((eval_points.shape[0], 1), device=device)

    if not is_multi_net:
        pts_all_req = eval_points.detach().clone().requires_grad_(True)
        az_all_star = model(pts_all_req)
        grad_all = torch.autograd.grad(
            outputs=az_all_star, inputs=pts_all_req,
            grad_outputs=torch.ones_like(az_all_star), create_graph=False
        )[0]
        az_all_star = az_all_star.detach()
        grad_all = grad_all.detach()

    for domain in sim_domain.domains_list:
        d_id = domain.domain_id
        net_key = resolve_domain_net_key(domain, model)
        mask_flat = (mat_id == float(d_id))
        if not mask_flat.any():
            continue

        if is_multi_net:
            sub_pts = eval_points[mask_flat].detach().clone().requires_grad_(True)
            sub_Az_star = model.forward_network(net_key, sub_pts)
            sub_grad = torch.autograd.grad(
                outputs=sub_Az_star, inputs=sub_pts,
                grad_outputs=torch.ones_like(sub_Az_star), create_graph=False
            )[0]
        else:
            sub_pts = eval_points[mask_flat].detach()
            sub_Az_star = az_all_star[mask_flat]
            sub_grad = grad_all[mask_flat]

        with torch.no_grad():
            Az_sub_phys = sub_Az_star * sim_domain.A0
            Bx_sub_phys = sub_grad[:, 1:2] * sim_domain.A0
            By_sub_phys = -sub_grad[:, 0:1] * sim_domain.A0
            sub_B_mag = torch.sqrt(Bx_sub_phys ** 2 + By_sub_phys ** 2 + 1e-16)

            nu_dom, nu_star_net = _evaluate_domain_reluctivity_for_plot(
                pinn_instance, model, sim_domain, domain, net_key, sub_pts, sub_B_mag, device
            )

            hx_dom, hy_dom = domain.evaluate_magnetization_vector(sub_pts)
            hx_dom, hy_dom = hx_dom.to(device), hy_dom.to(device)
            jz_dom = domain.evaluate_current_density(sub_pts).to(device)

            Bx_sub_star = sub_grad[:, 1:2] * sim_domain.L0
            By_sub_star = -sub_grad[:, 0:1] * sim_domain.L0
            if nu_star_net is not None:
                w_mag_star = 0.5 * nu_star_net * (Bx_sub_star ** 2 + By_sub_star ** 2)
            else:
                w_mag_phys = domain.evaluate_coenergy_density(sub_pts, B_magnitude_tensor=sub_B_mag).to(device)
                w_mag_star = w_mag_phys / energy_evaluator.E0

            source_work_star = ((jz_dom * sim_domain.L0) / sim_domain.H0) * sub_Az_star + (
                (hx_dom / sim_domain.H0) * Bx_sub_star + (hy_dom / sim_domain.H0) * By_sub_star
            )
            e_dens_star = w_mag_star - source_work_star

            A_z_phys[mask_flat] = Az_sub_phys
            B_x_phys[mask_flat] = Bx_sub_phys
            B_y_phys[mask_flat] = By_sub_phys
            nu_phys_all[mask_flat] = nu_dom
            energy_density_all[mask_flat] = e_dens_star

    res = visualizer_instance.resolution
    A_z_np = A_z_phys.cpu().numpy().reshape(res, res)
    B_x_np = B_x_phys.cpu().numpy().reshape(res, res)
    B_y_np = B_y_phys.cpu().numpy().reshape(res, res)
    B_mag_np = np.sqrt(B_x_np ** 2 + B_y_np ** 2)
    mu_r_np = (VACUUM_RELUCTIVITY / torch.clamp(nu_phys_all, min=1e-6)).cpu().numpy().reshape(res, res)
    energy_np = energy_density_all.cpu().numpy().reshape(res, res)

    fig, axs = plt.subplots(2, 3, figsize=(18, 11))
    n_levels = getattr(vis_cfg, "contour_levels", 60)

    def draw_outlines(ax_t):
        for dom in sim_domain.domains_list:
            if getattr(dom, "domain_name", "") != "background" and dom.geometry_config.outline is not None:
                arr = np.array(dom.geometry_config.outline)
                closed = np.vstack([arr, arr[0]])
                ax_t.plot(closed[:, 0], closed[:, 1], color="#111111", linestyle="--", linewidth=0.7, alpha=0.6)

    e_min = float(np.percentile(energy_np, 0.5))
    e_max = float(np.percentile(energy_np, 99.5))
    if e_max <= e_min:
        e_max = e_min + 1e-12
    c_e = axs[0, 0].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, np.clip(energy_np, e_min, e_max),
        levels=np.linspace(e_min, e_max, n_levels), cmap=getattr(vis_cfg, "energy_cmap", "coolwarm")
    )
    fig.colorbar(c_e, ax=axs[0, 0], label=r"Energy Density $\pi^*$")
    draw_outlines(axs[0, 0])
    axs[0, 0].set_title("Energy density map")
    axs[0, 0].set_aspect("equal")

    steps = visualizer_instance.epoch_history
    axs[0, 1].plot(steps, visualizer_instance.energy_history, label=r"Total Energy $\Pi^*$")
    axs[0, 1].set_title("Energy history")
    axs[0, 1].grid(True, ls="--", alpha=0.25)
    axs[0, 1].legend()

    axs[0, 2].plot(steps, visualizer_instance.bc_loss_history, label="BC loss")
    axs[0, 2].set_yscale("log")
    axs[0, 2].set_title("BC loss history")
    axs[0, 2].grid(True, ls="--", alpha=0.25)
    axs[0, 2].legend()

    mur_min = vis_cfg.mur_vmin if vis_cfg.mur_vmin is not None else 0.0
    mur_max = vis_cfg.mur_vmax if vis_cfg.mur_vmax is not None else 3000.0
    c_mu = axs[1, 0].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, np.clip(mu_r_np, mur_min, mur_max),
        levels=np.linspace(mur_min, mur_max, n_levels), cmap=vis_cfg.mur_cmap,
        norm=Normalize(vmin=mur_min, vmax=mur_max)
    )
    fig.colorbar(c_mu, ax=axs[1, 0], label=r"$\mu_r$")
    draw_outlines(axs[1, 0])
    axs[1, 0].set_title("Permeability map (net_nu)")
    axs[1, 0].set_aspect("equal")

    az_min = float(np.min(A_z_np))
    az_max = float(np.max(A_z_np))
    if az_max <= az_min:
        az_max = az_min + 1e-12
    c_az = axs[1, 1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, A_z_np,
        levels=np.linspace(az_min, az_max, n_levels), cmap=vis_cfg.az_cmap
    )
    fig.colorbar(c_az, ax=axs[1, 1], label=r"$A_z$ (Wb/m)")
    draw_outlines(axs[1, 1])
    axs[1, 1].set_title("Az map")
    axs[1, 1].set_aspect("equal")

    b_max = float(vis_cfg.b_mag_vmax) if getattr(vis_cfg, "b_mag_vmax", None) is not None else float(np.percentile(B_mag_np, 99.5))
    b_min = float(vis_cfg.b_mag_vmin) if getattr(vis_cfg, "b_mag_vmin", None) is not None else 0.0
    if b_max <= b_min:
        b_max = b_min + 1e-12
    cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=100)
    levels_b = np.linspace(b_min, b_max, 101)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    c_b = axs[1, 2].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, np.clip(B_mag_np, b_min, b_max),
        levels=levels_b, cmap=cmap_b, norm=norm_b
    )
    fig.colorbar(c_b, ax=axs[1, 2], label="|B| (T)")
    draw_outlines(axs[1, 2])
    axs[1, 2].set_title("|B| map")
    axs[1, 2].set_aspect("equal")

    if is_multi_net:
        title_mode = "Weak-Form XPINN (ALM + FPI)"
    else:
        n_cfg = getattr(pinn_instance, "network_config", None)
        has_sdf = bool(getattr(n_cfg, "use_sdf_features", False))
        has_ff = bool(getattr(n_cfg, "fourier_features", False))
        if not has_sdf and not has_ff:
            title_mode = "Weak-Form C0 PINN (Pure MLP + FPI)"
        else:
            title_mode = "Weak-Form C0 PINN (FPI)"

    fig.suptitle(f"{title_mode}: Step {epoch}", fontsize=15)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    frame_name = os.path.join(visualizer_instance.output_directory, f"frame_{len(visualizer_instance.frame_paths) + 1:05d}.png")
    plt.savefig(frame_name, dpi=100)
    plt.close(fig)
    visualizer_instance.frame_paths.append(frame_name)
    model.train()

    if getattr(vis_cfg, "display_colab_frames", False):
        try:
            from IPython.display import Image, display, clear_output
            clear_output(wait=True)
            print(f"Live Colab frame saved at step {epoch}: {frame_name}")
            display(Image(filename=frame_name))
        except Exception:
            pass
