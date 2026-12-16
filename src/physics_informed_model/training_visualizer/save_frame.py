import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm, Normalize
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY
from training_engine.resolve_domain_net_key import resolve_domain_net_key

ANSYS_FEM_HEX_COLORS = [
    '#0000FF', '#0036FF', '#006BFF', '#00A1FF', '#00D7FF',
    '#00FFF2', '#00FFBC', '#00FF86', '#00FF51', '#00FF1B',
    '#1BFF00', '#51FF00', '#86FF00', '#BCFF00', '#F2FF00',
    '#FFD700', '#FFA100', '#FF6B00', '#FF3600', '#FF0000'
]


def save_frame(visualizer_instance, epoch, loss_value, domains_data, loss_breakdown=None):
    tm = getattr(visualizer_instance.electro_magnetic_pinn, 'training_manager_instance', None)
    if loss_breakdown is None and tm is not None:
        loss_breakdown = getattr(tm, 'last_loss_breakdown', {})
    if loss_breakdown is None:
        loss_breakdown = {}

    if not visualizer_instance.epoch_history or visualizer_instance.epoch_history[-1] != int(epoch):
        visualizer_instance.record_history(epoch, loss_value, loss_breakdown=loss_breakdown)

    model = visualizer_instance.electro_magnetic_pinn.pinn_architecture_instance
    energy_evaluator = visualizer_instance.electro_magnetic_pinn.variational_energy_loss_instance
    interface_evaluator = visualizer_instance.electro_magnetic_pinn.interface_loss_instance
    sim_domain = visualizer_instance.electro_magnetic_pinn.simulation_domain_engine_instance
    vis_cfg = visualizer_instance.electro_magnetic_pinn.visualization_config

    model.eval()
    computation_device = next(model.parameters()).device
    eval_points = visualizer_instance.eval_points_tensor.to(computation_device).detach().clone().requires_grad_(True)

    with torch.no_grad():
        phys_props = sim_domain.evaluate_global_physical_properties(eval_points)
        mat_id = phys_props["material_classification"].view(-1)

    A_z_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_x_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_y_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    nu_phys_all = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    energy_density_all = torch.zeros((eval_points.shape[0], 1), device=computation_device)

    for domain in sim_domain.domains_list:
        d_id = domain.domain_id
        net_key = resolve_domain_net_key(domain, model)
        mask_flat = (mat_id == float(d_id))
        if mask_flat.any():
            sub_pts = eval_points[mask_flat].detach().clone().requires_grad_(True)
            Az_sub_star = model.forward_network(net_key, sub_pts)
            grad_sub_star = torch.autograd.grad(
                outputs=Az_sub_star, inputs=sub_pts,
                grad_outputs=torch.ones_like(Az_sub_star), create_graph=True
            )[0]
            Az_sub_phys = Az_sub_star * sim_domain.A0
            Bx_sub_phys = grad_sub_star[:, 1:2] * sim_domain.A0
            By_sub_phys = -grad_sub_star[:, 0:1] * sim_domain.A0
            B_mag_sub = torch.sqrt(Bx_sub_phys ** 2 + By_sub_phys ** 2 + 1e-16)

            if getattr(domain.physics_config, 'is_nonlinear', False):
                nu_dom = domain.evaluate_reluctivity(sub_pts, B_magnitude_tensor=B_mag_sub, is_nonlinear=True).to(computation_device)
            else:
                nu_dom = domain.evaluate_reluctivity(sub_pts, is_nonlinear=False).to(computation_device)

            hx_dom, hy_dom = domain.evaluate_magnetization_vector(sub_pts)
            hx_dom, hy_dom = hx_dom.to(computation_device), hy_dom.to(computation_device)
            jz_dom = domain.evaluate_current_density(sub_pts).to(computation_device)

            e_dens_star, _, _ = energy_evaluator.compute_pointwise_energy_terms(
                xy=sub_pts, A_z_star=Az_sub_star, domain=domain, J_z=jz_dom, H_cx=hx_dom, H_cy=hy_dom
            )

            A_z_phys[mask_flat] = Az_sub_phys.detach()
            B_x_phys[mask_flat] = Bx_sub_phys.detach()
            B_y_phys[mask_flat] = By_sub_phys.detach()
            nu_phys_all[mask_flat] = nu_dom.detach()
            energy_density_all[mask_flat] = e_dens_star.detach()

    A_z_numpy = A_z_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_x_numpy = B_x_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_y_numpy = B_y_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_mag_numpy = np.sqrt(B_x_numpy ** 2 + B_y_numpy ** 2)
    mu_r_numpy = (VACUUM_RELUCTIVITY / torch.clamp(nu_phys_all, min=1e-6)).cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    energy_numpy = energy_density_all.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})

    if_coords_list = []
    err_az_list = []

    if interface_evaluator is not None:
        for key, d in domains_dict.items():
            domain = d["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            outer_pts = d.get("outer_surface_points", d.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
                pts_req = outer_pts.to(computation_device).detach()
                with torch.no_grad():
                    e_az = interface_evaluator.compute_pointwise_potential_continuity(
                        key_a=net_key, key_b='background', pts=pts_req
                    )
                if_coords_list.append(pts_req.cpu().numpy())
                err_az_list.append(e_az.cpu().numpy().ravel())

        for pair_key, pair_data in shared_dict.items():
            s_pts = pair_data.get("interface_points")
            if s_pts is not None and s_pts.shape[0] > 0:
                pts_req = s_pts.to(computation_device).detach()
                with torch.no_grad():
                    e_az = interface_evaluator.compute_pointwise_potential_continuity(
                        key_a=pair_data["key_a"], key_b=pair_data["key_b"], pts=pts_req
                    )
                if_coords_list.append(pts_req.cpu().numpy())
                err_az_list.append(e_az.cpu().numpy().ravel())

    if if_coords_list:
        if_coords_all = np.vstack(if_coords_list)
        err_az_all = np.concatenate(err_az_list)
    else:
        if_coords_all = np.empty((0, 2))
        err_az_all = np.empty((0,))

    bc_pts = domains_data.get("boundary_points")
    bc_coords_np = np.empty((0, 2))
    err_bc_all = np.empty((0,))
    boundary_obj = getattr(sim_domain, 'boundary', None)

    if bc_pts is not None and bc_pts.shape[0] > 0 and boundary_obj is not None:
        bc_pts_dev = bc_pts.to(computation_device)
        bc_coords_np = bc_pts.cpu().detach().numpy()
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
        bc_phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
        bc_mat_id = bc_phys_props["material_classification"].view(-1)

        err_bc_list = []
        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, model)
            mask = (bc_mat_id == float(d_id))
            if mask.any():
                sub_pts = bc_pts_dev[mask]
                with torch.no_grad():
                    Az_bc_pred = model.forward_network(net_key, sub_pts)
                    sq_err = (Az_bc_pred - pot_val_star) ** 2
                err_bc_list.append(sq_err.cpu().view(-1).numpy())
        if err_bc_list:
            err_bc_all = np.concatenate(err_bc_list)

    fig, axs = plt.subplots(3, 4, figsize=(24, 15))
    n_levels = getattr(vis_cfg, 'contour_levels', 60)

    ax_pts = axs[0, 0]
    ax_pts.set_title("Quadrature & interface points", fontsize=11, fontweight='bold')
    point_color = '#000000'

    for key, d in domains_dict.items():
        int_pts = d.get("interior_points")
        if int_pts is not None and int_pts.shape[0] > 0:
            pts_np = int_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=0.6, color=point_color, marker='o', linewidths=0, alpha=0.55)
        surf_pts = d.get("outer_surface_points", d.get("surface_points"))
        if surf_pts is not None and surf_pts.shape[0] > 0:
            pts_np = surf_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=point_color, marker='o', linewidths=0, alpha=0.85)

    for pair_key, pair_data in shared_dict.items():
        if_pts = pair_data.get("interface_points")
        if if_pts is not None and if_pts.shape[0] > 0:
            pts_np = if_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=point_color, marker='o', linewidths=0, alpha=0.95)

    if bc_pts is not None and bc_pts.shape[0] > 0:
        ax_pts.scatter(bc_coords_np[:, 0], bc_coords_np[:, 1], s=1.5, color=point_color, marker='o', linewidths=0, alpha=0.9)

    def draw_domain_outlines(ax_target, color='#111111', linestyle='-', linewidth=1.0, alpha=0.85):
        for dom in sim_domain.domains_list:
            if getattr(dom, 'domain_name', '') != 'background' and dom.geometry_config.outline is not None:
                outline = np.array(dom.geometry_config.outline)
                closed_poly = np.vstack([outline, outline[0]])
                ax_target.plot(
                    closed_poly[:, 0], closed_poly[:, 1],
                    color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=5
                )
                holes_cfg = getattr(dom.geometry_config, 'holes', None)
                if holes_cfg:
                    for hole_outline in holes_cfg:
                        if hole_outline is not None and len(hole_outline) >= 3:
                            hole_arr = np.array(hole_outline)
                            closed_hole = np.vstack([hole_arr, hole_arr[0]])
                            ax_target.plot(
                                closed_hole[:, 0], closed_hole[:, 1],
                                color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=5
                            )

    draw_domain_outlines(ax_pts, color='#555555', linestyle='--', linewidth=0.8, alpha=0.6)
    ax_pts.set_xlim(visualizer_instance.x_bounds)
    ax_pts.set_ylim(visualizer_instance.y_bounds)
    ax_pts.set_aspect('equal')

    e_min = float(vis_cfg.energy_vmin) if getattr(vis_cfg, 'energy_vmin', None) is not None else float(np.min(energy_numpy))
    e_max = float(vis_cfg.energy_vmax) if getattr(vis_cfg, 'energy_vmax', None) is not None else float(np.max(energy_numpy))
    if e_max <= e_min:
        e_max = e_min + 1e-12
    energy_clamped = np.clip(energy_numpy, e_min, e_max)
    levels_e = np.linspace(e_min, e_max, n_levels)
    contour_e = axs[0, 1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, energy_clamped,
        levels=levels_e, cmap=getattr(vis_cfg, 'energy_cmap', 'coolwarm')
    )
    cbar_e = fig.colorbar(contour_e, ax=axs[0, 1])
    cbar_e.set_label(r"Variational Energy Density $\pi^*$", fontsize=9)
    draw_domain_outlines(axs[0, 1], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[0, 1].set_title("Energy density map", fontsize=11, fontweight='bold')
    axs[0, 1].set_aspect('equal')

    ax_energy_hist = axs[0, 2]
    steps = visualizer_instance.epoch_history
    ax_energy_hist.plot(steps, visualizer_instance.energy_history, label=r"Total Energy $\Pi^*$", color="#1f77b4", linewidth=1.4)
    ax_energy_hist.plot(steps, visualizer_instance.coenergy_history, label=r"Co-energy $\int w_{\mathrm{mag}}^*$", color="#2ca02c", linewidth=1.1, linestyle="--")
    ax_energy_hist.plot(steps, visualizer_instance.source_work_history, label=r"Source Work", color="#ff7f0e", linewidth=1.1, linestyle=":")
    ax_energy_hist.set_title("Variational energy history", fontsize=11, fontweight='bold')
    ax_energy_hist.set_xlabel("Step")
    ax_energy_hist.set_ylabel("Dimensionless Energy")
    ax_energy_hist.grid(True, which="both", ls="--", alpha=0.25)
    ax_energy_hist.legend(loc="upper right", fontsize=8.5)

    ax_if_hist = axs[0, 3]
    ax_if_hist.plot(steps, visualizer_instance.az_loss_history, label=r"$A_z$ interface loss", color="#d62728", linewidth=1.3)
    ax_if_hist.plot(steps, visualizer_instance.bc_loss_history, label="BC loss", color="#9467bd", linewidth=1.2)
    ax_if_hist.set_yscale('log')
    ax_if_hist.set_title("Continuity & BC loss history", fontsize=11, fontweight='bold')
    ax_if_hist.set_xlabel("Step")
    ax_if_hist.set_ylabel("MSE")
    ax_if_hist.grid(True, which="both", ls="--", alpha=0.25)
    ax_if_hist.legend(loc="upper right", fontsize=8.5)

    if_levels = getattr(vis_cfg, 'if_discrete_levels', [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    if_min = float(vis_cfg.if_vmin) if getattr(vis_cfg, 'if_vmin', None) is not None else float(if_levels[0])
    if_max = float(vis_cfg.if_vmax) if getattr(vis_cfg, 'if_vmax', None) is not None else float(if_levels[-1])
    if_cmap = plt.get_cmap('inferno', len(if_levels) - 1)
    norm_if = mcolors.BoundaryNorm(if_levels, ncolors=if_cmap.N, clip=True)

    def plot_scatter_loss_map(ax_target, coords, err_vals, title_str, cbar_label):
        draw_domain_outlines(ax_target, color='#888888', linestyle='--', linewidth=0.8, alpha=0.7)
        if coords.shape[0] > 0 and err_vals.shape[0] > 0:
            err_clamped = np.clip(err_vals, if_min, if_max)
            sc = ax_target.scatter(
                coords[:, 0], coords[:, 1],
                c=err_clamped, cmap=if_cmap, norm=norm_if,
                s=6.0, marker='o', linewidths=0
            )
            cbar_if = fig.colorbar(sc, ax=ax_target, ticks=if_levels)
            cbar_if.ax.set_yscale('log')
            cbar_if.set_label(cbar_label, fontsize=9)
        ax_target.set_xlim(visualizer_instance.x_bounds)
        ax_target.set_ylim(visualizer_instance.y_bounds)
        ax_target.set_title(title_str, fontsize=11, fontweight='bold')
        ax_target.set_aspect('equal')

    plot_scatter_loss_map(axs[1, 0], bc_coords_np, err_bc_all, r"Boundary error map", r"$(A_{z}^* - A_{z,\mathrm{bc}}^*)^2$")
    plot_scatter_loss_map(axs[1, 1], if_coords_all, err_az_all, r"$A_z$ interface error map", r"$(A_{z,a}^* - A_{z,b}^*)^2$")

    axs[1, 2].axis('off')
    axs[1, 3].axis('off')

    mur_min = vis_cfg.mur_vmin if vis_cfg.mur_vmin is not None else 0.0
    mur_max = vis_cfg.mur_vmax if vis_cfg.mur_vmax is not None else 3000.0
    mu_r_clamped = np.clip(mu_r_numpy, mur_min, mur_max)

    if getattr(vis_cfg, 'mur_scale', 'linear') == 'log':
        mur_min_clean = max(mur_min, 1e-3)
        mur_max_clean = max(mur_max, mur_min_clean * 2.0)
        norm_mur = LogNorm(vmin=mur_min_clean, vmax=mur_max_clean)
        levels_mur = np.logspace(np.log10(mur_min_clean), np.log10(mur_max_clean), n_levels)
        lbl_mur = r"$\mu_r$ (Log Scale)"
    else:
        norm_mur = Normalize(vmin=mur_min, vmax=mur_max)
        levels_mur = np.linspace(mur_min, mur_max, n_levels)
        lbl_mur = r"$\mu_r$ (Linear Scale)"

    contour_mur = axs[2, 0].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, mu_r_clamped, levels=levels_mur,
        cmap=vis_cfg.mur_cmap, norm=norm_mur
    )
    fig.colorbar(contour_mur, ax=axs[2, 0], label=lbl_mur)
    draw_domain_outlines(axs[2, 0], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 0].set_title("Permeability map", fontsize=11, fontweight='bold')
    axs[2, 0].set_aspect('equal')

    az_min = float(vis_cfg.az_vmin) if getattr(vis_cfg, 'az_vmin', None) is not None else float(np.min(A_z_numpy))
    az_max = float(vis_cfg.az_vmax) if getattr(vis_cfg, 'az_vmax', None) is not None else float(np.max(A_z_numpy))
    if az_min > az_max:
        az_min, az_max = az_max, az_min
    A_z_clamped = np.clip(A_z_numpy, az_min, az_max)

    if getattr(vis_cfg, 'az_scale', 'linear') == 'log' and az_min > 0.0 and az_max > az_min:
        levels_az = np.logspace(np.log10(az_min), np.log10(az_max), n_levels)
        norm_az = LogNorm(vmin=az_min, vmax=az_max)
    else:
        levels_az = np.linspace(az_min, az_max, n_levels) if az_min != az_max else n_levels
        norm_az = Normalize(vmin=az_min, vmax=az_max)

    contour_az = axs[2, 1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, A_z_clamped, levels=levels_az,
        cmap=vis_cfg.az_cmap, norm=norm_az
    )
    fig.colorbar(contour_az, ax=axs[2, 1], label=r"$A_z$ (Wb/m)")
    draw_domain_outlines(axs[2, 1], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 1].set_title(r"Az map", fontsize=11, fontweight='bold')
    axs[2, 1].set_aspect('equal')

    b_unit = getattr(vis_cfg, 'b_mag_unit', 'Tesla')
    b_scale = 1000.0 if b_unit == "mTesla" else 1.0
    B_mag_plot = B_mag_numpy * b_scale
    unit_str = "mTesla" if b_unit == "mTesla" else "T"

    b_min = float(vis_cfg.b_mag_vmin) if getattr(vis_cfg, 'b_mag_vmin', None) is not None else 0.0
    b_max = float(vis_cfg.b_mag_vmax) if getattr(vis_cfg, 'b_mag_vmax', None) is not None else float(np.max(B_mag_plot))
    if b_max <= b_min:
        b_max = b_min + 1e-12
    b_mag_clamped = np.clip(B_mag_plot, b_min, b_max)
    num_div = getattr(vis_cfg, 'b_mag_number_of_division', None)

    if getattr(vis_cfg, 'b_mag_cmap', 'jet') == "ansys_fem":
        if num_div is not None and num_div > 0:
            cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=num_div)
            levels_b = np.linspace(b_min, b_max, num_div + 1)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
        else:
            cmap_b = mcolors.ListedColormap(ANSYS_FEM_HEX_COLORS)
            levels_b = np.linspace(b_min, b_max, 21)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    else:
        cmap_b = vis_cfg.b_mag_cmap
        levels_b = np.linspace(b_min, b_max, n_levels)
        norm_b = Normalize(vmin=b_min, vmax=b_max)

    contour_b = axs[2, 2].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b
    )
    fig.colorbar(contour_b, ax=axs[2, 2], label=f"|B| ({unit_str})")
    draw_domain_outlines(axs[2, 2], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 2].set_title(r"|B| map", fontsize=11, fontweight='bold')
    axs[2, 2].set_aspect('equal')

    contour_b_bg = axs[2, 3].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b, alpha=0.3
    )
    fig.colorbar(contour_b_bg, ax=axs[2, 3], label=f"|B| ({unit_str})")
    step = max(1, visualizer_instance.resolution // 20)
    B_sub = np.maximum(B_mag_numpy[::step, ::step], 1e-12)
    axs[2, 3].quiver(
        visualizer_instance.X_grid[::step, ::step], visualizer_instance.Y_grid[::step, ::step],
        B_x_numpy[::step, ::step] / B_sub, B_y_numpy[::step, ::step] / B_sub,
        scale=30.0, color='black', pivot='mid'
    )
    draw_domain_outlines(axs[2, 3], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 3].set_title("B vector map", fontsize=11, fontweight='bold')
    axs[2, 3].set_aspect('equal')

    fig.suptitle(f"Variational Weak-Form Training: Step {epoch}", fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    frame_name = os.path.join(visualizer_instance.output_directory, f"frame_{len(visualizer_instance.frame_paths) + 1:05d}.png")
    plt.savefig(frame_name, dpi=100)
    plt.close(fig)

    visualizer_instance.frame_paths.append(frame_name)
    model.train()

    if getattr(vis_cfg, 'display_colab_frames', False):
        try:
            from IPython.display import Image, display, clear_output
            clear_output(wait=True)
            print(f"Live Colab frame saved at step {epoch}: {frame_name}")
            display(Image(filename=frame_name))
        except Exception:
            pass
