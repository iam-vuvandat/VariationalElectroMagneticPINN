import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm, Normalize
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY

ANSYS_FEM_HEX_COLORS = [
    '#0000FF', '#0036FF', '#006BFF', '#00A1FF', '#00D7FF',
    '#00FFF2', '#00FFBC', '#00FF86', '#00FF51', '#00FF1B',
    '#1BFF00', '#51FF00', '#86FF00', '#BCFF00', '#F2FF00',
    '#FFD700', '#FFA100', '#FF6B00', '#FF3600', '#FF0000'
]


def _evaluate_domain_mu_r_for_plot(pinn_instance, sim_domain, domain, pts_sub, b_mag_sub, device):
    if not getattr(domain.physics_config, 'is_nonlinear', False):
        mu_val = float(getattr(domain.physics_config, 'relative_permeability', 1.0))
        return torch.full((pts_sub.shape[0],), mu_val, dtype=torch.float32, device=device)

    t_cfg = getattr(pinn_instance, 'training_config', None)
    arch = getattr(pinn_instance, 'pinn_architecture_instance', None)
    use_fpi_net = (
        getattr(domain, 'domain_name', '') != 'background'
        and bool(getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True))
        and arch is not None
        and hasattr(arch, 'nu_networks')
    )
    if use_fpi_net:
        net_key = f'domain_{domain.domain_id}'
        if net_key in arch.nu_networks:
            with torch.no_grad():
                nu_star_net = arch.forward_nu_network(net_key, pts_sub)
                nu_phys = (nu_star_net * sim_domain.nu0).to(device)
            return (VACUUM_RELUCTIVITY / torch.clamp(nu_phys, min=1e-6)).view(-1)

    nu_phys = domain.evaluate_reluctivity(
        pts_sub, B_magnitude_tensor=b_mag_sub, is_nonlinear=True
    ).to(device)
    return (VACUUM_RELUCTIVITY / torch.clamp(nu_phys, min=1e-6)).view(-1)


def plot_fields(pinn_instance, resolution=180, save_path=None, show=False, figsize=(12, 10)):
    sim_domain = pinn_instance.simulation_domain_engine_instance
    vis_cfg = pinn_instance.visualization_config

    xb, yb = sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple
    x_coords = np.linspace(xb[0], xb[1], resolution)
    y_coords = np.linspace(yb[0], yb[1], resolution)
    X_grid, Y_grid = np.meshgrid(x_coords, y_coords)

    device = pinn_instance.computation_device
    eval_pts = torch.tensor(
        np.column_stack((X_grid.ravel(), Y_grid.ravel())),
        dtype=torch.float32, device=device
    )

    A_z_np, B_x_np, B_y_np = pinn_instance.evaluate_fields(eval_pts, return_numpy=True)

    A_z_grid = A_z_np.reshape(resolution, resolution)
    B_x_grid = B_x_np.reshape(resolution, resolution)
    B_y_grid = B_y_np.reshape(resolution, resolution)
    B_mag_grid = np.sqrt(B_x_grid ** 2 + B_y_grid ** 2)

    b_unit = getattr(vis_cfg, 'b_mag_unit', 'Tesla')
    if b_unit == "mTesla":
        B_mag_grid = B_mag_grid * 1000.0
        unit_str = "mTesla"
    else:
        unit_str = "T"

    props = sim_domain.evaluate_global_physical_properties(eval_pts)
    mat_ids = props["material_classification"].squeeze()

    mu_r_tensor = torch.ones_like(mat_ids, device=device)
    B_mag_pts = torch.tensor(
        (B_mag_grid / (1000.0 if b_unit == "mTesla" else 1.0)).ravel(),
        dtype=torch.float32, device=device
    ).unsqueeze(1)

    for domain in sim_domain.domains_list:
        if getattr(domain, 'domain_name', '') != 'background':
            d_id = domain.domain_id
            mask = (mat_ids == float(d_id))
            if mask.any():
                mu_r_tensor[mask] = _evaluate_domain_mu_r_for_plot(
                    pinn_instance=pinn_instance,
                    sim_domain=sim_domain,
                    domain=domain,
                    pts_sub=eval_pts[mask],
                    b_mag_sub=B_mag_pts[mask],
                    device=device
                )

    mu_r_grid = mu_r_tensor.detach().cpu().numpy().reshape(resolution, resolution)

    fig, axs = plt.subplots(2, 2, figsize=figsize)
    n_levels = getattr(vis_cfg, 'contour_levels', 60)

    az_vmin = float(vis_cfg.az_vmin) if getattr(vis_cfg, 'az_vmin', None) is not None else float(np.min(A_z_grid))
    az_vmax = float(vis_cfg.az_vmax) if getattr(vis_cfg, 'az_vmax', None) is not None else float(np.max(A_z_grid))
    if az_vmin > az_vmax:
        az_vmin, az_vmax = az_vmax, az_vmin
    A_z_clamped = np.clip(A_z_grid, az_vmin, az_vmax)

    if getattr(vis_cfg, 'az_scale', 'linear') == 'log' and az_vmin > 0.0 and az_vmax > az_vmin:
        levels_az = np.logspace(np.log10(az_vmin), np.log10(az_vmax), n_levels)
        norm_az = LogNorm(vmin=az_vmin, vmax=az_vmax)
    else:
        levels_az = np.linspace(az_vmin, az_vmax, n_levels) if az_vmin != az_vmax else n_levels
        norm_az = Normalize(vmin=az_vmin, vmax=az_vmax)

    c0 = axs[0, 0].contourf(X_grid, Y_grid, A_z_clamped, levels=levels_az, cmap=vis_cfg.az_cmap, norm=norm_az)
    fig.colorbar(c0, ax=axs[0, 0], label=r"$A_z$ (Wb/m)")
    axs[0, 0].set_title(r"Magnetic Vector Potential ($A_z$)")
    axs[0, 0].set_aspect('equal')

    b_scale_mode = getattr(vis_cfg, 'b_mag_scale', 'linear')
    b_max = float(vis_cfg.b_mag_vmax) if getattr(vis_cfg, 'b_mag_vmax', None) is not None else float(np.percentile(B_mag_grid, 99.5))
    if b_scale_mode == 'log':
        pos_b = B_mag_grid[B_mag_grid > 0.0]
        default_b_min = max(float(np.min(pos_b)), b_max * 1e-4) if pos_b.size > 0 else 1e-6
        b_min = float(vis_cfg.b_mag_vmin) if (getattr(vis_cfg, 'b_mag_vmin', None) is not None and float(vis_cfg.b_mag_vmin) > 0.0) else default_b_min
        if b_max <= b_min:
            b_max = b_min * 10.0
        b_mag_clamped = np.clip(B_mag_grid, b_min, b_max)
    else:
        b_min = float(vis_cfg.b_mag_vmin) if getattr(vis_cfg, 'b_mag_vmin', None) is not None else 0.0
        if b_max <= b_min:
            b_max = b_min + 1e-12
        b_mag_clamped = np.clip(B_mag_grid, b_min, b_max)

    num_div = getattr(vis_cfg, 'b_mag_number_of_division', None)

    if vis_cfg.b_mag_cmap == "ansys_fem":
        if num_div is not None and num_div > 0:
            cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=num_div)
            levels_b = np.logspace(np.log10(b_min), np.log10(b_max), num_div + 1) if b_scale_mode == 'log' else np.linspace(b_min, b_max, num_div + 1)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
        else:
            cmap_b = mcolors.ListedColormap(ANSYS_FEM_HEX_COLORS)
            levels_b = np.logspace(np.log10(b_min), np.log10(b_max), 21) if b_scale_mode == 'log' else np.linspace(b_min, b_max, 21)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    else:
        cmap_b = vis_cfg.b_mag_cmap
        if b_scale_mode == 'log':
            levels_b = np.logspace(np.log10(b_min), np.log10(b_max), n_levels)
            norm_b = LogNorm(vmin=b_min, vmax=b_max)
        else:
            levels_b = np.linspace(b_min, b_max, n_levels)
            norm_b = Normalize(vmin=b_min, vmax=b_max)

    c1 = axs[0, 1].contourf(X_grid, Y_grid, b_mag_clamped, levels=levels_b, cmap=cmap_b, norm=norm_b)
    cbar_b = fig.colorbar(c1, ax=axs[0, 1], label=f"$|B|$ ({unit_str})")
    if b_scale_mode == 'log' and vis_cfg.b_mag_cmap == "ansys_fem":
        cbar_b.ax.set_yscale('log')
    axs[0, 1].set_title(r"Magnetic Flux Density Magnitude ($|B|$)")
    axs[0, 1].set_aspect('equal')

    v_min_mur = vis_cfg.mur_vmin if vis_cfg.mur_vmin is not None else 0.0
    v_max_mur = vis_cfg.mur_vmax if vis_cfg.mur_vmax is not None else 3000.0
    mu_r_clamped = np.clip(mu_r_grid, v_min_mur, v_max_mur)

    if getattr(vis_cfg, 'mur_scale', 'linear') == 'log':
        levels_mur = np.logspace(np.log10(max(v_min_mur, 1e-3)), np.log10(v_max_mur), n_levels)
        norm_mur = LogNorm(vmin=max(v_min_mur, 1.0), vmax=v_max_mur)
        lbl_mur = r"$\mu_r$ (Log Scale)"
    else:
        levels_mur = np.linspace(v_min_mur, v_max_mur, n_levels)
        norm_mur = Normalize(vmin=v_min_mur, vmax=v_max_mur)
        lbl_mur = r"$\mu_r$ (Linear Scale)"

    c2 = axs[1, 0].contourf(X_grid, Y_grid, mu_r_clamped, levels=levels_mur, cmap=vis_cfg.mur_cmap, norm=norm_mur)
    fig.colorbar(c2, ax=axs[1, 0], label=lbl_mur)
    axs[1, 0].set_title(r"Relative Permeability Distribution ($\mu_r$)")
    axs[1, 0].set_aspect('equal')

    by_vmin = vis_cfg.by_vmin if vis_cfg.by_vmin is not None else float(np.min(B_y_grid))
    by_vmax = vis_cfg.by_vmax if vis_cfg.by_vmax is not None else float(np.max(B_y_grid))
    levels_by = np.linspace(by_vmin, by_vmax, n_levels) if by_vmin != by_vmax else n_levels
    c3 = axs[1, 1].contourf(X_grid, Y_grid, B_y_grid, levels=levels_by, cmap=vis_cfg.by_cmap)
    fig.colorbar(c3, ax=axs[1, 1], label=r"$B_y$ (T)")
    axs[1, 1].set_title(r"Field Component ($B_y$)")
    axs[1, 1].set_aspect('equal')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axs