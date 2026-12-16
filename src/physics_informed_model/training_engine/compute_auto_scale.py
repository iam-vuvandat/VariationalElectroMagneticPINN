import math
import numpy as np
import torch


def _extract_domain_vertices(domain):
    coords_list = []
    outline = getattr(domain.geometry_config, "outline", None)
    if outline is not None and len(outline) >= 3:
        coords_list.append(np.asarray(outline, dtype=np.float64))

    holes = getattr(domain.geometry_config, "holes", None)
    if holes:
        for hole in holes:
            if hole is not None and len(hole) >= 3:
                coords_list.append(np.asarray(hole, dtype=np.float64))

    if not coords_list:
        return None
    return np.vstack(coords_list)


def _compute_outline_perimeter(domain):
    outline = getattr(domain.geometry_config, "outline", None)
    if outline is None or len(outline) < 3:
        return 0.0
    pts = np.asarray(outline, dtype=np.float64)
    next_pts = np.roll(pts, shift=-1, axis=0)
    edge_lens = np.linalg.norm(next_pts - pts, axis=1)
    return float(np.sum(edge_lens))


def _extract_coercive_magnitude(domain):
    coercive_cfg = getattr(domain.physics_config, "coercive", [0.0, 0.0])
    if callable(coercive_cfg):
        outline = getattr(domain.geometry_config, "outline", None)
        if outline is not None and len(outline) >= 3:
            sample_pts = torch.tensor(outline, dtype=torch.float32)
            vals = coercive_cfg(sample_pts)
            mags = torch.sqrt(vals[:, 0] ** 2 + vals[:, 1] ** 2)
            return float(torch.max(mags).item())
        return float(getattr(domain, "coercive_magnitude", 0.0))

    if isinstance(coercive_cfg, torch.Tensor):
        c_flat = coercive_cfg.detach().cpu().numpy()
        if c_flat.ndim == 1 and c_flat.size >= 2:
            return float(math.hypot(float(c_flat[0]), float(c_flat[1])))
        if c_flat.ndim == 2 and c_flat.shape[1] >= 2:
            return float(np.max(np.hypot(c_flat[:, 0], c_flat[:, 1])))
        return float(getattr(domain, "coercive_magnitude", 0.0))

    if isinstance(coercive_cfg, (list, tuple)) and len(coercive_cfg) >= 2:
        return float(math.hypot(float(coercive_cfg[0]), float(coercive_cfg[1])))

    return float(getattr(domain, "coercive_magnitude", 0.0))


def _extract_current_magnitude(domain):
    current_cfg = getattr(domain.physics_config, "current", 0.0)
    if callable(current_cfg):
        outline = getattr(domain.geometry_config, "outline", None)
        if outline is not None and len(outline) >= 3:
            sample_pts = torch.tensor(outline, dtype=torch.float32)
            j_vals = current_cfg(sample_pts).view(-1)
            max_j = float(torch.max(torch.abs(j_vals)).item())
            area = float(getattr(domain, "section_area", 0.0))
            return max_j * area
        return 0.0
    return abs(float(current_cfg))


def compute_auto_scale(simulation_domain_instance):
    p_cfg = simulation_domain_instance.physics_config
    box_factor = float(getattr(p_cfg, "auto_scale_box_factor", 1.5))
    field_factor = float(getattr(p_cfg, "auto_scale_field_factor", 1.5))
    corner_factor = float(getattr(p_cfg, "auto_scale_corner_factor", 1.25))

    material_domains = [
        d for d in simulation_domain_instance.domains_list
        if getattr(d, "domain_name", "") != "background"
    ]

    all_verts_list = []
    for dom in material_domains:
        verts = _extract_domain_vertices(dom)
        if verts is not None and verts.shape[0] > 0:
            all_verts_list.append(verts)

    if all_verts_list:
        all_verts = np.vstack(all_verts_list)
        x_min = float(np.min(all_verts[:, 0]))
        x_max = float(np.max(all_verts[:, 0]))
        y_min = float(np.min(all_verts[:, 1]))
        y_max = float(np.max(all_verts[:, 1]))

        x_mid = 0.5 * (x_min + x_max)
        y_mid = 0.5 * (y_min + y_max)
        w_max = max(x_max - x_min, y_max - y_min)

        if w_max > 1e-12:
            half_box = 0.5 * box_factor * w_max
            new_x_bounds = (x_mid - half_box, x_mid + half_box)
            new_y_bounds = (y_mid - half_box, y_mid + half_box)

            simulation_domain_instance.boundary.geometry_config.x_boundaries_tuple = new_x_bounds
            simulation_domain_instance.boundary.geometry_config.y_boundaries_tuple = new_y_bounds
            simulation_domain_instance.boundary.build_boundary()

            p_cfg.scale_L0 = float(half_box)

    max_hc = 0.0
    max_h_coil = 0.0

    for dom in material_domains:
        hc_mag = _extract_coercive_magnitude(dom)
        if hc_mag > max_hc:
            max_hc = hc_mag

        curr_mag = _extract_current_magnitude(dom)
        if curr_mag > 0.0:
            perimeter = _compute_outline_perimeter(dom)
            if perimeter > 1e-12:
                h_coil = corner_factor * (curr_mag / perimeter)
                if h_coil > max_h_coil:
                    max_h_coil = h_coil

    h0_magnet = field_factor * max_hc
    h0_current = field_factor * max_h_coil
    h0_est = max(h0_magnet, h0_current)

    if h0_est > 0.0:
        p_cfg.scale_H0 = float(h0_est)

    simulation_domain_instance.clear_scale_cache()

    xb = simulation_domain_instance.x_boundaries_tuple
    yb = simulation_domain_instance.y_boundaries_tuple
    print(
        f"Auto-scaling applied: "
        f"x_bounds = ({xb[0]:.6g}, {xb[1]:.6g}), y_bounds = ({yb[0]:.6g}, {yb[1]:.6g}), "
        f"L0 = {simulation_domain_instance.L0:.6g} m, "
        f"H0_magnet = {h0_magnet:.6g} A/m, H0_current = {h0_current:.6g} A/m, "
        f"H0 = {simulation_domain_instance.H0:.6g} A/m, "
        f"A0 = {simulation_domain_instance.A0:.6g} Wb/m."
    )
    return simulation_domain_instance
