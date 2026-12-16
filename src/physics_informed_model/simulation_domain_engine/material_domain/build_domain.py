import torch


def _compute_polygon_edges(poly_tensor, outward=True):
    starts = poly_tensor
    ends = torch.roll(poly_tensor, shifts=-1, dims=0)
    edge_vecs = ends - starts
    edge_lens = torch.sqrt(torch.sum(edge_vecs ** 2, dim=1, keepdim=True) + 1e-12)

    signed_area = 0.5 * torch.sum(starts[:, 0] * ends[:, 1] - ends[:, 0] * starts[:, 1])
    orient = 1.0 if signed_area.item() >= 0.0 else -1.0
    if not outward:
        orient = -orient

    unit_tangents = orient * (edge_vecs / edge_lens)
    unit_normals = torch.cat([unit_tangents[:, 1:2], -unit_tangents[:, 0:1]], dim=1)
    return starts, edge_vecs, edge_lens, unit_tangents, unit_normals


def build_domain(self):
    if self.geometry_config.outline is not None:
        if len(self.geometry_config.outline) < 3:
            raise ValueError(f"Outline of domain '{self.domain_name}' must contain at least 3 vertices.")

        self.outline_tensor = torch.tensor(self.geometry_config.outline, dtype=torch.float32)

        self.hole_tensors = []
        holes_cfg = getattr(self.geometry_config, 'holes', None)
        if holes_cfg:
            for idx, hole_outline in enumerate(holes_cfg):
                if hole_outline is None or len(hole_outline) < 3:
                    raise ValueError(f"Hole {idx} of domain '{self.domain_name}' must contain at least 3 vertices.")
                self.hole_tensors.append(torch.tensor(hole_outline, dtype=torch.float32))

        if self.hole_tensors:
            self.all_vertices_tensor = torch.cat([self.outline_tensor] + self.hole_tensors, dim=0)
        else:
            self.all_vertices_tensor = self.outline_tensor

        self._compute_section_area()
        if self.section_area <= 1e-12:
            raise ValueError(f"Net section area of domain '{self.domain_name}' is zero or degenerate.")
        self._compute_current_density()

        starts_list = []
        vecs_list = []
        lens_list = []
        tangents_list = []
        normals_list = []

        s_out, v_out, l_out, t_out, n_out = _compute_polygon_edges(self.outline_tensor, outward=True)
        starts_list.append(s_out)
        vecs_list.append(v_out)
        lens_list.append(l_out)
        tangents_list.append(t_out)
        normals_list.append(n_out)

        for hole_tensor in self.hole_tensors:
            s_h, v_h, l_h, t_h, n_h = _compute_polygon_edges(hole_tensor, outward=False)
            starts_list.append(s_h)
            vecs_list.append(v_h)
            lens_list.append(l_h)
            tangents_list.append(t_h)
            normals_list.append(n_h)

        self.precomputed_edge_starts = torch.cat(starts_list, dim=0)
        self.precomputed_edge_vecs = torch.cat(vecs_list, dim=0)
        self.precomputed_edge_lens = torch.cat(lens_list, dim=0)
        self.precomputed_unit_tangents = torch.cat(tangents_list, dim=0)
        self.precomputed_unit_normals = torch.cat(normals_list, dim=0)

        coercive_cfg = self.physics_config.coercive
        if isinstance(coercive_cfg, (list, tuple)) and len(coercive_cfg) == 2:
            self.coercive_magnitude = float((coercive_cfg[0]**2 + coercive_cfg[1]**2) ** 0.5)
    else:
        raise ValueError(f"Domain '{self.domain_name}' has no outline defined in geometry_config.")

    if self.physics_config.bh_curve_data is None:
        self._compute_constant_bh_curve()

    self._precompute_bh_coenergy_table()
    return self
