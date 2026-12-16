def _polygon_area(vertices):
    if vertices is None or len(vertices) < 3:
        return 0.0
    x = [p[0] for p in vertices]
    y = [p[1] for p in vertices]
    return 0.5 * abs(sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(-1, len(x) - 1)))


def compute_section_area(self):
    outer_area = _polygon_area(self.geometry_config.outline)
    if outer_area <= 0.0:
        self.section_area = 0.0
        return self.section_area

    holes_cfg = getattr(self.geometry_config, 'holes', None)
    holes_area = 0.0
    if holes_cfg:
        for hole_outline in holes_cfg:
            holes_area += _polygon_area(hole_outline)

    self.section_area = max(0.0, outer_area - holes_area)
    return self.section_area
