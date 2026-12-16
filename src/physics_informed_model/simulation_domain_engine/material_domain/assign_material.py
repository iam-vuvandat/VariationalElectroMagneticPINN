def assign_material(self, material_name="air"):
    if self.simulation_domain is None or not hasattr(self.simulation_domain, 'material_data'):
        raise RuntimeError(f"Domain '{self.domain_name}' is not attached to a SimulationDomain and cannot look up material properties.")

    mat = self.simulation_domain.material_data.get_material(material_name)
    self.physics_config.relative_permeability = mat.relative_permeability
    self.physics_config.coercive = mat.coercive
    self.physics_config.bh_curve_data = mat.bh_curve_data

    if mat.bh_curve_data is not None:
        self.physics_config.is_nonlinear = True
    else:
        self.physics_config.is_nonlinear = False

    self._precompute_bh_coenergy_table()
    print(f"Domain '{self.domain_name}': assigned material '{mat.name}' (nonlinear = {self.physics_config.is_nonlinear}).")
    return self
