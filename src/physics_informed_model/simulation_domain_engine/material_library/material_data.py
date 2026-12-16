from types import SimpleNamespace

VACUUM_RELUCTIVITY = 795774.715459
VACUUM_PERMEABILITY = 1.2566370614359173e-06


class MaterialData:

    def __init__(self):
        self.data = [
            SimpleNamespace(
                name="air",
                relative_permeability=1.0,
                coercive=[0.0, 0.0],
                bh_curve_data=None
            ),
            SimpleNamespace(
                name="copper",
                relative_permeability=0.999994,
                coercive=[0.0, 0.0],
                bh_curve_data=None
            ),
            SimpleNamespace(
                name="N30UH",
                relative_permeability=1.05,
                coercive=[0.0, 852000.0],
                bh_curve_data=None
            ),
            SimpleNamespace(
                name="NdFe30",
                relative_permeability=1.0445730167132,
                coercive=[0.0, 838000.0],
                bh_curve_data=None
            ),
            SimpleNamespace(
                name="steel_1008",
                relative_permeability=1000.0,
                coercive=[0.0, 0.0],
                bh_curve_data=[
                    [0.0, 0.2402, 0.8654, 1.1106, 1.2458, 1.331, 1.5, 1.6, 1.683,
                     1.741, 1.78, 1.905, 2.025, 2.085, 2.13, 2.165, 2.28, 2.485, 2.5851],
                    [0.0, 159.2, 318.3, 477.5, 636.6, 795.8, 1591.5, 3183.1, 4774.6,
                     6366.2, 7957.7, 15915.5, 31831.0, 47746.5, 63662.0, 79577.5,
                     159155.0, 318310.0, 397887.0]
                ]
            ),
            SimpleNamespace(
                name="team25_steel",
                relative_permeability=625.25,
                coercive=[0.0, 0.0],
                bh_curve_data=[
                    [0.0, 0.11, 0.18, 0.28, 0.35, 0.74, 0.82, 0.91, 0.98, 1.02, 1.08, 1.15,
                     1.27, 1.32, 1.36, 1.39, 1.42, 1.47, 1.51, 1.54, 1.56, 1.60, 1.64, 1.72],
                    [0.0, 140.0, 178.0, 215.0, 253.0, 391.0, 452.0, 529.0, 596.0, 677.0, 774.0, 902.0,
                     1164.0, 1299.0, 1462.0, 1640.0, 1851.0, 2262.0, 2685.0, 3038.0, 3395.0, 4094.0, 4756.0, 7079.0]
                ]
            ),
            SimpleNamespace(
                name="team13_steel",
                relative_permeability=124.34,
                coercive=[0.0, 0.0],
                bh_curve_data=[
                    [0.0, 0.0025, 0.0050, 0.0125, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80,
                     0.90, 1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80],
                    [0.0, 16.0, 30.0, 54.0, 93.0, 143.0, 191.0, 210.0, 222.0, 233.0, 247.0, 258.0, 272.0, 289.0,
                     313.0, 342.0, 377.0, 433.0, 509.0, 648.0, 933.0, 1228.0, 1934.0, 2913.0, 4993.0, 7189.0, 9423.0]
                ]
            )
        ]

    def get_material(self, name: str) -> SimpleNamespace:
        for mat in self.data:
            if mat.name.lower() == name.lower():
                return mat
        raise KeyError(f"Material '{name}' was not found in MaterialData.")

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)
