import math


def assign_coercive_direction(self, direction=(0, 1)):
    current_coercive = self.physics_config.coercive

    if callable(current_coercive):
        raise TypeError("Cannot apply assign_coercive_direction when coercive is a callable function.")

    if isinstance(current_coercive, (list, tuple)):
        hc_x = float(current_coercive[0])
        hc_y = float(current_coercive[1])
    elif hasattr(current_coercive, 'tolist'):
        c_list = current_coercive.tolist()
        hc_x, hc_y = float(c_list[0]), float(c_list[1])
    else:
        raise ValueError("Invalid data type for coercive field configuration.")

    hc_magnitude = math.sqrt(hc_x**2 + hc_y**2)

    dir_x, dir_y = float(direction[0]), float(direction[1])
    dir_norm = math.sqrt(dir_x**2 + dir_y**2)

    if dir_norm <= 1e-12:
        raise ValueError("Direction vector must have a non-zero norm.")

    unit_x = dir_x / dir_norm
    unit_y = dir_y / dir_norm

    self.physics_config.coercive = [hc_magnitude * unit_x, hc_magnitude * unit_y]

    print(f"Domain '{self.domain_name}': updated coercive field direction to {direction} with magnitude |Hc| = {hc_magnitude:.2f} A/m.")
    return self
