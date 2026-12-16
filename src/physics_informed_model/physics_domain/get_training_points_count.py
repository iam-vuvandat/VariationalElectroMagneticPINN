def get_training_points_count(collocation_sampler_instance, domains_data=None):
    if domains_data is None:
        domains_data = collocation_sampler_instance.generate_all_domain_points()

    total_interior = 0
    total_boundary = 0

    domains_dict = domains_data.get("domains", {})
    for key, data in domains_dict.items():
        interior_pts = data.get("interior_points")
        if interior_pts is not None:
            total_interior += interior_pts.shape[0]

    bc_pts = domains_data.get("boundary_points")
    if bc_pts is not None:
        total_boundary += bc_pts.shape[0]

    total_points = total_interior + total_boundary
    print(f"Interior points : {total_interior}")
    print(f"Boundary points : {total_boundary}")
    print(f"Total training points: {total_points}")

    return {
        "interior": total_interior,
        "boundary": total_boundary,
        "total": total_points
    }
