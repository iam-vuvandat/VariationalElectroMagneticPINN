import matplotlib.pyplot as plt


def plot_collocation_sampling(domains_data, save_path=None, show=True):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5
    })

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    domain_colors = ['#1a365d', '#742a2a', '#1c4532', '#4a5568', '#44337a', '#7b341e']
    domains_dict = domains_data.get("domains", {})

    for idx, (domain_key, data) in enumerate(domains_dict.items()):
        c_dom = domain_colors[idx % len(domain_colors)]
        interior_pts = data.get("interior_points")

        if interior_pts is not None and interior_pts.shape[0] > 0:
            if hasattr(interior_pts, "cpu"):
                interior_pts = interior_pts.cpu().detach().numpy()
            ax.scatter(
                interior_pts[:, 0], interior_pts[:, 1],
                s=0.6, color=c_dom, marker='o', linewidths=0, alpha=0.65
            )

    bc_pts = domains_data.get("boundary_points")
    if bc_pts is not None and bc_pts.shape[0] > 0:
        if hasattr(bc_pts, "cpu"):
            bc_pts = bc_pts.cpu().detach().numpy()
        ax.scatter(
            bc_pts[:, 0], bc_pts[:, 1],
            s=2.0, color='#000000', marker='o', linewidths=0, alpha=0.9
        )

    ax.set_title("Categorized Quadrature Points (C0 Continuous)", fontsize=13, fontweight="bold")
    ax.set_xlabel("x (m)", fontsize=11)
    ax.set_ylabel("y (m)", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Categorized quadrature points plot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax
