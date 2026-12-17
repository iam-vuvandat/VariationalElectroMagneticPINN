import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle


def sdf_disk(xy, radius=0.65):
    return np.linalg.norm(xy, axis=1) - radius


def integrand(xy):
    return xy[:, 0] ** 2 + xy[:, 1] ** 2


def halton_sequence(n, base):
    seq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        f = 1.0
        r = 0.0
        index = i + 1
        while index > 0:
            f /= base
            r += f * (index % base)
            index //= base
        seq[i] = r
    return seq


def main():
    radius = 0.65
    box_min, box_max = -1.0, 1.0
    box_area = (box_max - box_min) ** 2
    exact_area = np.pi * radius ** 2
    exact_integral = 0.5 * np.pi * (radius ** 4)

    # Pre-generate Quasi-MC (Halton 2D) points inside bounding box
    max_qmc_pts = 2500
    hx = halton_sequence(max_qmc_pts, 2) * (box_max - box_min) + box_min
    hy = halton_sequence(max_qmc_pts, 3) * (box_max - box_min) + box_min
    qmc_pts = np.column_stack([hx, hy])
    qmc_inside = sdf_disk(qmc_pts, radius) <= 0.0
    qmc_vals = integrand(qmc_pts)

    # Frame schedules
    qmc_counts = np.unique(np.geomspace(40, max_qmc_pts, 24).astype(int))
    grid_resolutions = np.unique(np.linspace(4, 52, len(qmc_counts)).astype(int))
    n_frames = min(len(qmc_counts), len(grid_resolutions))
    qmc_counts = qmc_counts[:n_frames]
    grid_resolutions = grid_resolutions[:n_frames]

    qmc_err_history = []
    grid_err_history = []
    qmc_n_history = []
    grid_n_history = []

    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=110)
    plt.rcParams.update({"font.size": 10})

    def update(frame):
        for ax in axs:
            ax.clear()

        n_qmc = int(qmc_counts[frame])
        res = int(grid_resolutions[frame])

        # --- 1) Quasi-Monte Carlo + SDF filtering ---
        pts_sub = qmc_pts[:n_qmc]
        in_mask = qmc_inside[:n_qmc]
        out_mask = ~in_mask

        vals_in = qmc_vals[:n_qmc][in_mask]
        if vals_in.size > 0:
            est_qmc = exact_area * np.mean(vals_in)
        else:
            est_qmc = 0.0
        err_qmc = abs(est_qmc - exact_integral) / exact_integral * 100.0

        qmc_n_history.append(n_qmc)
        qmc_err_history.append(max(err_qmc, 1e-4))

        ax0 = axs[0]
        ax0.add_patch(Circle((0, 0), radius, fill=False, edgecolor="black", linewidth=1.8, linestyle="--", zorder=4))
        if np.any(out_mask):
            ax0.scatter(pts_sub[out_mask, 0], pts_sub[out_mask, 1], s=7, c="#bbbbbb", alpha=0.55, label="Outside (SDF > 0)")
        if np.any(in_mask):
            ax0.scatter(
                pts_sub[in_mask, 0], pts_sub[in_mask, 1],
                s=10, c=vals_in, cmap="viridis", vmin=0.0, vmax=radius ** 2, label="Inside (SDF ≤ 0)"
            )
        ax0.set_xlim(box_min, box_max)
        ax0.set_ylim(box_min, box_max)
        ax0.set_aspect("equal")
        ax0.set_title(f"Quasi-MC (Halton) + SDF\nN={n_qmc} ({np.sum(in_mask)} in) | Err={err_qmc:.2f}%", fontweight="bold")
        ax0.set_xlabel("x")
        ax0.set_ylabel("y")
        ax0.legend(loc="upper right", fontsize=8, framealpha=0.9)

        # --- 2) Background Square Grid (Midpoint Rule, no triangles) ---
        dx = (box_max - box_min) / res
        cell_area = dx * dx
        centers_1d = np.linspace(box_min + 0.5 * dx, box_max - 0.5 * dx, res)
        Xg, Yg = np.meshgrid(centers_1d, centers_1d)
        grid_pts = np.column_stack([Xg.ravel(), Yg.ravel()])
        grid_in = sdf_disk(grid_pts, radius) <= 0.0
        grid_vals = integrand(grid_pts)

        est_grid = cell_area * np.sum(grid_vals[grid_in])
        err_grid = abs(est_grid - exact_integral) / exact_integral * 100.0

        grid_n_history.append(res * res)
        grid_err_history.append(max(err_grid, 1e-4))

        ax1 = axs[1]
        cmap = plt.get_cmap("viridis")
        vmax_f = radius ** 2
        for (cx, cy), is_in, fv in zip(grid_pts, grid_in, grid_vals):
            if is_in:
                color = cmap(np.clip(fv / vmax_f, 0.0, 1.0))
                ax1.add_patch(Rectangle((cx - 0.5 * dx, cy - 0.5 * dx), dx, dx, facecolor=color, edgecolor="white", linewidth=0.25))
            else:
                ax1.add_patch(Rectangle((cx - 0.5 * dx, cy - 0.5 * dx), dx, dx, facecolor="#eeeeee", edgecolor="#d9d9d9", linewidth=0.2))
        ax1.add_patch(Circle((0, 0), radius, fill=False, edgecolor="red", linewidth=1.8, linestyle="--", zorder=5))
        ax1.set_xlim(box_min, box_max)
        ax1.set_ylim(box_min, box_max)
        ax1.set_aspect("equal")
        ax1.set_title(f"Background Grid (Midpoint)\n{res}×{res}={res*res} cells | Err={err_grid:.2f}%", fontweight="bold")
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")

        # --- 3) Relative Error Convergence ---
        ax2 = axs[2]
        ax2.plot(qmc_n_history, qmc_err_history, "o-", color="#1f77b4", linewidth=1.8, markersize=4, label="Quasi-MC (Halton + SDF)")
        ax2.plot(grid_n_history, grid_err_history, "s-", color="#d62728", linewidth=1.8, markersize=4, label="Background Grid (Midpoint)")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(10, 4000)
        ax2.set_ylim(1e-2, 100)
        ax2.grid(True, which="both", linestyle="--", alpha=0.35)
        ax2.set_title("Relative Integration Error (%)", fontweight="bold")
        ax2.set_xlabel("Total Points / Cells in Bounding Box")
        ax2.set_ylabel("Relative Error (%)")
        ax2.legend(loc="upper right", fontsize=8.5)

        fig.suptitle(
            f"Meshfree 2D Integration (No Triangles) — Exact I = {exact_integral:.5f} | "
            f"QMC = {est_qmc:.5f} | Grid = {est_grid:.5f}",
            fontsize=13,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])

    anim = FuncAnimation(fig, update, frames=n_frames, interval=450, repeat=True)
    output_gif = "meshfree_integration_demo.gif"
    anim.save(output_gif, writer=PillowWriter(fps=2.5))
    plt.close(fig)
    print(f"Saved animation to: {output_gif}")


if __name__ == "__main__":
    main()