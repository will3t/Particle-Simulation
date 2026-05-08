"""
Plotting module for the single-temperature gas simulation.

Produces three figures:
  - Particle trajectories (animation + 3D path plot)
  - Physics summary: KE, c_rms, temperature, pressure,
    momentum ratio, collision rate — all vs kinetic theory
  - Speed distribution: animated evolution and initial/final
    comparison against the Maxwell-Boltzmann curve
  - Results summary popup window
"""

import os
import tkinter as tk

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as sciconst


def data_import(filename="particle_data.npz"):
    """Load simulation data from a .npz file.

    Returns None if the file is not found.
    """
    if not os.path.exists(filename):
        print(
            f"No data file with name '{filename}' "
            "— run the simulation first!"
        )
        return None
    return np.load(filename)


def show_results_summary(data):
    """
    Display a pop-up window with quantitative comparisons against
    theory after a simulation run.
    """
    temperature = float(data["temperature"][0])
    mass = float(data["masses"][0])
    radius = float(data["radii"][0])
    n_particles = data["positions"].shape[1]
    volume = float(data["box_size"][0]) ** 3
    n_density = n_particles / volume
    ke = data["ke"]
    dt = float(data["time_step"][0])

    # c_rms
    speeds_sq = np.sum(data["velocities"] ** 2, axis=2)
    c_rms_sim = np.mean(np.sqrt(np.mean(speeds_sq, axis=1)))
    c_rms_theory = np.sqrt(
        3 * sciconst.Boltzmann * temperature / mass
    )
    c_rms_diff = 100 * abs(c_rms_sim - c_rms_theory) / c_rms_theory

    # Temperature from KE
    t_from_ke = np.mean(
        (2 * ke) / (3 * n_particles * sciconst.Boltzmann)
    )
    t_diff = 100 * abs(t_from_ke - temperature) / temperature

    # Pressure
    pressures = data["pressures"]
    p_theory = n_particles * sciconst.Boltzmann * temperature / volume
    p_sim = np.mean(pressures[len(pressures) // 4:])
    p_diff = 100 * abs(p_sim - p_theory) / p_theory

    # Momentum ratio
    vels = data["velocities"]
    masses = data["masses"]
    p_vec = data["momentum"]
    speeds = np.linalg.norm(vels, axis=2)
    p_scalar_sum = np.sum(speeds * masses[np.newaxis, :], axis=1)
    p_vec_mag = np.linalg.norm(p_vec, axis=1)
    ratio = np.mean(p_vec_mag / p_scalar_sum)

    # Collision rate
    v_mean = np.sqrt(
        (8 * sciconst.Boltzmann * temperature) / (np.pi * mass)
    )
    col_theory = (
        np.sqrt(2) * n_density * np.pi * (2 * radius) ** 2 * v_mean
    )
    col_rate = data["collision_counts"]
    col_sim = np.mean(
        2 * (col_rate[len(col_rate) // 4:] / dt) / n_particles
    )
    col_diff = 100 * abs(col_sim - col_theory) / col_theory

    # Build popup
    win = tk.Toplevel()
    win.title("Simulation Results Summary")
    win.resizable(False, False)

    tk.Label(
        win,
        text="Simulation Results Summary",
        font=("", 13, "bold"),
        pady=10,
    ).pack()

    rows = [
        ("Simulation Parameters", None),
        ("N particles", f"{n_particles}"),
        ("Temperature (input)", f"{temperature:.1f} K"),
        ("Box size", f"{float(data['box_size'][0]):.1f} m"),
        ("Radius", f"{radius:.3f} m"),
        ("", None),
        ("RMS Speed", None),
        ("Theoretical c_rms", f"{c_rms_theory:.2f} m/s"),
        ("Simulated c_rms", f"{c_rms_sim:.2f} m/s"),
        ("Difference", f"{c_rms_diff:.2f}%"),
        ("", None),
        ("Temperature from KE", None),
        ("Input T", f"{temperature:.2f} K"),
        ("Recovered T", f"{t_from_ke:.2f} K"),
        ("Difference", f"{t_diff:.2f}%"),
        ("", None),
        ("Pressure", None),
        ("Theoretical P", f"{p_theory:.4e} Pa"),
        ("Simulated P", f"{p_sim:.4e} Pa"),
        ("Difference", f"{p_diff:.2f}%"),
        ("", None),
        ("Momentum Ratio", None),
        ("Mean |Σp|/Σ|p|", f"{ratio:.4f}  (target ~0)"),
        ("", None),
        ("Collision Rate", None),
        ("Theoretical Z", f"{col_theory:.4e} s⁻¹"),
        ("Simulated Z", f"{col_sim:.4e} s⁻¹"),
        ("Difference", f"{col_diff:.2f}%"),
    ]

    frame = tk.Frame(win, padx=20, pady=10)
    frame.pack()

    for label, value in rows:
        if value is None and label == "":
            tk.Label(frame, text="").grid(sticky="w")
        elif value is None:
            tk.Label(
                frame,
                text=label,
                font=("", 10, "bold"),
                fg="steelblue",
            ).grid(sticky="w", pady=(6, 0))
        else:
            row_frame = tk.Frame(frame)
            row_frame.grid(sticky="w")
            tk.Label(
                row_frame, text=f"{label}:", width=22, anchor="w"
            ).pack(side="left")
            tk.Label(
                row_frame,
                text=value,
                anchor="w",
                font=("Courier", 10),
            ).pack(side="left")

    tk.Button(
        win, text="Close", command=win.destroy, width=15, pady=4
    ).pack(pady=10)


def plot_trajectories(data):
    """
    Display a 1x2 figure showing particle trajectories.

    Subplots:
      [0] 3D animation of the first n_anim particles
      [1] 3D path plot of the first five particles (low alpha)
    """
    num_particles = data["positions"].shape[1]
    time = data["times"]
    box_size = data["box_size"][0]

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(
        "Figure 2 — Particle Trajectories", fontweight="bold"
    )

    n_anim = min(20, num_particles)
    n_frames = 200
    trail_length = max(5, 20 - num_particles // 500)
    frame_indices = np.linspace(
        0, len(time) - 1, n_frames, dtype=int
    )

    ax_anim = fig.add_subplot(1, 2, 1, projection="3d")
    ax_anim.set_xlim(0, box_size)
    ax_anim.set_ylim(0, box_size)
    ax_anim.set_zlim(0, box_size)
    ax_anim.set_xlabel("x (m)")
    ax_anim.set_ylabel("y (m)")
    ax_anim.set_zlabel("z (m)")
    ax_anim.set_title(f"3D Animation — First {n_anim} particles")

    colours = plt.cm.tab10(np.linspace(0, 1, n_anim))
    dots = [
        ax_anim.plot([], [], [], "o", color=c, markersize=6)[0]
        for c in colours
    ]
    trails = [
        ax_anim.plot(
            [], [], [], "-", color=c, linewidth=0.8, alpha=0.5
        )[0]
        for c in colours
    ]

    def update(frame):
        for idx in range(n_anim):
            pos = data["positions"][:, idx, :]
            actual_frame = frame_indices[frame]
            trail_start = max(0, frame - trail_length)
            trail_frames = frame_indices[trail_start:frame + 1]

            dots[idx].set_data(
                [pos[actual_frame, 0]], [pos[actual_frame, 1]]
            )
            dots[idx].set_3d_properties([pos[actual_frame, 2]])
            trails[idx].set_data(
                pos[trail_frames, 0], pos[trail_frames, 1]
            )
            trails[idx].set_3d_properties(
                pos[trail_frames, 2], zdir="z"
            )
        return dots + trails

    # 3D path plot — all particles, low alpha
    ax_3d_traj = fig.add_subplot(1, 2, 2, projection="3d")
    # Subsample steps to keep rendering fast for long simulations
    step_skip = max(1, len(time) // 50)
    n_traj = min(5, num_particles)

    for idx in range(n_traj):
        x = data["positions"][::step_skip, idx, 0]
        y = data["positions"][::step_skip, idx, 1]
        z = data["positions"][::step_skip, idx, 2]
        ax_3d_traj.plot(x, y, z, linewidth=0.5, alpha=0.3)

    ax_3d_traj.set_xlabel("x (m)")
    ax_3d_traj.set_ylabel("y (m)")
    ax_3d_traj.set_zlabel("z (m)")
    ax_3d_traj.set_title(
        f"3D Trajectories ({num_particles} particles) "
        "— First Five Particles"
    )
    ax_3d_traj.set_xlim(0, box_size)
    ax_3d_traj.set_ylim(0, box_size)
    ax_3d_traj.set_zlim(0, box_size)

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=50, blit=False, repeat=True,
    )
    fig.tight_layout()
    fig.anim = ani
    plt.show()


def plot_physics_summary(data):
    """
    Display a 2x3 figure of simulation physics vs kinetic theory.

    Subplots:
      [0,0] Total KE vs Time
      [0,1] RMS Speed vs Time — PV = ⅓Nm(c_rms)²
      [0,2] Temperature from KE — equipartition theorem
      [1,0] Pressure vs Time — ideal gas law PV = NkT
      [1,1] Momentum Ratio — conservation check
      [1,2] Collision Rate vs Time — kinetic theory
    """
    time = data["times"]
    ke = data["ke"]
    dt = float(data["time_step"][0])
    temperature = float(data["temperature"][0])
    mass = float(data["masses"][0])
    radius = float(data["radii"][0])
    n_particles = data["positions"].shape[1]
    volume = float(data["box_size"][0]) ** 3
    n_density = n_particles / volume

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Figure 1 — Physics Summary", fontweight="bold"
    )

    # [0,0] KE vs Time
    ax = axes[0, 0]
    ax.plot(time, ke, color="steelblue", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Kinetic Energy (J)")
    ax.set_title("Total Kinetic Energy vs Time")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(True, alpha=0.4)

    # [0,1] c_rms simulated vs theoretical
    ax = axes[0, 1]
    speeds_sq = np.sum(data["velocities"] ** 2, axis=2)
    c_rms_sim = np.sqrt(np.mean(speeds_sq, axis=1))
    c_rms_theory = np.sqrt(
        3 * sciconst.Boltzmann * temperature / mass
    )
    rolling_rms_sim = (
        np.cumsum(c_rms_sim) / np.arange(1, len(c_rms_sim) + 1)
    )

    ax.plot(
        time, rolling_rms_sim,
        color="steelblue", linewidth=0.8,
        label="Simulated c_rms",
    )
    ax.axhline(
        c_rms_theory,
        color="darkred", linestyle="--", linewidth=1.5,
        label=f"Theoretical c_rms = {c_rms_theory:.2f} m/s",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("RMS Speed vs Time : pV = ⅓Nm(c_rms)²")
    ax.set_ylim(c_rms_theory * 0.95, c_rms_theory * 1.05)
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [0,2] Temperature from KE vs input — equipartition theorem
    ax = axes[0, 2]
    t_from_ke = (2 * ke) / (3 * n_particles * sciconst.Boltzmann)
    rolling_t = (
        np.cumsum(t_from_ke) / np.arange(1, len(t_from_ke) + 1)
    )

    ax.plot(
        time, t_from_ke,
        color="steelblue", linewidth=0.8, alpha=0.3,
        label="Instantaneous T",
    )
    ax.plot(
        time, rolling_t,
        color="darkorange", linewidth=1.5,
        label=f"Rolling Mean Temperature ({rolling_t[-1]:.1f} K)",
    )
    ax.axhline(
        temperature,
        color="darkgreen", linestyle="--", linewidth=1.5,
        label=f"Input T = {temperature:.1f} K",
    )
    ax.set_ylim(temperature * 0.9, temperature * 1.1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Temperature from KE — Equipartition Theorem")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [1,0] Pressure vs Time
    ax = axes[1, 0]
    pressures = data["pressures"]
    p_theory = (
        n_particles * sciconst.Boltzmann * temperature / volume
    )
    rolling_mean = (
        np.cumsum(pressures) / np.arange(1, len(pressures) + 1)
    )
    p_sim_final = rolling_mean[-1]

    ax.plot(
        time, pressures,
        color="steelblue", linewidth=0.8, alpha=0.5,
        label="Instantaneous pressure",
    )
    ax.plot(
        time, rolling_mean,
        color="red", linewidth=0.8,
        label=f"Running Mean ({p_sim_final:.2e} Pa)",
    )
    ax.axhline(
        p_theory,
        color="lightgreen", linestyle="--", linewidth=1.5,
        label=f"Theoretical ({p_theory:.2e} Pa)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure (Pa)")
    ax.set_title("Pressure vs Time")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [1,1] Momentum Ratio
    ax = axes[1, 1]
    vels = data["velocities"]
    masses = data["masses"]
    p_vec = data["momentum"]
    speeds = np.linalg.norm(vels, axis=2)
    p_scalar_sum = np.sum(speeds * masses[np.newaxis, :], axis=1)
    p_vec_mag = np.linalg.norm(p_vec, axis=1)
    ratio = p_vec_mag / p_scalar_sum
    rolling_ratio = (
        np.cumsum(ratio) / np.arange(1, len(ratio) + 1)
    )

    ax.plot(
        time, ratio,
        color="forestgreen", linewidth=0.8, alpha=0.3,
    )
    ax.plot(
        time, rolling_ratio,
        color="darkred", linewidth=1.5,
        label=f"Rolling mean {rolling_ratio[-1]:.4f}",
    )
    ax.axhline(
        0,
        color="black", linestyle=":", linewidth=1.0,
        label="Target ~ 0",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("|Σp_i| / Σ|p_i|")
    ax.set_title("Momentum Ratio — should be ~ 0")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [1,2] Collision Rate vs Time
    ax = axes[1, 2]
    v_mean = np.sqrt(
        (8 * sciconst.Boltzmann * temperature) / (np.pi * mass)
    )
    theory_col_rate = (
        np.sqrt(2) * n_density * np.pi * (2 * radius) ** 2 * v_mean
    )
    col_rate = 2 * (data["collision_counts"] / dt) / n_particles
    rolling_col = (
        np.cumsum(col_rate) / np.arange(1, len(col_rate) + 1)
    )

    ax.plot(
        time, col_rate,
        color="steelblue", linewidth=0.8, alpha=0.3,
    )
    ax.plot(
        time, rolling_col,
        color="darkorange", linewidth=1.5,
        label=f"Rolling mean ({rolling_col[-1]:.2e} s⁻¹)",
    )
    ax.axhline(
        theory_col_rate,
        color="darkred", linestyle="--", linewidth=1.5,
        label=f"Theoretical ({theory_col_rate:.2e} s⁻¹)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Collision Rate (s⁻¹)")
    ax.set_title("Collision Rate vs Time — Kinetic Theory")
    ax.legend()
    ax.grid(True, alpha=0.4)

    fig.tight_layout()
    plt.show()
    show_results_summary(data)


def plot_mb_evolution(data):
    """
    Display a 1x2 figure of speed distribution evolution.

    Subplots:
      [0] Animated evolution of speed distribution with the
          theoretical MB curve overlaid
      [1] Static comparison of initial and final speed
          distributions against the theoretical MB curve
    """
    time = data["times"]
    temperature = float(data["temperature"][0])
    mass = float(data["masses"][0])

    a = np.sqrt(sciconst.Boltzmann * temperature / mass)

    n_frames = 100
    steps = len(time)
    frame_indices = np.linspace(0, steps - 1, n_frames, dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    fig.suptitle(
        "Figure 3 — Speed vs Maxwell-Boltzmann Distribution",
        fontweight="bold",
    )

    def update(frame):
        axes[0].cla()
        speeds = np.linalg.norm(
            data["velocities"][frame_indices[frame]], axis=1
        )
        speed_range = np.linspace(0, max(speeds) * 1.2, 300)
        mb_pdf = (
            np.sqrt(2 / np.pi)
            * (speed_range ** 2 / a ** 3)
            * np.exp(-speed_range ** 2 / (2 * a ** 2))
        )
        axes[0].hist(
            speeds, bins=15, density=True, alpha=0.7,
            color="steelblue", label="Simulated",
        )
        axes[0].plot(
            speed_range, mb_pdf, "-r",
            linewidth=1.5, label="Maxwell-Boltzmann",
        )
        axes[0].set_xlabel("Speed (m/s)")
        axes[0].set_ylabel("Probability Density")
        axes[0].set_title(
            f"Speed Distribution — step "
            f"{frame_indices[frame]}/{steps}"
        )
        axes[0].legend()
        axes[0].grid(True, alpha=0.4)
        return []

    # Initial and final speed distribution vs Maxwell-Boltzmann
    final_speeds = np.linalg.norm(data["velocities"][-1, :, :], axis=1)
    initial_speeds = np.linalg.norm(
        data["velocities"][0, :, :], axis=1
    )
    speeds = np.linspace(0, max(final_speeds) * 1.2, 300)
    mb_pdf = (
        np.sqrt(2 / np.pi)
        * (speeds ** 2 / a ** 3)
        * np.exp(-speeds ** 2 / (2 * a ** 2))
    )

    axes[1].hist(
        initial_speeds, bins=15, density=True,
        alpha=0.5, label="Initial Simulated",
    )
    axes[1].hist(
        final_speeds, bins=15, density=True,
        alpha=0.5, label="Final Simulated",
    )
    axes[1].plot(
        speeds, mb_pdf, "-r", label="Maxwell-Boltzmann (theoretical)"
    )
    axes[1].set_xlabel("Speed (m/s)")
    axes[1].set_ylabel("Probability Density")
    axes[1].set_title(
        "Final Speed Distribution vs Maxwell-Boltzmann"
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    fig.tight_layout()
    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=100, blit=True, repeat=True,
    )
    fig.anim = ani
    plt.show()


def main(filename="particle_data.npz"):
    """Load data and produce all single-temperature simulation plots."""
    data = data_import(filename)
    if data is None:
        return
    plot_trajectories(data)
    plot_mb_evolution(data)
    plot_physics_summary(data)


if __name__ == "__main__":
    main()