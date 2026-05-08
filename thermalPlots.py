"""
Plotting module for the two-temperature thermalisation simulation.

Produces four figures:
  - Particle trajectories (animation + initial/final scatter)
  - Thermalisation: group temperatures converging to equilibrium
  - Physics summary: KE, c_rms, temperature, pressure,
    momentum ratio, collision rate — all vs kinetic theory
  - Speed distribution: both groups vs Maxwell-Boltzmann at T_eq
  - Results summary popup window
"""

import os
import tkinter as tk

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as sciconst


def data_import(filename="twoTemp_particle_data.npz"):
    """Load thermalisation simulation data from a .npz file.

    Returns None if the file is not found.
    """
    if not os.path.exists(filename):
        print(
            f"No thermalisation data file '{filename}' found "
            "— run thermalisation_simulation first!"
        )
        return None
    return np.load(filename)


def show_results_summary(data):
    """
    Display a pop-up window with quantitative comparisons
    against theory after a thermalisation run.
    """
    mass = float(data["masses"][0])
    radius = float(data["radii"][0])
    t1_init = float(data["T1_initial"][0])
    t2_init = float(data["T2_initial"][0])
    t_eq = (t1_init + t2_init) / 2
    n_half = data["positions1"].shape[1]
    n_total = n_half * 2
    box_size = float(data["box_size"][0])
    volume = box_size ** 3
    n_density = n_total / volume
    dt = float(data["time_step"][0])

    # Final group temperatures
    t1_final = float(data["temp1"][-1])
    t2_final = float(data["temp2"][-1])
    t_mean_final = (t1_final + t2_final) / 2
    t_diff = 100 * abs(t_mean_final - t_eq) / t_eq

    # c_rms at equilibrium vs theory
    vels1 = data["velocities1"][-1]
    vels2 = data["velocities2"][-1]
    all_vels = np.concatenate([vels1, vels2], axis=0)
    c_rms_sim = np.sqrt(np.mean(np.sum(all_vels ** 2, axis=1)))
    c_rms_theory = np.sqrt(3 * sciconst.Boltzmann * t_eq / mass)
    c_rms_diff = 100 * abs(c_rms_sim - c_rms_theory) / c_rms_theory

    # Pressure vs ideal gas law at T_eq
    pressures = data["pressures"]
    warmup = len(pressures) // 4
    p_sim = np.mean(pressures[warmup:])
    p_theory = n_total * sciconst.Boltzmann * t_eq / volume
    p_diff = 100 * abs(p_sim - p_theory) / p_theory

    # Momentum ratio
    speeds1 = np.linalg.norm(data["velocities1"], axis=2)
    speeds2 = np.linalg.norm(data["velocities2"], axis=2)
    all_speeds = np.concatenate([speeds1, speeds2], axis=1)
    masses = data["masses"]
    p_vec = data["momentum"]
    p_scalar_sum = np.sum(
        all_speeds * masses[np.newaxis, :], axis=1
    )
    p_vec_mag = np.linalg.norm(p_vec, axis=1)
    ratio = np.mean(p_vec_mag / p_scalar_sum)

    # Collision rate vs kinetic theory
    v_mean = np.sqrt(
        8 * sciconst.Boltzmann * t_eq / (np.pi * mass)
    )
    col_theory = (
        np.sqrt(2) * n_density * np.pi * (2 * radius) ** 2 * v_mean
    )
    col_counts = data["collision_counts"]
    col_sim = np.mean(2 * (col_counts[warmup:] / dt) / n_total)
    col_diff = 100 * abs(col_sim - col_theory) / col_theory

    win = tk.Toplevel()
    win.title("Thermalisation Results Summary")
    win.resizable(False, False)

    tk.Label(
        win,
        text="Thermalisation Results Summary",
        font=("", 13, "bold"),
        pady=10,
    ).pack()

    rows = [
        ("Simulation Parameters", None),
        ("N particles (total)", f"{n_total}"),
        ("T1 initial", f"{t1_init:.1f} K"),
        ("T2 initial", f"{t2_init:.1f} K"),
        ("Expected T_eq", f"{t_eq:.1f} K"),
        ("Box size", f"{box_size:.1f} m"),
        ("Radius", f"{radius:.3f} m"),
        ("", None),
        ("Thermalisation", None),
        ("Final T (group 1)", f"{t1_final:.1f} K"),
        ("Final T (group 2)", f"{t2_final:.1f} K"),
        ("Mean final T", f"{t_mean_final:.1f} K"),
        ("Difference from T_eq", f"{t_diff:.2f}%"),
        ("", None),
        ("RMS Speed at T_eq", None),
        ("Theoretical c_rms", f"{c_rms_theory:.2f} m/s"),
        ("Simulated c_rms", f"{c_rms_sim:.2f} m/s"),
        ("Difference", f"{c_rms_diff:.2f}%"),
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
                row_frame, text=f"{label}:", width=24, anchor="w"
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
    Display a 1x3 figure showing particle trajectories.

    Subplots:
      [0] 3D animation of the first particles from each group
      [1] 3D initial positions — groups separated
      [2] 3D final positions — groups mixed
    """
    n_half = data["positions1"].shape[1]
    time = data["times"]
    box_size = data["box_size"][0]

    fig = plt.figure(figsize=(21, 7))
    fig.suptitle("Figure 2 — Particle Trajectories", fontweight="bold")

    n_anim = min(10, n_half)
    n_frames = 200
    trail_length = 20
    frame_indices = np.linspace(
        0, len(time) - 1, n_frames, dtype=int
    )

    ax_anim = fig.add_subplot(1, 3, 1, projection="3d")
    ax_anim.set_xlim(0, box_size)
    ax_anim.set_ylim(0, box_size)
    ax_anim.set_zlim(0, box_size)
    ax_anim.set_xlabel("x (m)")
    ax_anim.set_ylabel("y (m)")
    ax_anim.set_zlabel("z (m)")
    ax_anim.set_title(
        f"3D Animation — First {n_anim} particles per group"
    )

    dots, trails = [], []
    for idx in range(n_anim):
        colour = "steelblue" if idx < n_anim // 2 else "darkorange"
        dots.append(
            ax_anim.plot([], [], [], "o", color=colour, markersize=6)[0]
        )
        trails.append(
            ax_anim.plot(
                [], [], [], "-", color=colour, linewidth=0.8, alpha=0.5
            )[0]
        )

    def update(frame):
        for idx in range(n_anim):
            pos = (
                data["positions1"][:, idx, :]
                if idx < n_anim // 2
                else data["positions2"][:, idx - n_anim // 2, :]
            )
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

    # Initial positions
    ax_initial = fig.add_subplot(1, 3, 2, projection="3d")
    ax_initial.scatter(
        data["initial_pos1"][:, 0],
        data["initial_pos1"][:, 1],
        data["initial_pos1"][:, 2],
        color="steelblue", s=20, alpha=0.8, label="Group 1",
    )
    ax_initial.scatter(
        data["initial_pos2"][:, 0],
        data["initial_pos2"][:, 1],
        data["initial_pos2"][:, 2],
        color="darkorange", s=20, alpha=0.8, label="Group 2",
    )
    ax_initial.set_xlabel("x (m)")
    ax_initial.set_ylabel("y (m)")
    ax_initial.set_zlabel("z (m)")
    ax_initial.set_title("Initial Positions — Groups Separated")
    ax_initial.set_xlim(0, box_size)
    ax_initial.set_ylim(0, box_size)
    ax_initial.set_zlim(0, box_size)
    ax_initial.view_init(elev=20, azim=0)
    ax_initial.legend()

    # Final positions
    ax_final = fig.add_subplot(1, 3, 3, projection="3d")
    ax_final.scatter(
        data["positions1"][-1, :, 0],
        data["positions1"][-1, :, 1],
        data["positions1"][-1, :, 2],
        color="steelblue", s=20, alpha=0.8, label="Group 1",
    )
    ax_final.scatter(
        data["positions2"][-1, :, 0],
        data["positions2"][-1, :, 1],
        data["positions2"][-1, :, 2],
        color="darkorange", s=20, alpha=0.8, label="Group 2",
    )
    ax_final.set_xlabel("x (m)")
    ax_final.set_ylabel("y (m)")
    ax_final.set_zlabel("z (m)")
    ax_final.set_title("Final Positions — Groups Mixed")
    ax_final.set_xlim(0, box_size)
    ax_final.set_ylim(0, box_size)
    ax_final.set_zlim(0, box_size)
    ax_final.legend()

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=50, blit=False, repeat=True,
    )
    fig.tight_layout()
    fig.anim = ani
    plt.show()


def plot_thermalisation(data):
    """
    Show temperature of each group converging to (T1+T2)/2.

    Rolling means are overlaid for clarity.
    """
    time = data["times"]
    temp1 = data["temp1"]
    temp2 = data["temp2"]
    t1_init = float(data["T1_initial"][0])
    t2_init = float(data["T2_initial"][0])
    t_eq = (t1_init + t2_init) / 2

    rolling_t1 = np.cumsum(temp1) / np.arange(1, len(temp1) + 1)
    rolling_t2 = np.cumsum(temp2) / np.arange(1, len(temp2) + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "Thermalisation — Two Temperature Groups", fontweight="bold"
    )

    ax.plot(
        time, temp1,
        color="steelblue", linewidth=0.8, alpha=0.2,
        label=f"Group 1 (T₁ = {t1_init:.0f} K)",
    )
    ax.plot(
        time, temp2,
        color="darkorange", linewidth=0.8, alpha=0.2,
        label=f"Group 2 (T₂ = {t2_init:.0f} K)",
    )
    ax.plot(
        time, rolling_t1,
        color="steelblue", linewidth=1.2,
        label="Group 1 rolling mean",
    )
    ax.plot(
        time, rolling_t2,
        color="darkorange", linewidth=1.2,
        label="Group 2 rolling mean",
    )
    ax.axhline(
        t_eq,
        color="darkred", linestyle="--", linewidth=1.5,
        label=f"Expected T_eq = {t_eq:.0f} K",
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title(
        "Temperature vs Time — should converge to (T₁+T₂)/2"
    )
    ax.legend()
    ax.grid(True, alpha=0.4)

    print(f"T1 initial           : {t1_init:.1f} K")
    print(f"T2 initial           : {t2_init:.1f} K")
    print(f"Expected equilibrium : {t_eq:.1f} K")
    print(f"Final T1             : {temp1[-1]:.1f} K")
    print(f"Final T2             : {temp2[-1]:.1f} K")
    print(
        f"Mean final T         : "
        f"{(temp1[-1] + temp2[-1]) / 2:.1f} K"
    )

    fig.tight_layout()
    plt.show()


def plot_physics_summary(data):
    """
    Display a 2x3 figure of simulation physics vs kinetic theory.

    Subplots:
      [0,0] Total KE vs Time
      [0,1] RMS Speed vs Time vs theoretical c_rms at T_eq
      [0,2] Temperature from KE — both groups and T_eq
      [1,0] Pressure vs Time — ideal gas law at T_eq
      [1,1] Momentum Ratio — conservation check
      [1,2] Collision Rate vs Time — kinetic theory
    """
    time = data["times"]
    ke = data["ke_total"]
    dt = float(data["time_step"][0])
    t1_init = float(data["T1_initial"][0])
    t2_init = float(data["T2_initial"][0])
    t_eq = (t1_init + t2_init) / 2
    mass = float(data["masses"][0])
    radius = float(data["radii"][0])
    n_half = data["positions1"].shape[1]
    n_total = n_half * 2
    box_size = float(data["box_size"][0])
    volume = box_size ** 3
    n_density = n_total / volume

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Figure 1 — Thermalisation Physics Summary",
        fontweight="bold",
    )

    # [0,0] Total KE vs Time
    ax = axes[0, 0]
    ax.plot(time, ke, color="steelblue", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Kinetic Energy (J)")
    ax.set_title("Total Kinetic Energy vs Time")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(True, alpha=0.4)

    # [0,1] c_rms vs Time for both groups and theoretical at T_eq
    ax = axes[0, 1]
    speeds1 = np.linalg.norm(data["velocities1"], axis=2)
    speeds2 = np.linalg.norm(data["velocities2"], axis=2)
    c_rms1 = np.sqrt(np.mean(speeds1 ** 2, axis=1))
    c_rms2 = np.sqrt(np.mean(speeds2 ** 2, axis=1))
    c_rms_theory = np.sqrt(3 * sciconst.Boltzmann * t_eq / mass)

    rolling_rms1 = np.cumsum(c_rms1) / np.arange(1, len(c_rms1) + 1)
    rolling_rms2 = np.cumsum(c_rms2) / np.arange(1, len(c_rms2) + 1)

    ax.plot(
        time, c_rms1, color="steelblue", linewidth=0.8, alpha=0.4
    )
    ax.plot(
        time, c_rms2, color="darkorange", linewidth=0.8, alpha=0.4
    )
    ax.plot(
        time, rolling_rms1,
        color="steelblue", linewidth=0.8,
        label="Group 1 Rolling c_rms",
    )
    ax.plot(
        time, rolling_rms2,
        color="darkorange", linewidth=0.8,
        label="Group 2 Rolling c_rms",
    )
    ax.axhline(
        c_rms_theory,
        color="darkred", linestyle="--", linewidth=1.5,
        label=f"Theoretical c_rms at T_eq = {c_rms_theory:.0f} m/s",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.set_title("RMS Speed vs Time — both groups converging")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [0,2] Temperature from KE — both groups vs T_eq
    ax = axes[0, 2]
    temp1 = data["temp1"]
    temp2 = data["temp2"]
    rolling_t1 = np.cumsum(temp1) / np.arange(1, len(temp1) + 1)
    rolling_t2 = np.cumsum(temp2) / np.arange(1, len(temp2) + 1)

    ax.plot(time, temp1, color="steelblue", linewidth=0.8, alpha=0.2)
    ax.plot(
        time, temp2, color="darkorange", linewidth=0.8, alpha=0.2
    )
    ax.plot(
        time, rolling_t1,
        color="steelblue", linewidth=1.2,
        label=f"Group 1 rolling mean ({rolling_t1[-1]:.1f} K)",
    )
    ax.plot(
        time, rolling_t2,
        color="darkorange", linewidth=1.2,
        label=f"Group 2 rolling mean ({rolling_t2[-1]:.1f} K)",
    )
    ax.axhline(
        t_eq,
        color="darkgreen", linestyle="--", linewidth=1.5,
        label=f"T_eq = {t_eq:.1f} K",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title("Temperature from KE — Equipartition Theorem")
    ax.legend()
    ax.grid(True, alpha=0.4)

    # [1,0] Pressure vs Time
    ax = axes[1, 0]
    pressures = data["pressures"]
    p_theory = n_total * sciconst.Boltzmann * t_eq / volume
    rolling_p = (
        np.cumsum(pressures) / np.arange(1, len(pressures) + 1)
    )
    p_sim_final = rolling_p[-1]

    ax.plot(
        time, pressures,
        color="steelblue", linewidth=0.8, alpha=0.5,
        label="Instantaneous pressure",
    )
    ax.plot(
        time, rolling_p,
        color="red", linewidth=1.2,
        label=f"Running mean ({p_sim_final:.2e} Pa)",
    )
    ax.axhline(
        p_theory,
        color="darkgreen", linestyle="--", linewidth=1.5,
        label=f"Theoretical ({p_theory:.2e} Pa)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pressure (Pa)")
    ax.set_title("Pressure vs Time — Ideal Gas Law at T_eq")
    ax.legend()
    ax.grid(True, alpha=0.4)

    print(f"Theoretical pressure : {p_theory:.4e} Pa")
    print(f"Simulated pressure   : {p_sim_final:.4e} Pa")
    print(
        f"Difference           : "
        f"{100 * abs(p_sim_final - p_theory) / p_theory:.2f}%"
    )

    # [1,1] Momentum Ratio
    ax = axes[1, 1]
    all_speeds = np.concatenate([speeds1, speeds2], axis=1)
    masses = data["masses"]
    p_vec = data["momentum"]
    p_scalar_sum = np.sum(
        all_speeds * masses[np.newaxis, :], axis=1
    )
    p_vec_mag = np.linalg.norm(p_vec, axis=1)
    ratio = p_vec_mag / p_scalar_sum
    rolling_ratio = np.cumsum(ratio) / np.arange(1, len(ratio) + 1)

    ax.plot(
        time, ratio, color="forestgreen", linewidth=0.8, alpha=0.3
    )
    ax.plot(
        time, rolling_ratio,
        color="darkred", linewidth=1.5,
        label=f"Rolling mean ({rolling_ratio[-1]:.4f})",
    )
    ax.axhline(
        0,
        color="black", linestyle=":", linewidth=1.0,
        label="Target ~ 0",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("|Σp_i| / Σ|p_i|")
    ax.set_title("Momentum Ratio — should be ~0")
    ax.legend()
    ax.grid(True, alpha=0.4)

    print(f"Mean momentum ratio  : {np.mean(ratio):.4f}")

    # [1,2] Collision Rate vs Time
    ax = axes[1, 2]
    v_mean = np.sqrt(
        8 * sciconst.Boltzmann * t_eq / (np.pi * mass)
    )
    col_theory = (
        np.sqrt(2) * n_density * np.pi * (2 * radius) ** 2 * v_mean
    )
    col_rate = 2 * (data["collision_counts"] / dt) / n_total
    rolling_col = (
        np.cumsum(col_rate) / np.arange(1, len(col_rate) + 1)
    )

    ax.plot(
        time, col_rate, color="steelblue", linewidth=0.8, alpha=0.3
    )
    ax.plot(
        time, rolling_col,
        color="darkorange", linewidth=1.5,
        label=f"Rolling mean ({rolling_col[-1]:.2e} s⁻¹)",
    )
    ax.axhline(
        col_theory,
        color="darkred", linestyle="--", linewidth=1.5,
        label=f"Theoretical ({col_theory:.2e} s⁻¹)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Collision Rate (s⁻¹)")
    ax.set_title("Collision Rate vs Time — Kinetic Theory")
    ax.legend()
    ax.grid(True, alpha=0.4)

    fig.tight_layout()
    plt.show()
    show_results_summary(data)


def plot_mb_comparison(data):
    """
    Compare final speed distributions against Maxwell-Boltzmann.

    Both groups are compared against the theoretical MB distribution
    at T_eq = (T1+T2)/2, showing convergence from T1 and T2.
    """
    mass = float(data["masses"][0])
    t1_init = float(data["T1_initial"][0])
    t2_init = float(data["T2_initial"][0])
    t_eq = (t1_init + t2_init) / 2

    final_speeds_g1 = np.linalg.norm(data["velocities1"][-1], axis=1)
    final_speeds_g2 = np.linalg.norm(data["velocities2"][-1], axis=1)

    max_speed = (
        max(np.max(final_speeds_g1), np.max(final_speeds_g2)) * 1.2
    )
    speed_range = np.linspace(0, max_speed, 300)

    def mb_pdf(temp):
        a = np.sqrt(sciconst.Boltzmann * temp / mass)
        return (
            np.sqrt(2 / np.pi)
            * (speed_range ** 2 / a ** 3)
            * np.exp(-speed_range ** 2 / (2 * a ** 2))
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        "Final Speed Distribution — Thermalisation",
        fontweight="bold",
    )

    ax.hist(
        final_speeds_g1, bins=15, density=True, alpha=0.5,
        color="steelblue",
        label=f"Group 1 final (started at {t1_init:.0f} K)",
    )
    ax.hist(
        final_speeds_g2, bins=15, density=True, alpha=0.5,
        color="darkorange",
        label=f"Group 2 final (started at {t2_init:.0f} K)",
    )
    ax.plot(
        speed_range, mb_pdf(t1_init),
        color="steelblue", linestyle="--", linewidth=1.2,
        label=f"MB at T₁ = {t1_init:.0f} K",
    )
    ax.plot(
        speed_range, mb_pdf(t2_init),
        color="darkorange", linestyle="--", linewidth=1.2,
        label=f"MB at T₂ = {t2_init:.0f} K",
    )
    ax.plot(
        speed_range, mb_pdf(t_eq),
        color="darkred", linestyle="-", linewidth=2.0,
        label=f"MB at T_eq = {t_eq:.0f} K",
    )

    ax.set_xlabel("Speed (m/s)")
    ax.set_ylabel("Probability Density")
    ax.set_title(
        f"Both groups should converge to MB at T_eq = {t_eq:.0f} K"
    )
    ax.legend()
    ax.grid(True, alpha=0.4)

    fig.tight_layout()
    plt.show()


def main(filename="twoTemp_particle_data.npz"):
    """Load data and produce all thermalisation plots."""
    data = data_import(filename)
    if data is None:
        return
    plot_trajectories(data)
    plot_thermalisation(data)
    plot_mb_comparison(data)
    plot_physics_summary(data)


if __name__ == "__main__":
    main()