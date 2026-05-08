"""
Validation tests for the particle simulation.

Each function isolates a specific physical behaviour and
confirms it matches the expected result analytically.
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as sciconst

from particleClass import Particle
from boxClass import Box


def single_particle_wall_validation():
    """
    Validate wall collision physics with a single particle.

    Momentum magnitude should remain constant throughout,
    as only direction changes at each wall hit.
    """
    dt = 0.001
    steps = 500
    box = Box(0, 5.0, 0, 5.0, 0, 5.0)
    p = Particle(
        mass=1.67e-27,
        radius=0.1,
        position=[2.5, 2.5, 2.5],
        velocity=[1000.0, 500.0, 300.0],
    )

    times = np.zeros(steps)
    p_mag = np.zeros(steps)
    px = np.zeros(steps)

    for i in range(steps):
        p.move(dt)
        box.collide(p)
        times[i] = i * dt
        p_mag[i] = np.linalg.norm(p.momentum())
        px[i] = p.momentum()[0]

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    fig.suptitle(
        "Validation 1 — Single Particle Wall Collision",
        fontweight="bold",
    )

    axes[0].plot(times, p_mag, color="steelblue", linewidth=0.8)
    axes[0].set_ylabel("|p| (kg·m/s)")
    axes[0].set_title("Momentum Magnitude — should be constant")
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(times, px, color="darkorange", linewidth=0.8)
    axes[1].set_ylabel("px (kg·m/s)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("px — should flip sign at each x-wall hit")
    axes[1].grid(True, alpha=0.4)

    drift = 100 * abs(p_mag[-1] - p_mag[0]) / p_mag[0]
    print(f"Momentum magnitude drift : {drift:.6f}%  [should be ~0]")

    fig.tight_layout()
    plt.show()


def energy_conservation_validation():
    """
    Validate that particle-particle collisions are elastic.

    Total kinetic energy should remain constant throughout.
    Runs at three different N values to show it holds generally.
    """
    dt = 0.001
    steps = 500
    box_size = 10.0
    n_values = [10, 30, 50]
    rng = np.random.default_rng(1524)
    colours = ["steelblue", "darkorange", "forestgreen"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Validation 2 — Energy Conservation (Elastic Collisions)",
        fontweight="bold",
    )

    for n, col in zip(n_values, colours):
        box = Box(0, box_size, 0, box_size, 0, box_size)
        sigma = np.sqrt(sciconst.Boltzmann * 300.0 / 1.67e-27)
        particles = [
            Particle(
                1.67e-27,
                0.3,
                rng.uniform(0.3, box_size - 0.3, size=3),
                rng.normal(0.0, sigma, size=3),
            )
            for _ in range(n)
        ]

        times = np.zeros(steps)
        ke_arr = np.zeros(steps)

        for i in range(steps):
            for p in particles:
                p.move(dt)
            for p in particles:
                box.collide(p)
            box.particles_collide_count_cell(particles, restitution=1.0)
            ke_arr[i] = sum(p.kinetic_energy() for p in particles)
            times[i] = i * dt

        ke_norm = ke_arr / ke_arr[0]
        drift = 100 * abs(ke_arr[-1] - ke_arr[0]) / ke_arr[0]

        axes[0].plot(times, ke_arr, color=col, linewidth=0.8, label=f"N={n}")
        axes[1].plot(
            times,
            ke_norm,
            color=col,
            linewidth=0.8,
            label=f"N={n}  (drift={drift:.3f}%)",
        )

        print(
            f"N={n:3d} | Initial KE = {ke_arr[0]:.4e} J | "
            f"Final KE = {ke_arr[-1]:.4e} J | Drift = {drift:.4f}%"
        )

    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Total KE (J)")
    axes[0].set_title("Absolute KE — should be flat")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    axes[1].axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="KE/KE₀ = 1 (ideal)",
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("KE / KE₀")
    axes[1].set_title("Normalised KE — should stay at 1.0")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    fig.tight_layout()
    plt.show()


def interpenetration_validation():
    """
    Validate that no two particles ever overlap after a collision.

    Runs at three different radii and confirms minimum separation
    is always >= 2r. Shows the threshold scales linearly with radius.
    """
    dt = 0.001
    steps = 500
    n = 20
    radii = [0.1, 0.3, 0.5]
    colours = ["steelblue", "darkorange", "forestgreen"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Validation 3 — Interpenetration (No Overlap)",
        fontweight="bold",
    )

    for radius, col in zip(radii, colours):
        # Fresh rng and scaled box for each radius
        rng = np.random.default_rng(1524)
        box_size = max(10.0, n * radius * 3)
        box = Box(0, box_size, 0, box_size, 0, box_size)

        sigma = np.sqrt(sciconst.Boltzmann * 300.0 / 1.67e-27)
        particles = [
            Particle(
                1.67e-27,
                radius,
                rng.uniform(radius, box_size - radius, size=3),
                rng.normal(0.0, sigma, size=3),
            )
            for _ in range(n)
        ]

        times = np.zeros(steps)
        min_sep = np.zeros(steps)

        for i in range(steps):
            for p in particles:
                p.move(dt)
            for p in particles:
                box.collide(p)
            box.particles_collide_count_cell(particles, restitution=1.0)

            # Find minimum separation between any two particles
            positions = np.array([p.position for p in particles])
            min_d = np.inf
            for a in range(n):
                for b in range(a + 1, n):
                    d = np.linalg.norm(positions[a] - positions[b])
                    if d < min_d:
                        min_d = d

            times[i] = i * dt
            min_sep[i] = min_d

        min_allowed = 2 * radius
        violations = np.sum(min_sep < min_allowed * 0.99)
        min_achieved = np.min(min_sep)

        axes[0].plot(
            times,
            min_sep,
            color=col,
            linewidth=0.8,
            label=f"r={radius} m  (min={min_achieved:.4f} m)",
        )
        axes[0].axhline(
            min_allowed,
            color=col,
            linestyle="--",
            linewidth=1.0,
            alpha=0.6,
            label=f"2r={min_allowed} m",
        )
        axes[1].scatter(
            [radius],
            [min_achieved],
            color=col,
            s=80,
            zorder=5,
            label=f"r={radius}: min sep={min_achieved:.4f} m",
        )

        print(
            f"r={radius} | min separation={min_achieved:.4f} m | "
            f"threshold=2r={min_allowed} | violations={violations}"
        )

    # Reference line: min_sep should scale with 2r
    r_range = np.linspace(0.05, 0.6, 100)
    axes[1].plot(
        r_range,
        2 * r_range,
        "k--",
        linewidth=1.2,
        label="Expected: min sep = 2r",
    )

    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Minimum separation (m)")
    axes[0].set_title("Min separation vs time — should stay ≥ 2r")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.4)

    axes[1].set_xlabel("Particle radius r (m)")
    axes[1].set_ylabel("Minimum separation achieved (m)")
    axes[1].set_title(
        "Min separation scales with radius — confirms no overlap"
    )
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.4)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    single_particle_wall_validation()
    energy_conservation_validation()
    interpenetration_validation()