"""
benchmarks.py
=============
Standalone physical benchmarking script for the gas particle simulation.

Produces four quantified benchmarks, each saved as a PNG and printed
to the console for direct copy-paste into the report.

Benchmarks:
    1. Algorithm Scaling  — runtime vs N for Simple O(N²),
                            Cell-list O(N), KD-tree O(NlogN)
    2. dt Sensitivity     — KE drift vs timestep
                            (Forward Euler stability analysis)
    3. Collision Rate vs T — simulated rate vs kinetic theory
                             as T is varied
    4. Pressure vs Density — simulated P vs ideal gas law PV = NkT
                             as N/V is varied

Run from the terminal:
    python benchmarks.py

All plots are saved to the working directory as benchmark_*.png
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import scipy.constants as sciconst

from particleClass import Particle
from boxClass import Box


# ── Shared constants ──────────────────────────────────────────────────

MASS = 1.67e-27    # proton mass (kg)
RADIUS = 0.3       # particle radius (m)
T_REF = 300.0      # reference temperature (K)
SEED = 1524


def _make_particles(n, temperature, box_size, rng):
    """Initialise n particles at temperature inside a cubic box."""
    sigma = np.sqrt(sciconst.Boltzmann * temperature / MASS)
    return [
        Particle(
            MASS,
            RADIUS,
            rng.uniform(RADIUS, box_size - RADIUS, size=3),
            rng.normal(0.0, sigma, size=3),
        )
        for _ in range(n)
    ]


# ── Benchmark 1 — Algorithm Scaling: Runtime vs N ────────────────────

def benchmark_algorithm_scaling():
    """
    Time one collision-detection step for Simple, Cell-list, and
    KD-tree algorithms across a range of N values.

    Plots runtime vs N on a log-log scale and fits O(N^k) lines
    to confirm theoretical scaling.
    """
    print("\n" + "=" * 60)
    print("BENCHMARK 1: Algorithm Scaling (Runtime vs N)")
    print("=" * 60)

    n_values = [10, 25, 50, 100, 200, 400, 800, 1500, 3000]
    box_size = 200.0
    repeats = 3  # average over this many timed steps per N

    times_simple = []
    times_cell = []
    times_kd = []

    for n in n_values:
        rng = np.random.default_rng(SEED)
        particles = _make_particles(n, T_REF, box_size, rng)
        box = Box(0, box_size, 0, box_size, 0, box_size)

        # Warm up (one untimed step)
        for p in particles:
            p.move(0.001)
        for p in particles:
            box.collide(p)

        # Simple O(N²) — skip for large N (too slow)
        if n <= 800:
            t0 = time.perf_counter()
            for _ in range(repeats):
                box.particles_collide_count_simple(
                    particles, restitution=1.0
                )
            times_simple.append(
                (time.perf_counter() - t0) / repeats
            )
        else:
            times_simple.append(np.nan)

        # Cell-list O(N)
        t0 = time.perf_counter()
        for _ in range(repeats):
            box.particles_collide_count_cell(
                particles, restitution=1.0
            )
        times_cell.append((time.perf_counter() - t0) / repeats)

        # KD-tree O(NlogN)
        t0 = time.perf_counter()
        for _ in range(repeats):
            box.particles_collide_count_kd(
                particles, restitution=1.0
            )
        times_kd.append((time.perf_counter() - t0) / repeats)

        print(
            f"  N={n:5d} | simple={times_simple[-1]:.4f}s | "
            f"cell={times_cell[-1]:.4f}s | kd={times_kd[-1]:.4f}s"
        )

    n_arr = np.array(n_values, dtype=float)
    t_simple = np.array(times_simple)
    t_cell = np.array(times_cell)
    t_kd = np.array(times_kd)

    def fit_slope(ns, ts):
        """Fit a log-log slope to valid (non-nan, positive) points."""
        mask = ~np.isnan(ts) & (ts > 0)
        if mask.sum() < 2:
            return np.nan, np.nan
        coeffs = np.polyfit(np.log(ns[mask]), np.log(ts[mask]), 1)
        return coeffs[0], coeffs[1]

    slope_s, _ = fit_slope(n_arr, t_simple)
    slope_c, _ = fit_slope(n_arr, t_cell)
    slope_k, _ = fit_slope(n_arr, t_kd)

    print(f"\n  Fitted log-log slopes:")
    print(f"    Simple   : O(N^{slope_s:.2f})  [expected ~2.00]")
    print(f"    Cell-list: O(N^{slope_c:.2f})  [expected ~1.00]")
    print(
        f"    KD-tree  : O(N^{slope_k:.2f})  [expected ~1.00–1.30]"
    )

    # Reference lines
    n_ref = n_arr[~np.isnan(t_simple)]
    t0_s = t_simple[~np.isnan(t_simple)][0]
    ref_n2 = t0_s * (n_ref / n_ref[0]) ** 2
    ref_n1 = t_cell[0] * (n_arr / n_arr[0]) ** 1

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle(
        "Benchmark 1 — Algorithm Scaling: Runtime vs N",
        fontweight="bold",
    )

    mask_s = ~np.isnan(t_simple)
    ax.loglog(
        n_arr[mask_s], t_simple[mask_s], "o-", color="tomato",
        label=f"Simple O(N²)  [fitted: N^{slope_s:.2f}]",
    )
    ax.loglog(
        n_arr, t_cell, "s-", color="steelblue",
        label=f"Cell-list O(N)  [fitted: N^{slope_c:.2f}]",
    )
    ax.loglog(
        n_arr, t_kd, "^-", color="forestgreen",
        label=f"KD-tree O(NlogN)  [fitted: N^{slope_k:.2f}]",
    )
    ax.loglog(
        n_ref, ref_n2, "--", color="tomato",
        alpha=0.4, linewidth=1, label="O(N²) reference",
    )
    ax.loglog(
        n_arr, ref_n1, "--", color="steelblue",
        alpha=0.4, linewidth=1, label="O(N) reference",
    )

    ax.set_xlabel("Number of Particles N")
    ax.set_ylabel("Time per step (s)")
    ax.set_title(
        "Log-log plot — slope confirms algorithmic complexity"
    )
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig("benchmark_1_scaling.png", dpi=150)
    print("\n  Saved: benchmark_1_scaling.png")
    plt.show()


# ── Benchmark 2 — dt Sensitivity: KE Drift vs Timestep ───────────────

def benchmark_dt_sensitivity():
    """
    Vary the timestep dt and measure the % KE drift over a fixed
    number of steps.

    Characterises the stability boundary of the Forward Euler
    integrator used for particle motion.
    """
    print("\n" + "=" * 60)
    print("BENCHMARK 2: dt Sensitivity (KE Drift vs Timestep)")
    print("=" * 60)

    n = 50
    box_size = 20.0
    steps = 500
    dt_values = [0.1, 0.05, 0.01, 0.005, 0.001, 0.0005, 0.0001]

    drifts = []
    ke_series = {}

    for dt in dt_values:
        rng = np.random.default_rng(SEED)
        particles = _make_particles(n, T_REF, box_size, rng)
        box = Box(0, box_size, 0, box_size, 0, box_size)

        ke_arr = np.zeros(steps)
        for i in range(steps):
            for p in particles:
                p.move(dt)
            for p in particles:
                box.collide(p)
            box.particles_collide_count_cell(
                particles, restitution=1.0
            )
            ke_arr[i] = sum(p.kinetic_energy() for p in particles)

        ke_series[dt] = ke_arr
        drift = 100 * np.std(ke_arr) / np.mean(ke_arr)
        drifts.append(drift)
        print(f"  dt={dt:.5f}s | KE drift = {drift:.4f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Benchmark 2 — dt Sensitivity (Forward Euler Stability)",
        fontweight="bold",
    )

    # Left: normalised KE vs time for each dt
    colours = plt.cm.viridis(np.linspace(0.1, 0.9, len(dt_values)))
    for dt, col in zip(dt_values, colours):
        ke = ke_series[dt]
        ke_norm = ke / ke[0]
        t_arr = np.arange(steps) * dt
        axes[0].plot(
            t_arr, ke_norm, linewidth=0.8, color=col, label=f"dt={dt}"
        )
    axes[0].set_ylim(0.95, 1.05)
    axes[0].ticklabel_format(axis="y", style="plain")
    axes[0].axhline(1.0, color="black", linestyle=":", linewidth=1)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("KE / KE₀  (normalised)")
    axes[0].set_title(
        "Normalised KE vs Time — instability grows with dt"
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Right: drift vs dt (log-log)
    axes[1].loglog(
        dt_values, drifts, "o-", color="steelblue", linewidth=1.5
    )
    axes[1].set_xlabel("Timestep dt (s)")
    axes[1].set_ylabel("KE drift after run (%)")
    axes[1].set_title(
        "KE Drift vs dt — smaller dt → better conservation"
    )
    axes[1].grid(True, which="both", alpha=0.3)

    # Annotate the stable region
    stable_dt = [dt for dt, d in zip(dt_values, drifts) if d < 0.1]
    if stable_dt:
        axes[1].axvline(
            max(stable_dt),
            color="darkgreen", linestyle="--", linewidth=1.2,
            label=f"<0.1% drift: dt ≤ {max(stable_dt)}",
        )
        axes[1].legend()

    fig.tight_layout()
    fig.savefig("benchmark_2_dt_sensitivity.png", dpi=150)
    print("\n  Saved: benchmark_2_dt_sensitivity.png")
    plt.show()


# ── Benchmark 3 — Collision Rate vs Temperature ───────────────────────

def benchmark_collision_rate_vs_temp():
    """
    Compare the simulated per-particle collision rate against the
    kinetic theory prediction across a range of temperatures:

        Z = sqrt(2) * n * pi * (2r)^2 * sqrt(8 k_B T / pi m)

    Note: absolute values may differ due to finite-box effects
    (mfp ≈ box), but the sqrt(T) scaling trend should hold.
    """
    print("\n" + "=" * 60)
    print("BENCHMARK 3: Collision Rate vs Temperature")
    print("=" * 60)

    n = 150
    box_size = 40.0
    dt = 0.001
    steps = 1000
    t_values = [100, 200, 300, 500, 700, 1000]

    rates_sim = []
    rates_theory = []
    n_density = n / box_size ** 3

    for temperature in t_values:
        rng = np.random.default_rng(SEED)
        particles = _make_particles(n, temperature, box_size, rng)
        box = Box(0, box_size, 0, box_size, 0, box_size)
        counts = []

        for _ in range(steps):
            for p in particles:
                p.move(dt)
            for p in particles:
                box.collide(p)
            counts.append(
                box.particles_collide_count_cell(
                    particles, restitution=1.0
                )
            )

        warmup = steps // 4
        rate_sim = 2 * np.mean(counts[warmup:]) / (dt * n)
        v_mean = np.sqrt(
            8 * sciconst.Boltzmann * temperature / (np.pi * MASS)
        )
        rate_theory = (
            np.sqrt(2) * n_density * np.pi
            * (2 * RADIUS) ** 2 * v_mean
        )
        mfp = 1.0 / (
            np.sqrt(2) * n_density * np.pi * (2 * RADIUS) ** 2
        )

        rates_sim.append(rate_sim)
        rates_theory.append(rate_theory)
        print(
            f"  T={temperature:5.0f} K | sim={rate_sim:.3e} | "
            f"theory={rate_theory:.3e} "
            f"| mfp={mfp:.1f} m (box={box_size} m)"
        )

    # Normalise to T_REF=300 K to check sqrt(T) scaling trend
    idx_ref = t_values.index(300) if 300 in t_values else 0
    t_arr = np.array(t_values, dtype=float)
    norm_sim = np.array(rates_sim) / rates_sim[idx_ref]
    norm_theory = np.array(rates_theory) / rates_theory[idx_ref]
    sqrt_t_trend = np.sqrt(t_arr / t_values[idx_ref])

    print(
        f"\n  Normalised rates (relative to T={t_values[idx_ref]} K):"
    )
    for temperature, ns, nt in zip(t_values, norm_sim, norm_theory):
        print(
            f"  T={temperature:5.0f} K | sim={ns:.3f} | theory={nt:.3f}"
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Benchmark 3 — Collision Rate vs Temperature",
        fontweight="bold",
    )

    # Left: absolute rates
    axes[0].plot(
        t_arr, rates_sim, "o-", color="steelblue",
        label="Simulated rate",
    )
    axes[0].plot(
        t_arr, rates_theory, "s--", color="darkred",
        label="Kinetic theory",
    )
    axes[0].set_xlabel("Temperature (K)")
    axes[0].set_ylabel("Per-particle collision rate Z (s⁻¹)")
    axes[0].set_title(
        "Absolute collision rate — diverges due to finite-box effects"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: normalised — should track sqrt(T)
    axes[1].plot(
        t_arr, norm_sim, "o-", color="steelblue",
        label="Simulated (normalised)",
    )
    axes[1].plot(
        t_arr, norm_theory, "s--", color="darkred",
        label="Theory (normalised)",
    )
    axes[1].plot(
        t_arr, sqrt_t_trend, "k:", linewidth=1.5,
        label="sqrt(T/T₀) expected scaling",
    )
    axes[1].set_xlabel("Temperature (K)")
    axes[1].set_ylabel("Z / Z(T₀)  [normalised at T₀ = 300 K]")
    axes[1].set_title(
        "Normalised rate — should track sqrt(T) trend"
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("benchmark_3_collision_rate_vs_T.png", dpi=150)
    print("\n  Saved: benchmark_3_collision_rate_vs_T.png")
    plt.show()


# ── Benchmark 4 — Pressure vs Density ────────────────────────────────

def benchmark_pressure_vs_density():
    """
    Vary N at fixed box size to change gas density and compare the
    measured pressure with the ideal gas law P = NkT/V = n*k_B*T.
    """
    print("\n" + "=" * 60)
    print("BENCHMARK 4: Pressure vs Density (Ideal Gas Law)")
    print("=" * 60)

    box_size = 30.0
    dt = 0.001
    steps = 800
    n_values = [50, 100, 200, 300, 400, 600]
    volume = box_size ** 3
    wall_area = 6 * box_size ** 2

    p_sim_list = []
    p_theory_list = []

    for n in n_values:
        rng = np.random.default_rng(SEED)
        particles = _make_particles(n, T_REF, box_size, rng)
        box = Box(0, box_size, 0, box_size, 0, box_size)
        pressures = []

        for _ in range(steps):
            for p in particles:
                p.move(dt)
            dp = sum(box.collide(p) for p in particles)
            pressures.append(dp / (wall_area * dt))
            box.particles_collide_count_cell(
                particles, restitution=1.0
            )

        warmup = steps // 4
        p_sim = np.mean(pressures[warmup:])
        p_theory = n * sciconst.Boltzmann * T_REF / volume
        pct = 100 * abs(p_sim - p_theory) / p_theory

        p_sim_list.append(p_sim)
        p_theory_list.append(p_theory)
        print(
            f"  N={n:4d} | P_sim={p_sim:.3e} Pa | "
            f"P_theory={p_theory:.3e} Pa | err={pct:.1f}%"
        )

    # Fit a line through origin to check P ∝ N
    n_arr = np.array(n_values, dtype=float)
    p_sim_arr = np.array(p_sim_list)
    p_th_arr = np.array(p_theory_list)
    slope_sim = np.polyfit(n_arr, p_sim_arr, 1)[0]
    slope_th = np.polyfit(n_arr, p_th_arr, 1)[0]
    print(
        f"\n  Linear fit slope:  sim={slope_sim:.3e} Pa/particle, "
        f"theory={slope_th:.3e} Pa/particle"
    )
    print(
        f"  Ratio (sim/theory) = {slope_sim / slope_th:.3f} "
        f" [ideal = 1.000]"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        "Benchmark 4 — Pressure vs Density (Ideal Gas Law PV = NkT)",
        fontweight="bold",
    )

    # Left: P vs N
    axes[0].plot(
        n_arr, p_th_arr, "s--", color="darkred",
        label="Ideal gas law P = NkT/V",
    )
    axes[0].plot(
        n_arr, p_sim_arr, "o-", color="steelblue",
        label="Simulated (running mean)",
    )
    axes[0].set_xlabel("Number of Particles N")
    axes[0].set_ylabel("Pressure (Pa)")
    axes[0].set_title(
        f"P vs N at T={T_REF:.0f} K, box={box_size} m"
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: P/P_theory ratio — should be ≈1 across all densities
    ratio = p_sim_arr / p_th_arr
    axes[1].plot(n_arr, ratio, "o-", color="forestgreen")
    axes[1].axhline(
        1.0, color="black", linestyle="--", linewidth=1,
        label="Ideal ratio = 1",
    )
    axes[1].fill_between(
        n_arr, 0.9, 1.1, alpha=0.1, color="green", label="±10% band"
    )
    axes[1].set_xlabel("Number of Particles N")
    axes[1].set_ylabel("P_sim / P_theory")
    axes[1].set_title(
        "Pressure Ratio — should be ≈1.0 (ideal gas behaviour)"
    )
    axes[1].set_ylim(0.7, 1.3)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("benchmark_4_pressure_vs_density.png", dpi=150)
    print("\n  Saved: benchmark_4_pressure_vs_density.png")
    plt.show()


if __name__ == "__main__":
    print("PHYS389 Gas Simulation — Physical Benchmarks")
    print("=" * 60)
    print("Running all 4 benchmarks. This will take a few minutes.")
    print("Plots are saved as benchmark_*.png\n")

    benchmark_algorithm_scaling()
    benchmark_dt_sensitivity()
    benchmark_collision_rate_vs_temp()
    benchmark_pressure_vs_density()

    print("\n" + "=" * 60)
    print("All benchmarks complete. Plots saved to working directory.")
    print("=" * 60)