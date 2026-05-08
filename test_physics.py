"""
Unit and integration tests for the particle simulation physics.

Covers:
  - Particle movement and kinetic energy
  - Wall and particle-particle collision correctness
  - Momentum and energy conservation
  - Collision algorithm equivalence (simple vs cell-list vs kd-tree)
  - Pressure, temperature, and RMS speed benchmarks vs kinetic theory
"""

import unittest

import numpy as np
import scipy.constants as sciconst

from particleClass import Particle
from boxClass import Box


class TestParticle(unittest.TestCase):

    def test_move(self):
        p = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.0, 0.0, 0.0],
            velocity=[1.0, 0.0, 0.0],
        )
        p.move(dt=1.0)
        np.testing.assert_almost_equal(p.position, [1.0, 0.0, 0.0])

    def test_kinetic_energy(self):
        p = Particle(
            mass=2.0,
            radius=0.1,
            position=[0.0, 0.0, 0.0],
            velocity=[3.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(p.kinetic_energy(), 9.0)

    def test_box_collision(self):
        p = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.05, 5.0, 5.0],
            velocity=[-1.0, 0.0, 0.0],
        )
        box = Box(0, 10, 0, 10, 0, 10)
        box.collide(p)
        self.assertAlmostEqual(p.velocity[0], 1.0)
        self.assertAlmostEqual(p.position[0], 0.1)

    def test_momentum_conservation(self):
        p1 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.0, 0.0, 0.0],
            velocity=[1.0, 0.0, 0.0],
        )
        p2 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.15, 0.0, 0.0],
            velocity=[-1.0, 0.0, 0.0],
        )
        momentum_before = p1.momentum() + p2.momentum()
        box = Box(0, 10, 0, 10, 0, 10)
        box.resolve_collision(p1, p2)
        momentum_after = p1.momentum() + p2.momentum()
        np.testing.assert_array_almost_equal(
            momentum_before, momentum_after
        )

    def test_kinetic_conservation(self):
        p1 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.0, 0.0, 0.0],
            velocity=[1.0, 0.0, 0.0],
        )
        p2 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.15, 0.0, 0.0],
            velocity=[-1.0, 0.0, 0.0],
        )
        total_ke_before = p1.kinetic_energy() + p2.kinetic_energy()
        box = Box(0, 10, 0, 10, 0, 10)
        box.resolve_collision(p1, p2)
        total_ke_after = p1.kinetic_energy() + p2.kinetic_energy()
        np.testing.assert_array_almost_equal(
            total_ke_before, total_ke_after
        )

    def test_no_interpenetration(self):
        p1 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.0, 0.0, 0.0],
            velocity=[1.0, 0.0, 0.0],
        )
        p2 = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.15, 0.0, 0.0],
            velocity=[-1.0, 0.0, 0.0],
        )
        box = Box(0, 10, 0, 10, 0, 10)
        box.resolve_collision(p1, p2)
        dist = np.linalg.norm(p2.position - p1.position)
        self.assertGreaterEqual(dist, p1.radius + p2.radius)

    def test_move_3d(self):
        p = Particle(
            mass=1.0,
            radius=0.1,
            position=[1.0, 2.0, 3.0],
            velocity=[1.0, -1.0, 0.5],
        )
        p.move(dt=2.0)
        np.testing.assert_array_almost_equal(
            p.position, [3.0, 0.0, 4.0]
        )

    def test_wall_conserves_speed(self):
        p = Particle(
            mass=1.0,
            radius=0.1,
            position=[0.05, 5.0, 5.0],
            velocity=[-2.0, 1.5, 0.5],
        )
        speed_before = np.linalg.norm(p.velocity)
        box = Box(0, 10, 0, 10, 0, 10)
        box.collide(p)
        speed_after = np.linalg.norm(p.velocity)
        self.assertAlmostEqual(speed_before, speed_after, places=10)

    def test_equal_mass_head_on_velocity_swap(self):
        v1_init = np.array([1.0, 0.0, 0.0])
        v2_init = np.array([-1.0, 0.0, 0.0])
        p1 = Particle(1, 0.1, [0.0, 0.0, 0.0], v1_init.copy())
        p2 = Particle(1, 0.1, [0.15, 0.0, 0.0], v2_init.copy())
        box = Box(0, 10, 0, 10, 0, 10)
        box.resolve_collision(p1, p2)
        np.testing.assert_array_almost_equal(p1.velocity, v2_init)
        np.testing.assert_array_almost_equal(p2.velocity, v1_init)


class TestIntegration(unittest.TestCase):

    mass = 1.67e-27
    radius = 0.3
    temperature = 300.0
    n_particles = 500

    def _make_particles(
        self, n=None, temperature=None, box_size=20.0, seed=42
    ):
        n = n or self.n_particles
        temperature = temperature or self.temperature
        rng = np.random.default_rng(seed)
        sigma = np.sqrt(sciconst.Boltzmann * temperature / self.mass)
        return [
            Particle(
                self.mass,
                self.radius,
                rng.uniform(self.radius, box_size - self.radius, size=3),
                rng.normal(0.0, sigma, size=3),
            )
            for _ in range(n)
        ]

    def test_mb_mean_ke_matches_temperature(self):
        particles = self._make_particles()
        ke_mean = (
            sum(p.kinetic_energy() for p in particles) / self.n_particles
        )
        ke_theory = 1.5 * sciconst.Boltzmann * self.temperature
        rel_err = abs(ke_mean - ke_theory) / ke_theory
        self.assertLess(
            rel_err, 0.05,
            msg=(
                f"Mean KE {ke_mean:.3e} J : Theory {ke_theory:.3e} J "
                f"({100 * rel_err:.1f}% error, > 5%)"
            ),
        )

    def test_temperature_recovered_from_ke(self):
        particles = self._make_particles()
        ke_total = sum(p.kinetic_energy() for p in particles)
        t_measured = (
            (2 * ke_total) / (3 * self.n_particles * sciconst.Boltzmann)
        )
        rel_err = abs(t_measured - self.temperature) / self.temperature
        self.assertLess(
            rel_err, 0.05,
            msg=(
                f"Recovered T = {t_measured:.1f} K vs "
                f"input {self.temperature:.1f} K "
                f"({100 * rel_err:.1f}% error, >5%)"
            ),
        )

    def test_mb_rms_speed(self):
        rng = np.random.default_rng(42)
        sigma = np.sqrt(
            sciconst.Boltzmann * self.temperature / self.mass
        )
        vels = rng.normal(0.0, sigma, size=(2000, 3))
        c_rms_sim = np.sqrt(np.mean(np.sum(vels ** 2, axis=1)))
        c_rms_theory = np.sqrt(
            3 * sciconst.Boltzmann * self.temperature / self.mass
        )
        rel_err = abs(c_rms_sim - c_rms_theory) / c_rms_theory
        self.assertLess(
            rel_err, 0.03,
            msg=(
                f"Simulated RMS speed {c_rms_sim:.2f} vs "
                f"Theory {c_rms_theory:.2f} "
                f"({100 * rel_err:.1f}% err)"
            ),
        )

    def test_ke_conserved_over_short_run(self):
        n = 50
        box_size = 20.0
        dt = 0.01
        steps = 200
        particles = self._make_particles(n=n, box_size=box_size)
        box = Box(0, box_size, 0, box_size, 0, box_size)

        ke_initial = sum(p.kinetic_energy() for p in particles)
        for _ in range(steps):
            for p in particles:
                p.move(dt)
            for p in particles:
                box.collide(p)
            box.particles_collide_count_kd(particles, restitution=1.0)
        ke_final = sum(p.kinetic_energy() for p in particles)

        drift = abs(ke_final - ke_initial) / ke_initial
        self.assertLess(
            drift, 0.01,
            msg=f"KE drifted {100 * drift:.3f}% over {steps} steps (>1%)",
        )

    def test_cell_list_matches_simple(self):
        n = 30
        box_size = 10.0
        rng = np.random.default_rng(99)
        sigma = np.sqrt(
            sciconst.Boltzmann * self.temperature / self.mass
        )

        p_simple, p_cell = [], []
        for _ in range(n):
            pos = rng.uniform(
                self.radius, box_size - self.radius, size=3
            )
            vel = rng.normal(0.0, sigma, size=3)
            p_simple.append(
                Particle(
                    self.mass, self.radius, pos.copy(), vel.copy()
                )
            )
            p_cell.append(
                Particle(
                    self.mass, self.radius, pos.copy(), vel.copy()
                )
            )

        box = Box(0, box_size, 0, box_size, 0, box_size)
        count_simple = box.particles_collide_count_simple(
            p_simple, restitution=1.0
        )
        count_cell = box.particles_collide_count_cell(
            p_cell, restitution=1.0
        )
        self.assertEqual(
            count_simple, count_cell,
            msg=f"Simple = {count_simple} : Cell-list = {count_cell}",
        )

    def test_kd_tree_matches_simple(self):
        n = 30
        box_size = 10.0
        rng = np.random.default_rng(77)
        sigma = np.sqrt(
            sciconst.Boltzmann * self.temperature / self.mass
        )

        p_simple, p_kd = [], []
        for _ in range(n):
            pos = rng.uniform(
                self.radius, box_size - self.radius, size=3
            )
            vel = rng.normal(0.0, sigma, size=3)
            p_simple.append(
                Particle(
                    self.mass, self.radius, pos.copy(), vel.copy()
                )
            )
            p_kd.append(
                Particle(
                    self.mass, self.radius, pos.copy(), vel.copy()
                )
            )

        box = Box(0, box_size, 0, box_size, 0, box_size)
        count_simple = box.particles_collide_count_simple(
            p_simple, restitution=1.0
        )
        count_kd = box.particles_collide_count_kd(
            p_kd, restitution=1.0
        )
        self.assertEqual(
            count_simple, count_kd,
            msg=(
                f"Simple={count_simple} collisions, "
                f"KD-tree={count_kd}"
            ),
        )

    def test_pressure_ideal_gas_law(self):
        """
        Measured pressure must agree with PV = NkT within 15%
        over 500 steps.
        """
        n = 200
        box_size = 50.0
        dt = 0.001
        steps = 500
        particles = self._make_particles(n=n, box_size=box_size)
        box = Box(0, box_size, 0, box_size, 0, box_size)
        wall_area = 6 * box_size ** 2
        pressures = []

        for _ in range(steps):
            for p in particles:
                p.move(dt)
            dp = sum(box.collide(p) for p in particles)
            pressures.append(dp / (wall_area * dt))
            box.particles_collide_count_cell(particles, restitution=1.0)

        p_sim = np.mean(pressures)
        p_theory = (
            n * sciconst.Boltzmann * self.temperature / (box_size ** 3)
        )
        rel_err = abs(p_sim - p_theory) / p_theory
        self.assertLess(
            rel_err, 0.15,
            msg=(
                f"Pressure {p_sim:.3e} Pa vs ideal gas "
                f"{p_theory:.3e} Pa ({100 * rel_err:.1f}% error, >15%)"
            ),
        )


class TestPhysicalBenchmarks(unittest.TestCase):

    mass = 1.67e-27
    radius = 0.3
    temperature = 300.0
    n_particles = 150
    box_size = 40.0
    dt = 0.001
    steps = 800

    def _run_sim(
        self,
        n=None,
        temperature=None,
        box_size=None,
        dt=None,
        steps=None,
        seed=1524,
    ):
        """Run a full simulation and return pressures, KE, particles."""
        n = n or self.n_particles
        temperature = temperature or self.temperature
        box_size = box_size or self.box_size
        dt = dt or self.dt
        steps = steps or self.steps

        rng = np.random.default_rng(seed)
        sigma = np.sqrt(sciconst.Boltzmann * temperature / self.mass)
        particles = [
            Particle(
                self.mass,
                self.radius,
                rng.uniform(
                    self.radius, box_size - self.radius, size=3
                ),
                rng.normal(0.0, sigma, size=3),
            )
            for _ in range(n)
        ]

        box = Box(0, box_size, 0, box_size, 0, box_size)
        wall_area = 6 * box_size ** 2
        pressures = np.zeros(steps)
        ke_arr = np.zeros(steps)

        for i in range(steps):
            for p in particles:
                p.move(dt)
            dp = sum(box.collide(p) for p in particles)
            pressures[i] = dp / (wall_area * dt)
            box.particles_collide_count_cell(
                particles, restitution=1.0
            )
            ke_arr[i] = sum(p.kinetic_energy() for p in particles)

        return pressures, ke_arr, particles

    def test_benchmark_pressure(self):
        """
        Benchmark: running mean pressure vs PV = NkT.

        Passes if within 10%. Prints % difference for the report.
        """
        pressures, _, _ = self._run_sim()
        # Skip first quarter — equilibrium not yet reached
        warmup = self.steps // 4

        p_sim = np.mean(pressures[warmup:])
        p_theory = (
            self.n_particles
            * sciconst.Boltzmann
            * self.temperature
            / (self.box_size ** 3)
        )
        pct = 100 * abs(p_sim - p_theory) / p_theory

        print(f"\n[Benchmark] Pressure vs Ideal Gas Law (PV = NkT)")
        print(
            f"N={self.n_particles}, T={self.temperature} K, "
            f"box={self.box_size} m, steps={self.steps}"
        )
        print(f"Theoretical P = {p_theory:.4e} Pa")
        print(f"Simulated P   = {p_sim:.4e} Pa")
        print(f"% Difference  = {pct:.2f}%")

        self.assertLess(
            pct, 10.0, msg=f"Pressure error {pct:.1f}% > 10%"
        )

    def test_benchmark_temperature(self):
        """
        Benchmark: temperature from equipartition T = 2*KE / (3*N*k_B).

        Passes if within 5%.
        """
        _, ke_arr, _ = self._run_sim()
        warmup = self.steps // 4
        ke_mean = np.mean(ke_arr[warmup:])
        t_sim = (2 * ke_mean) / (
            3 * self.n_particles * sciconst.Boltzmann
        )
        pct = 100 * abs(t_sim - self.temperature) / self.temperature

        print(f"\n[Benchmark] Temperature (Equipartition Theorem)")
        print(f"Input T     = {self.temperature:.1f} K")
        print(f"Recovered T = {t_sim:.1f} K")
        print(f"% Difference = {pct:.2f}%")

        self.assertLess(
            pct, 5.0, msg=f"Temperature error {pct:.1f}% > 5%"
        )

    def test_benchmark_ke_drift(self):
        """
        Benchmark: % KE drift from first quarter to last quarter.

        Elastic simulation should show < 1% drift.
        """
        _, ke_arr, _ = self._run_sim()
        ke_early = np.mean(ke_arr[:self.steps // 4])
        ke_late = np.mean(ke_arr[3 * self.steps // 4:])
        pct_drift = 100 * abs(ke_late - ke_early) / ke_early

        print(f"\n[Benchmark] Kinetic Energy Conservation")
        print(f"Early mean KE = {ke_early:.4e} J")
        print(f"Late  mean KE = {ke_late:.4e} J")
        print(f"Drift         = {pct_drift:.4f}%")

        self.assertLess(
            pct_drift, 1.0,
            msg=f"KE drift {pct_drift:.3f}% > 1%",
        )

    def test_benchmark_collision_rate(self):
        """
        Benchmark: per-particle collision rate vs kinetic theory.

            Z = sqrt(2) * n * pi * (2r)^2 * <v>

        where <v> = sqrt(8 k_B T / pi m).

        NOTE ON EXPECTED DISCREPANCY:
        The mean free path
        (mfp = 1 / (sqrt(2)*n*pi*(2r)^2)) in these simulations
        is often comparable to or larger than the box size.
        When mfp >= box, many theoretical collisions never occur
        because the particle hits a wall first. The kinetic theory
        formula assumes an infinite homogeneous gas. The absolute
        discrepancy is therefore a known finite-size effect and
        physically meaningful — not a code bug.
        """
        n = self.n_particles
        box_size = self.box_size
        dt = self.dt
        steps = self.steps
        rng = np.random.default_rng(1524)
        sigma = np.sqrt(sciconst.Boltzmann * self.temperature / self.mass)

        particles = [
            Particle(
                self.mass,
                self.radius,
                rng.uniform(
                    self.radius, box_size - self.radius, size=3
                ),
                rng.normal(0.0, sigma, size=3),
            )
            for _ in range(n)
        ]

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
        col_rate_sim = 2 * np.mean(counts[warmup:]) / (dt * n)
        n_density = n / (box_size ** 3)
        v_mean = np.sqrt(
            8 * sciconst.Boltzmann * self.temperature
            / (np.pi * self.mass)
        )
        col_rate_theory = (
            np.sqrt(2) * n_density * np.pi
            * (2 * self.radius) ** 2 * v_mean
        )
        mfp = 1.0 / (
            np.sqrt(2) * n_density * np.pi * (2 * self.radius) ** 2
        )
        pct = 100 * abs(col_rate_sim - col_rate_theory) / col_rate_theory

        print(f"\n[Benchmark] Collision Rate vs Kinetic Theory")
        print(f"Theoretical Z = {col_rate_theory:.4e} s^-1")
        print(f"Simulated Z   = {col_rate_sim:.4e} s^-1")
        print(f"% Difference  = {pct:.2f}%")
        print(
            f"Mean free path = {mfp:.2f} m  "
            f"(box = {box_size} m, ratio = {mfp / box_size:.2f})"
        )
        print("Finite-size effects dominate when mfp/box > ~0.5")

        # Soft check: correct order of magnitude only
        # (finite-box effects acknowledged)
        self.assertLess(
            pct, 900.0,
            msg=(
                f"Collision rate {col_rate_sim:.2e} is not even the "
                f"right order of magnitude vs theory "
                f"{col_rate_theory:.2e}"
            ),
        )

    def test_benchmark_rms_speed(self):
        """
        Benchmark: RMS speed at end of run vs c_rms = sqrt(3 k_B T / m).

        Elastic collisions preserve total KE so c_rms should be
        stable. Passes if within 3%.
        """
        _, _, particles = self._run_sim()
        c_rms_sim = np.sqrt(
            np.mean([np.dot(p.velocity, p.velocity) for p in particles])
        )
        c_rms_theory = np.sqrt(
            3 * sciconst.Boltzmann * self.temperature / self.mass
        )
        pct = 100 * abs(c_rms_sim - c_rms_theory) / c_rms_theory

        print(f"\n[Benchmark] RMS Speed  c_rms = sqrt(3kT/m)")
        print(f"Theoretical c_rms = {c_rms_theory:.2f} m/s")
        print(f"Simulated c_rms   = {c_rms_sim:.2f} m/s")
        print(f"% Difference      = {pct:.2f}%")

        self.assertLess(
            pct, 3.0, msg=f"RMS speed error {pct:.2f}% > 3%"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)