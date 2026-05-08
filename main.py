"""
Main simulation module for the gas particle simulation.

Provides two simulation modes:
  - run_simulation            : single-temperature gas
                                (Simple, Cell List, KD Tree)
  - thermalisation_simulation : two-group thermalisation

Results are saved to parameter-encoded .npz files. If a matching
file already exists the simulation is skipped and results are
loaded directly.
"""

import os

import numpy as np
import scipy.constants as sciconst

from particleClass import Particle
from boxClass import Box
import dataPlots
import thermalPlots


RANDOM_SEED = 1524  # Fixed seed for reproducibility


def build_filename(
    sim_type, box_size, particle_radius, particle_mass,
    gas_temp, dt, steps, num_particles,
):
    """Return a unique filename encoding the key simulation parameters.

    Allows previously-run simulations to be loaded directly without
    re-running.
    """
    return (
        f"sim_{sim_type}_N{num_particles}_T{gas_temp:.0f}"
        f"_box{box_size}_r{particle_radius}"
        f"_m{particle_mass:.2e}_dt{dt}_s{steps}.npz"
    )


def build_filename_therm(
    box_size, particle_radius, particle_mass,
    t1, t2, dt, steps, num_particles,
):
    """Return a filename encoding thermalisation simulation parameters.

    Allows previously-run simulations to be loaded directly without
    re-running.
    """
    return (
        f"therm_N{num_particles}_T1{t1:.0f}_T2{t2:.2e}"
        f"_box{box_size}_r{particle_radius}"
        f"_m{particle_mass:.2e}_dt{dt}_s{steps}.npz"
    )


def mb_std(temperature, mass):
    """Return the standard deviation of one MB velocity component.

    sigma = sqrt(k_B * T / m)
    """
    return np.sqrt(sciconst.Boltzmann * temperature / mass)


def generate_mb_velocity(temperature, mass, rng):
    """Return a 3-component velocity from the Maxwell-Boltzmann dist.

    Drawn at the given temperature for a particle of the given mass.
    """
    sigma = mb_std(temperature, mass)
    return rng.normal(0.0, sigma, size=3)


def initialise_particles(n, mass, radius, box_size, temperature, rng):
    """Initialise n particles with MB velocities inside the box.

    For n <= 1000 uses rejection sampling to avoid initial overlaps.
    For n > 1000 places particles randomly — overlaps are resolved
    by collision detection on the first few steps.
    """
    particles = []

    if n > 1000:
        for _ in range(n):
            pos = rng.uniform(radius, box_size - radius, size=3)
            vel = generate_mb_velocity(temperature, mass, rng)
            particles.append(Particle(mass, radius, pos, vel))
    else:
        min_separation = 2 * radius
        positions = []
        max_attempts = 10000

        for i in range(n):
            for _ in range(max_attempts):
                pos = rng.uniform(radius, box_size - radius, size=3)
                overlap = any(
                    np.linalg.norm(pos - ep) < min_separation
                    for ep in positions
                )
                if not overlap:
                    positions.append(pos)
                    vel = generate_mb_velocity(temperature, mass, rng)
                    particles.append(Particle(mass, radius, pos, vel))
                    break
            else:
                raise RuntimeError(
                    f"Could not place particle {i} after "
                    f"{max_attempts} attempts. Try reducing "
                    "num_particles or increasing box_size."
                )
    return particles


def _vectorised_move(particles, dt):
    """Advance all particle positions by one Euler step using numpy.

    Extracts position and velocity arrays, updates in bulk, then
    writes back — significantly faster than looping over Particle
    objects.
    """
    pos = np.array([p.position for p in particles])
    vel = np.array([p.velocity for p in particles])
    pos += vel * dt
    for p, new_pos in zip(particles, pos):
        p.position = new_pos


def _vectorised_collide(box, particles):
    """Apply vectorised wall collisions for all particles.

    For single-particle use (tests/validation) see Box.collide()
    in boxClass.py.

    Identifies which particles have crossed each wall boundary,
    corrects their positions, flips velocities, and accumulates
    the momentum transfer for pressure calculation.
    """
    pos = np.array([p.position for p in particles])
    vel = np.array([p.velocity for p in particles])
    mass = particles[0].mass
    r = particles[0].radius
    dp = 0.0

    # X walls
    hit_lo = pos[:, 0] - r < box.x_min
    hit_hi = pos[:, 0] + r > box.x_max
    pos[hit_lo, 0] = box.x_min + r
    pos[hit_hi, 0] = box.x_max - r
    dp += 2 * mass * (
        np.sum(np.abs(vel[hit_lo, 0]))
        + np.sum(np.abs(vel[hit_hi, 0]))
    )
    vel[hit_lo, 0] *= -1
    vel[hit_hi, 0] *= -1

    # Y walls
    hit_lo = pos[:, 1] - r < box.y_min
    hit_hi = pos[:, 1] + r > box.y_max
    pos[hit_lo, 1] = box.y_min + r
    pos[hit_hi, 1] = box.y_max - r
    dp += 2 * mass * (
        np.sum(np.abs(vel[hit_lo, 1]))
        + np.sum(np.abs(vel[hit_hi, 1]))
    )
    vel[hit_lo, 1] *= -1
    vel[hit_hi, 1] *= -1

    # Z walls
    hit_lo = pos[:, 2] - r < box.z_min
    hit_hi = pos[:, 2] + r > box.z_max
    pos[hit_lo, 2] = box.z_min + r
    pos[hit_hi, 2] = box.z_max - r
    dp += 2 * mass * (
        np.sum(np.abs(vel[hit_lo, 2]))
        + np.sum(np.abs(vel[hit_hi, 2]))
    )
    vel[hit_lo, 2] *= -1
    vel[hit_hi, 2] *= -1

    # Write back to particle objects (needed for collision detection)
    for i, p in enumerate(particles):
        p.position = pos[i]
        p.velocity = vel[i]

    return dp


def _compute_ke(particles):
    """Return total kinetic energy using vectorised numpy operations."""
    vel = np.array([p.velocity for p in particles])
    return 0.5 * particles[0].mass * np.sum(vel ** 2)


def _compute_momentum(particles):
    """Return total momentum vector using vectorised numpy operations."""
    vel = np.array([p.velocity for p in particles])
    return particles[0].mass * np.sum(vel, axis=0)


def run_simulation(
    sim_type, box_size, particle_radius, particle_mass,
    gas_temp, dt, steps, num_particles,
    status_callback=None,
):
    """Run a gas simulation and save results to a .npz file.

    If a matching file already exists, skip the simulation and load
    saved data directly for plotting.

    Parameters
    ----------
    sim_type : str
        Collision algorithm — 's' simple O(N^2), 'c' cell-list O(N),
        'kd' KD-tree O(NlogN).
    box_size : float
        Side length of the cubic box (m).
    particle_radius : float
        Radius of each particle (m).
    particle_mass : float
        Mass of each particle (kg).
    gas_temp : float
        Initial temperature (K).
    dt : float
        Timestep (s).
    steps : int
        Number of simulation steps.
    num_particles : int
        Number of particles.
    status_callback : callable, optional
        Receives status strings for UI updates.
    """
    def update_status(message):
        if status_callback:
            status_callback(message)

    filename = build_filename(
        sim_type, box_size, particle_radius, particle_mass,
        gas_temp, dt, steps, num_particles,
    )

    if os.path.exists(filename):
        update_status(f"Found existing data: {filename}")
        update_status("Loading saved data — skipping re-run")
        dataPlots.main(filename)
        return

    rng = np.random.default_rng(RANDOM_SEED)
    box = Box(0, box_size, 0, box_size, 0, box_size)
    wall_area = 6 * box_size ** 2

    update_status("Initialising simulation...")
    try:
        particles = initialise_particles(
            num_particles, particle_mass, particle_radius,
            box_size, gas_temp, rng,
        )
        update_status("Initialisation successful")
    except RuntimeError as e:
        update_status(f"Initialisation failed: {e}")
        return

    times = np.zeros(steps)
    positions = np.zeros((steps, num_particles, 3))
    velocities = np.zeros((steps, num_particles, 3))
    ke_arr = np.zeros(steps)
    mom_arr = np.zeros((steps, 3))
    pressure_arr = np.zeros(steps)
    collision_counts = np.zeros(steps, dtype=int)

    update_status("Simulation running...")

    for i in range(steps):
        _vectorised_move(particles, dt)

        dp_step = _vectorised_collide(box, particles)
        pressure_arr[i] = dp_step / (wall_area * dt)

        if sim_type == "s":
            n_collide = box.particles_collide_count_simple(
                particles, restitution=1.0,
            )
        elif sim_type == "c":
            n_collide = box.particles_collide_count_cell(
                particles, restitution=1.0,
            )
        elif sim_type == "kd":
            n_collide = box.particles_collide_count_kd(
                particles, restitution=1.0,
            )

        collision_counts[i] = n_collide
        times[i] = i * dt
        positions[i] = np.array([p.position for p in particles])
        velocities[i] = np.array([p.velocity for p in particles])
        ke_arr[i] = _compute_ke(particles)
        mom_arr[i] = _compute_momentum(particles)

    np.savez(
        filename,
        times=times,
        positions=positions,
        velocities=velocities,
        mass=particle_mass,
        ke=ke_arr,
        momentum=mom_arr,
        radii=np.array([p.radius for p in particles]),
        masses=np.array([p.mass for p in particles]),
        temperature=np.array([gas_temp]),
        pressures=pressure_arr,
        box_size=np.array([box_size]),
        collision_counts=collision_counts,
        time_step=np.array([dt]),
    )

    update_status(f"Simulation complete. Data saved to {filename}")
    dataPlots.main(filename)
    update_status("Idle")


def thermalisation_simulation(
    box_size, particle_radius, particle_mass,
    t1, t2, dt, steps, num_particles,
    status_callback=None,
):
    """Run a two-temperature thermalisation simulation.

    Particles are split equally into two groups initialised at t1
    and t2. Group 1 starts in the left half of the box, group 2 in
    the right half. Results are saved to a parameter-encoded .npz
    file. If a matching file already exists, load it directly.

    Parameters
    ----------
    box_size : float
        Side length of the cubic box (m).
    particle_radius : float
        Radius of each particle (m).
    particle_mass : float
        Mass of each particle (kg).
    t1 : float
        Initial temperature of group 1 (K).
    t2 : float
        Initial temperature of group 2 (K).
    dt : float
        Timestep (s).
    steps : int
        Number of simulation steps.
    num_particles : int
        Total particles (split equally between groups).
    status_callback : callable, optional
        Receives status strings for UI updates.
    """
    def update_status(message):
        if status_callback:
            status_callback(message)

    filename = build_filename_therm(
        box_size, particle_radius, particle_mass,
        t1, t2, dt, steps, num_particles,
    )

    if os.path.exists(filename):
        update_status(f"Found existing data: {filename}")
        update_status("Loading saved data — skipping re-run")
        thermalPlots.main(filename)
        return

    rng = np.random.default_rng(RANDOM_SEED)
    box = Box(0, box_size, 0, box_size, 0, box_size)
    wall_area = 6 * box_size ** 2
    half = num_particles // 2

    update_status("Initialising simulation...")
    try:
        group1 = initialise_particles(
            half, particle_mass, particle_radius, box_size, t1, rng,
        )
        group2 = initialise_particles(
            half, particle_mass, particle_radius, box_size, t2, rng,
        )
        update_status("Initialisation successful")
    except RuntimeError as e:
        update_status(f"Initialisation failed: {e}")
        return

    # Constrain group 1 to left half, group 2 to right half
    for p in group1:
        p.position[0] = p.position[0] % (box_size / 2)
        if p.position[0] < particle_radius:
            p.position[0] = particle_radius

    for p in group2:
        p.position[0] = (
            (p.position[0] % (box_size / 2)) + box_size / 2
        )
        if p.position[0] > box_size - particle_radius:
            p.position[0] = box_size - particle_radius

    particles = group1 + group2
    initial_pos1 = np.array([p.position for p in group1])
    initial_pos2 = np.array([p.position for p in group2])

    times = np.zeros(steps)
    temp1_arr = np.zeros(steps)
    temp2_arr = np.zeros(steps)
    ke_arr_total = np.zeros(steps)
    pressure_arr = np.zeros(steps)
    mom_arr = np.zeros((steps, 3))
    collision_counts = np.zeros(steps, dtype=int)
    positions1 = np.zeros((steps, half, 3))
    positions2 = np.zeros((steps, half, 3))
    velocities1 = np.zeros((steps, half, 3))
    velocities2 = np.zeros((steps, half, 3))

    update_status("Simulation running...")

    for i in range(steps):
        _vectorised_move(particles, dt)

        dp_step = _vectorised_collide(box, particles)
        pressure_arr[i] = dp_step / (wall_area * dt)

        n_collide = box.particles_collide_count_cell(
            particles, restitution=1.0,
        )
        collision_counts[i] = n_collide

        ke_group1 = _compute_ke(group1)
        ke_group2 = _compute_ke(group2)
        temp1_arr[i] = (
            (2 * ke_group1) / (3 * half * sciconst.Boltzmann)
        )
        temp2_arr[i] = (
            (2 * ke_group2) / (3 * half * sciconst.Boltzmann)
        )

        times[i] = i * dt
        positions1[i] = np.array([p.position for p in group1])
        positions2[i] = np.array([p.position for p in group2])
        velocities1[i] = np.array([p.velocity for p in group1])
        velocities2[i] = np.array([p.velocity for p in group2])
        ke_arr_total[i] = ke_group1 + ke_group2
        mom_arr[i] = _compute_momentum(particles)

    np.savez(
        filename,
        times=times,
        positions1=positions1,
        positions2=positions2,
        velocities1=velocities1,
        velocities2=velocities2,
        mass=particle_mass,
        ke_total=ke_arr_total,
        momentum=mom_arr,
        radii=np.array([p.radius for p in particles]),
        masses=np.array([p.mass for p in particles]),
        T1_initial=np.array([t1]),
        T2_initial=np.array([t2]),
        temp1=temp1_arr,
        temp2=temp2_arr,
        pressures=pressure_arr,
        box_size=np.array([box_size]),
        collision_counts=collision_counts,
        time_step=np.array([dt]),
        initial_pos1=initial_pos1,
        initial_pos2=initial_pos2,
    )

    update_status(f"Simulation complete. Data saved to {filename}")
    thermalPlots.main(filename)
    update_status("Idle")


if __name__ == "__main__":
    thermalisation_simulation(
        box_size=20.0,
        particle_radius=0.3,
        particle_mass=1.67e-27,
        t1=300.0,
        t2=600.0,
        dt=0.001,
        steps=20000,
        num_particles=100,
    )