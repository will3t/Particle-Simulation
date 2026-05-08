# Gas Particle Simulation — PHYS389

**Author:** William Thompson
**Module:** PHYS389 Computer Modelling, Lancaster University

A 3D hard-sphere gas simulation implementing kinetic-molecular theory.
Particles evolve under elastic collisions with results compared against
analytical predictions for pressure, temperature, RMS speed, and collision
rate. Includes a two-temperature thermalisation mode.

---

## How to Run

Launch the GUI (recommended):

```bash
python ui.py
```

Run a simulation directly from the command line:

```bash
python main.py
```

Run the full test suite:

```bash
python -m unittest test_physics -v
```

Run physical validation plots:

```bash
python validation.py
```

Run standalone benchmarks:

```bash
python benchmarks.py
```

---

## Files

### `particleClass.py`
Defines the `Particle` class. Each particle stores mass, radius, position (3D),
and velocity (3D). Methods: `kinetic_energy()`, `momentum()`, `move(dt)`.

### `boxClass.py`
Defines the `Box` class representing the cubic simulation volume. Handles
elastic wall reflections and particle-particle collision detection and
resolution via three algorithms:

| Method | Complexity | Approach |
|---|---|---|
| `particles_collide_count_simple` | O(N²) | Brute force |
| `particles_collide_count_cell` | O(N) | Cell-list |
| `particles_collide_count_kd` | O(N log N) | KD-tree |

`resolve_collision()` applies impulse-based elastic collision physics shared
by all three algorithms.

### `main.py`
Top-level simulation functions:
- `run_simulation()` — single-temperature gas simulation
- `thermalisation_simulation()` — two-group thermalisation run

Initialises particles from a Maxwell-Boltzmann distribution, runs the
time-stepping loop, and saves results to a parameter-encoded `.npz` file.
Reloads cached data automatically if the file already exists.

### `dataPlots.py`
Plotting module for the single-temperature simulation. Produces:
- 3D animated particle trajectories
- Animated speed distribution vs Maxwell-Boltzmann
- 2×3 physics summary (KE, c_rms, temperature, pressure, momentum ratio,
  collision rate) vs kinetic theory
- Quantitative results summary popup

### `thermalPlots.py`
Plotting module for the thermalisation simulation. Produces:
- 3D animated trajectories with initial/final position scatter
- Group temperature convergence to (T1 + T2) / 2
- 2×3 physics summary vs kinetic theory
- Final speed distributions vs Maxwell-Boltzmann at T_eq
- Quantitative results summary popup

### `validation.py`
Three standalone physical validation tests:
- `single_particle_wall_validation` — momentum magnitude stays constant
- `energy_conservation_validation` — total KE flat over time
- `interpenetration_validation` — particle separation always ≥ 2r

### `test_physics.py`
`unittest` suite with 21 tests across three classes:
- `TestParticle` — unit tests: move, KE, wall and particle collisions
- `TestIntegration` — MB distribution, pressure, algorithm equivalence
- `TestPhysicalBenchmarks` — pressure, temperature, KE drift, c_rms,
  and collision rate vs kinetic theory

### `benchmarks.py`
Four standalone benchmark functions:
- `benchmark_algorithm_scaling` — runtime vs N, confirms O complexity
- `benchmark_dt_sensitivity` — KE drift vs timestep size
- `benchmark_collision_rate_vs_temp` — simulated Z vs kinetic theory
- `benchmark_pressure_vs_density` — simulated P vs ideal gas law PV=NkT

### `ui.py`
Tkinter graphical interface. Left panel: simulation parameters and run
controls. Right panel: unit tests, validation plots, benchmark plots,
and a scrollable results output window.

---

## Dependencies

```bash
pip install -r requirements.txt
```

`numpy`, `scipy`, `matplotlib` — `tkinter` is included in the Python
standard library.

---

## Data Files

Results are saved as `.npz` files with all simulation parameters encoded
in the filename. Re-running an identical configuration loads the cached
file directly. These are not included in the submission — they are
regenerated automatically on first run.