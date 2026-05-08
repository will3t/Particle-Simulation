"""
Graphical user interface for the gas particle simulation.

Left panel  : simulation parameters and run controls.
Right panel : unit tests (left column), validation and benchmark
              plots (right column), and a scrollable results window.
"""

import io
import unittest
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

import benchmarks as bench
import main as sim
import test_physics
import validation


class SimulationUI:
    """Main UI class managing the simulation and test panels."""

    def __init__(self, root):
        self.root = root
        self.root.title("Gas Particle Simulation")
        self.root.resizable(False, False)

        self.mode = tk.StringVar(value="KD Tree O(NlogN)")
        self.box_size = tk.DoubleVar(value=20.0)
        self.radius = tk.DoubleVar(value=0.3)
        self.dt = tk.DoubleVar(value=0.001)
        self.steps = tk.IntVar(value=2000)
        self.n_particles = tk.IntVar(value=100)
        self.temperature = tk.DoubleVar(value=300.0)
        self.t1 = tk.DoubleVar(value=300.0)
        self.t2 = tk.DoubleVar(value=600.0)
        self.mass = tk.DoubleVar(value=1.67e-27)

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)

        self._build_simulation_panel()
        self._build_tests_panel()
        self._on_mode_change()

    def update_status(self, message):
        """Update the status bar label at the bottom of the window."""
        try:
            self.status_label.config(text=f"Status: {message}")
            self.root.update_idletasks()
        except tk.TclError:
            pass

    # ── Left panel — simulation controls ─────────────────────────────

    def _build_simulation_panel(self):
        """Build the left simulation parameter and control panel."""
        frame = ttk.LabelFrame(
            self.root, text="Simulation", padding=15
        )
        frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        ttk.Label(
            frame, text="Mode", width=18, anchor="w"
        ).grid(row=0, column=0, pady=4, sticky="w")
        mode_menu = ttk.Combobox(
            frame,
            textvariable=self.mode,
            width=24,
            state="readonly",
            values=[
                "Simple O(N²)",
                "Cell List O(N)",
                "KD Tree O(NlogN)",
                "Thermalisation",
            ],
        )
        mode_menu.grid(row=0, column=1, columnspan=2, pady=4)
        mode_menu.bind("<<ComboboxSelected>>", self._on_mode_change)

        self.rec_label = ttk.Label(
            frame,
            text="Recommended N ≤ 5000",
            foreground="grey",
        )
        self.rec_label.grid(
            row=1, column=0, columnspan=3, pady=2, sticky="w"
        )

        # Standard simulation fields
        self.std_fields_frame = ttk.Frame(frame)
        self.std_fields_frame.grid(
            row=2, column=0, columnspan=3, sticky="ew"
        )
        std_fields = [
            ("Box Size", self.box_size, "m"),
            ("Radius", self.radius, "m"),
            ("Mass of Particles", self.mass, "kg"),
            ("Temperature", self.temperature, "K"),
            ("dt", self.dt, "s"),
            ("Steps", self.steps, ""),
            ("N Particles", self.n_particles, ""),
        ]
        for i, (label, var, unit) in enumerate(std_fields):
            ttk.Label(
                self.std_fields_frame,
                text=label,
                width=14,
                anchor="w",
            ).grid(row=i, column=0, pady=5, sticky="w")
            ttk.Entry(
                self.std_fields_frame, textvariable=var, width=14
            ).grid(row=i, column=1, padx=8)
            ttk.Label(
                self.std_fields_frame, text=unit, foreground="grey"
            ).grid(row=i, column=2, sticky="w")

        # Thermalisation fields
        self.therm_fields_frame = ttk.Frame(frame)
        self.therm_fields_frame.grid(
            row=2, column=0, columnspan=3, sticky="ew"
        )
        self.therm_fields_frame.grid_remove()
        therm_fields = [
            ("Box Size", self.box_size, "m"),
            ("Radius", self.radius, "m"),
            ("Mass of Particles", self.mass, "kg"),
            ("T1", self.t1, "K"),
            ("T2", self.t2, "K"),
            ("dt", self.dt, "s"),
            ("Steps", self.steps, ""),
            ("N Particles", self.n_particles, ""),
        ]
        for i, (label, var, unit) in enumerate(therm_fields):
            ttk.Label(
                self.therm_fields_frame,
                text=label,
                width=14,
                anchor="w",
            ).grid(row=i, column=0, pady=5, sticky="w")
            ttk.Entry(
                self.therm_fields_frame, textvariable=var, width=14
            ).grid(row=i, column=1, padx=8)
            ttk.Label(
                self.therm_fields_frame,
                text=unit,
                foreground="grey",
            ).grid(row=i, column=2, sticky="w")

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=3, column=0, columnspan=3, pady=10)
        ttk.Button(
            btn_frame,
            text="Run Simulation",
            command=self._run_simulation,
        ).pack(side="left", padx=6)
        ttk.Button(
            btn_frame, text="Reset", command=self._reset
        ).pack(side="left", padx=6)
        ttk.Button(
            btn_frame, text="Exit", command=self.root.destroy
        ).pack(side="left", padx=6)

        self.status_label = tk.Label(
            self.root, text="Status: Idle", anchor="w"
        )
        self.status_label.grid(
            row=20, column=0, columnspan=2, sticky="w", pady=5
        )

    def _on_mode_change(self, event=None):
        """Switch visible parameter fields and recommendation text."""
        mode = self.mode.get()
        if mode == "Simple O(N²)":
            self.rec_label.config(text="Recommended N ≤ 400")
            self.std_fields_frame.grid()
            self.therm_fields_frame.grid_remove()
        elif mode == "Cell List O(N)":
            self.rec_label.config(text="Recommended N ≤ 5000")
            self.std_fields_frame.grid()
            self.therm_fields_frame.grid_remove()
        elif mode == "KD Tree O(NlogN)":
            self.rec_label.config(text="Recommended N ≤ 20000")
            self.std_fields_frame.grid()
            self.therm_fields_frame.grid_remove()
        elif mode == "Thermalisation":
            self.rec_label.config(
                text="Recommended N ≤ 5000 "
                "(split equally between groups)"
            )
            self.std_fields_frame.grid_remove()
            self.therm_fields_frame.grid()

    def _run_simulation(self):
        """Validate inputs and dispatch to the selected simulation."""
        try:
            mode = self.mode.get()
            n_particles = self.n_particles.get()

            if mode == "Simple O(N²)" and n_particles > 400:
                messagebox.showerror(
                    "N too large",
                    "Simple simulation capped at N = 400.\n"
                    "Reduce N or switch to Cell List.",
                )
                return
            if (
                mode in ["Cell List O(N)", "Thermalisation"]
                and n_particles > 5000
            ):
                messagebox.showerror(
                    "N too large", "Cell list capped at N = 5000."
                )
                return
            if mode == "KD Tree O(NlogN)" and n_particles > 20000:
                messagebox.showerror(
                    "N too large", "KD Tree capped at N = 20000."
                )
                return

            if mode == "Thermalisation":
                sim.thermalisation_simulation(
                    box_size=self.box_size.get(),
                    particle_radius=self.radius.get(),
                    particle_mass=self.mass.get(),
                    t1=self.t1.get(),
                    t2=self.t2.get(),
                    dt=self.dt.get(),
                    steps=self.steps.get(),
                    num_particles=n_particles,
                    status_callback=self.update_status,
                )
            else:
                sim_type = {
                    "Simple O(N²)": "s",
                    "Cell List O(N)": "c",
                    "KD Tree O(NlogN)": "kd",
                }[mode]
                sim.run_simulation(
                    sim_type=sim_type,
                    box_size=self.box_size.get(),
                    particle_radius=self.radius.get(),
                    particle_mass=self.mass.get(),
                    gas_temp=self.temperature.get(),
                    dt=self.dt.get(),
                    steps=self.steps.get(),
                    num_particles=n_particles,
                    status_callback=self.update_status,
                )

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _reset(self):
        """Reset all simulation parameters to their defaults."""
        self.box_size.set(20.0)
        self.radius.set(0.3)
        self.mass.set(1.67e-27)
        self.temperature.set(300.0)
        self.t1.set(300.0)
        self.t2.set(600.0)
        self.dt.set(0.001)
        self.steps.set(2000)
        self.n_particles.set(100)
        self.mode.set("Cell List O(N)")
        self._on_mode_change()

    # ── Right panel — tests, validation, benchmarks ───────────────────

    def _build_tests_panel(self):
        """Build the right panel with two columns of buttons and output."""
        frame = ttk.LabelFrame(
            self.root, text="Tests & Validation", padding=15
        )
        frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        # Column 0 — Unit tests
        ttk.Label(
            frame, text="Unit Tests", font=("", 10, "bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))

        ttk.Button(
            frame,
            text="Run All Tests",
            width=26,
            command=self._run_all_tests,
        ).grid(row=1, column=0, sticky="ew", pady=2)

        unit_tests = [
            ("test_move", "test_move"),
            ("test_kinetic_energy", "test_kinetic_energy"),
            ("test_box_collision", "test_box_collision"),
            ("test_momentum_conserv.", "test_momentum_conservation"),
            ("test_kinetic_conserv.", "test_kinetic_conservation"),
            (
                "test_no_interpenetration",
                "test_no_interpenetration",
            ),
            ("test_move_3d", "test_move_3d"),
            ("test_wall_speed", "test_wall_conserves_speed"),
            (
                "test_head_on_swap",
                "test_equal_mass_head_on_velocity_swap",
            ),
            (
                "test_mb_mean_ke",
                "test_mb_mean_ke_matches_temperature",
            ),
            ("test_mb_rms_speed", "test_mb_rms_speed"),
            ("test_ke_conserved", "test_ke_conserved_over_short_run"),
            ("test_cell_vs_simple", "test_cell_list_matches_simple"),
            ("test_kd_vs_simple", "test_kd_tree_matches_simple"),
            ("test_pressure_law", "test_pressure_ideal_gas_law"),
            (
                "test_temperature_ke",
                "test_temperature_recovered_from_ke",
            ),
        ]
        for i, (label, method) in enumerate(unit_tests):
            ttk.Button(
                frame,
                text=label,
                width=26,
                command=lambda m=method: self._run_single_test(m),
            ).grid(row=i + 2, column=0, pady=1, sticky="w")

        # Column 1 — Validation plots
        ttk.Label(
            frame, text="Validation Plots", font=("", 10, "bold")
        ).grid(row=0, column=1, sticky="w", pady=(0, 4), padx=(10, 0))

        val_buttons = [
            (
                "Single Particle Wall",
                validation.single_particle_wall_validation,
            ),
            (
                "Energy Conservation",
                validation.energy_conservation_validation,
            ),
            (
                "Interpenetration",
                validation.interpenetration_validation,
            ),
        ]
        for i, (label, func) in enumerate(val_buttons):
            ttk.Button(
                frame, text=label, width=22, command=func
            ).grid(
                row=i + 1, column=1, pady=2,
                sticky="w", padx=(10, 0),
            )

        # Column 1 — Benchmarks
        ttk.Label(
            frame, text="Benchmarks", font=("", 10, "bold")
        ).grid(
            row=5, column=1, sticky="w", pady=(10, 4), padx=(10, 0)
        )

        bench_buttons = [
            ("Algorithm Scaling", bench.benchmark_algorithm_scaling),
            ("dt Sensitivity", bench.benchmark_dt_sensitivity),
            (
                "Collision Rate vs T",
                bench.benchmark_collision_rate_vs_temp,
            ),
            (
                "Pressure vs Density",
                bench.benchmark_pressure_vs_density,
            ),
        ]
        for i, (label, func) in enumerate(bench_buttons):
            ttk.Button(
                frame, text=label, width=22, command=func
            ).grid(
                row=i + 6, column=1, pady=2,
                sticky="w", padx=(10, 0),
            )

        # Results output — spans both columns
        ttk.Label(
            frame, text="Results", font=("", 10, "bold")
        ).grid(row=18, column=0, sticky="w", pady=(10, 4))

        self.results_box = scrolledtext.ScrolledText(
            frame,
            width=52,
            height=12,
            state="disabled",
            font=("Courier", 9),
        )
        self.results_box.grid(
            row=19, column=0, columnspan=2, pady=4
        )

        ttk.Button(
            frame,
            text="Clear Results",
            command=self._clear_results,
        ).grid(row=20, column=0, columnspan=2, pady=4)

    def _run_all_tests(self):
        """Run the full test suite and display results."""
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(test_physics)
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        runner.run(suite)
        self._write_results(stream.getvalue())

    def _run_single_test(self, method_name):
        """Run a single named test and display the result.

        Searches TestParticle, TestIntegration, and
        TestPhysicalBenchmarks so any test in the suite can be
        launched individually.
        """
        suite = unittest.TestSuite()
        for test_class in (
            test_physics.TestParticle,
            test_physics.TestIntegration,
            test_physics.TestPhysicalBenchmarks,
        ):
            if hasattr(test_class, method_name):
                suite.addTest(test_class(method_name))
                break
        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        runner.run(suite)
        self._write_results(stream.getvalue())

    def _write_results(self, text):
        """Append text to the results output box."""
        self.results_box.config(state="normal")
        self.results_box.insert(
            tk.END, text + "\n" + "-" * 40 + "\n"
        )
        self.results_box.see(tk.END)
        self.results_box.config(state="disabled")

    def _clear_results(self):
        """Clear the results output box."""
        self.results_box.config(state="normal")
        self.results_box.delete("1.0", tk.END)
        self.results_box.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    app = SimulationUI(root)
    root.mainloop()