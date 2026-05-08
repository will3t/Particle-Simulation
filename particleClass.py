"""
Particle class for the gas particle simulation.

Represents a single hard-sphere particle with mass, radius,
position, and velocity. Provides kinetic energy, momentum,
and Euler-step movement.
"""

import numpy as np


class Particle:
    """A hard-sphere particle in 3D space.

    Attributes
    ----------
    mass : float
        Mass of the particle (kg).
    radius : float
        Radius of the particle (m).
    position : np.ndarray
        3D position vector (m).
    velocity : np.ndarray
        3D velocity vector (m/s).
    """

    def __init__(self, mass, radius, position, velocity):
        """Initialise the particle with physical properties."""
        self.mass = mass
        self.radius = radius
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)

    def kinetic_energy(self):
        """Return the kinetic energy of the particle (J)."""
        return 0.5 * self.mass * np.dot(self.velocity, self.velocity)

    def momentum(self):
        """Return the momentum vector of the particle (kg·m/s)."""
        return self.mass * self.velocity

    def move(self, dt):
        """Advance the particle position by one Euler step.

        Parameters
        ----------
        dt : float
            Timestep (s).
        """
        self.position = self.position + self.velocity * dt