"""
Box class for the particle simulation.

Handles wall collisions, particle-particle collision detection
(simple O(N²), cell-list O(N), and KD-tree O(N log N)), and
collision resolution with a configurable restitution coefficient.
"""

import numpy as np
from scipy.spatial import KDTree


class Box:
    """Axis-aligned cubic simulation box.

    Manages wall reflections and particle-particle collisions
    for all particles contained within its boundaries.
    """

    def __init__(self, x_min, x_max, y_min, y_max, z_min, z_max):
        """Initialise the box with axis-aligned boundary coordinates."""
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max

    def collide(self, particle):
        """Apply wall collision to a single particle.

        Used by validation and unit tests. For bulk simulation use
        _vectorised_collide() in main.py.

        Returns the momentum transfer dp for pressure calculation.
        """
        r = particle.radius
        pos = particle.position
        vel = particle.velocity
        dp = 0.0

        # X walls
        if pos[0] - r < self.x_min:
            pos[0] = self.x_min + r
            dp += 2 * particle.mass * abs(vel[0])
            vel[0] = -vel[0]
        elif pos[0] + r > self.x_max:
            pos[0] = self.x_max - r
            dp += 2 * particle.mass * abs(vel[0])
            vel[0] = -vel[0]

        # Y walls
        if pos[1] - r < self.y_min:
            pos[1] = self.y_min + r
            dp += 2 * particle.mass * abs(vel[1])
            vel[1] = -vel[1]
        elif pos[1] + r > self.y_max:
            pos[1] = self.y_max - r
            dp += 2 * particle.mass * abs(vel[1])
            vel[1] = -vel[1]

        # Z walls
        if pos[2] - r < self.z_min:
            pos[2] = self.z_min + r
            dp += 2 * particle.mass * abs(vel[2])
            vel[2] = -vel[2]
        elif pos[2] + r > self.z_max:
            pos[2] = self.z_max - r
            dp += 2 * particle.mass * abs(vel[2])
            vel[2] = -vel[2]

        return dp

    def particles_collide_count_simple(self, particles, restitution=1.0):
        """Detect and resolve collisions using an O(N²) brute-force check.

        Checks every unique particle pair for overlap and resolves
        any collision found. Returns the number of collisions resolved.
        """
        count = 0
        n = len(particles)

        for i in range(n):
            for j in range(i + 1, n):
                if self.resolve_collision(
                    particles[i], particles[j], restitution
                ):
                    count += 1
        return count

    def build_cell_list(self, particles, cell_size):
        """Divide the box into a grid and assign particles to cells.

        Each cell has side length cell_size. Returns a dictionary
        mapping each cell index tuple to a list of particle indices
        in that cell.
        """
        cell_list = {}

        for i, p in enumerate(particles):
            # Determine cell indices by flooring position / cell_size
            ix = int(p.position[0] / cell_size)
            iy = int(p.position[1] / cell_size)
            iz = int(p.position[2] / cell_size)
            cell_key = (ix, iy, iz)

            if cell_key not in cell_list:
                cell_list[cell_key] = []
            cell_list[cell_key].append(i)

        return cell_list

    def particles_collide_count_cell(self, particles, restitution=1.0):
        """Detect and resolve collisions using an O(N) cell-list method.

        Only checks particles in the same cell and the 26 neighbouring
        cells. Returns the number of collisions resolved.
        """
        cell_size = 2 * particles[0].radius
        cell_list = self.build_cell_list(particles, cell_size)

        count = 0

        for (ix, iy, iz), cell_particles in cell_list.items():
            # Loop over the cell itself and all 26 neighbours
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    for dz in [-1, 0, 1]:
                        neighbour_key = (
                            ix + dx, iy + dy, iz + dz
                        )
                        if neighbour_key not in cell_list:
                            continue

                        neighbour_particles = cell_list[neighbour_key]

                        for i in cell_particles:
                            for j in neighbour_particles:
                                # Skip self-comparison and duplicate pairs
                                if i >= j:
                                    continue
                                if self.resolve_collision(
                                    particles[i],
                                    particles[j],
                                    restitution,
                                ):
                                    count += 1
        return count

    def particles_collide_count_kd(self, particles, restitution=1.0):
        """Detect and resolve collisions using an O(N log N) KD-tree.

        Queries all pairs within the collision distance and resolves
        each. Returns the number of collisions resolved.
        """
        positions = np.array([p.position for p in particles])
        tree = KDTree(positions)
        pairs = tree.query_pairs(r=2.0 * particles[0].radius)

        count = 0
        for i, j in pairs:
            if self.resolve_collision(particles[i], particles[j], restitution):
                count += 1
        return count

    def resolve_collision(self, p1, p2, restitution=1.0):
        """Resolve a collision between two particles if they overlap.

        Corrects positions to remove overlap, then applies a velocity
        impulse if the particles are approaching. Returns True if a
        collision was resolved, False otherwise.
        """
        r12 = p2.position - p1.position
        dist = np.linalg.norm(r12)
        min_dist = p1.radius + p2.radius

        if dist > min_dist:
            return False

        if dist < 1e-10:
            n = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            n = r12 / dist

        # Correct positions to remove overlap
        overlap = min_dist - dist
        m1, m2 = p1.mass, p2.mass
        total_mass = m1 + m2
        p1.position -= n * overlap * (m2 / total_mass)
        p2.position += n * overlap * (m1 / total_mass)

        # Apply velocity impulse only if particles are approaching
        v_rel = p2.velocity - p1.velocity
        v_rel_n = np.dot(v_rel, n)

        if v_rel_n < 0.0:
            impulse = (
                -(1.0 + restitution) * v_rel_n
                / (1.0 / m1 + 1.0 / m2)
            )
            p1.velocity -= (impulse / m1) * n
            p2.velocity += (impulse / m2) * n

        return True