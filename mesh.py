# Mesh Generation and Management

import numpy as np

class MeshGenerator:
    """Handles mesh creation for rectangular domains"""

    @staticmethod
    def create_coordinates(Nx, Ny, domain_x=[0, 2], domain_y=[0, 1]):
        """
        Create node coordinates for rectangular mesh

        Args:
            Nx, Ny: Number of elements in x, y directions
            domain_x, domain_y: Domain bounds [min, max]

        Returns:
            coord: Array of node coordinates (n_nodes x 2)
        """
        n_nodes = (Nx + 1) * (Ny + 1)
        coord = np.zeros((n_nodes, 2))

        x_min, x_max = domain_x
        y_min, y_max = domain_y

        for j in range(Ny + 1):
            for i in range(Nx + 1):
                node_id = j * (Nx + 1) + i
                del_x = (x_max - x_min) / Nx
                del_y = (y_max - y_min) / Ny
                coord[node_id][0] = x_min + del_x * i
                coord[node_id][1] = y_min + del_y * j

        return coord

    @staticmethod
    def create_connectivity(Nx, Ny):
        """
        Create element connectivity for QUAD4 elements

        Args:
            Nx, Ny: Number of elements in x, y directions

        Returns:
            conn: Element connectivity array (n_elements x 4)
        """
        n_el = Nx * Ny
        conn = np.zeros((n_el, 4), dtype=int)

        for j in range(Ny):
            for i in range(Nx):
                elem_id = j * Nx + i
                # Node ordering: bottom-left, bottom-right, top-right, top-left
                conn[elem_id][0] = j * (Nx + 1) + i
                conn[elem_id][1] = j * (Nx + 1) + i + 1
                conn[elem_id][2] = (j + 1) * (Nx + 1) + i + 1
                conn[elem_id][3] = (j + 1) * (Nx + 1) + i

        return conn

    @staticmethod
    def create_equation_ids(Nx, Ny):
        """
        Create equation ID array for Dirichlet boundary conditions
        Boundary nodes get ID = 0 (constrained), interior nodes get sequential IDs

        Args:
            Nx, Ny: Number of elements in x, y directions

        Returns:
            id_array: Equation ID for each node
        """
        n_nodes = (Nx + 1) * (Ny + 1)
        id_array = np.zeros(n_nodes, dtype=int)
        equation_counter = 0

        for j in range(Ny + 1):
            for i in range(Nx + 1):
                node_id = j * (Nx + 1) + i
                # Check if on boundary
                if j == 0 or i == 0 or j == Ny or i == Nx:
                    id_array[node_id] = 0  # Boundary node (constrained)
                else:
                    id_array[node_id] = equation_counter + 1  # Interior node
                    equation_counter += 1

        return id_array