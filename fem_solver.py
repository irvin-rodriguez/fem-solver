# Main FEM Solver Class

import numpy as np
from mesh import MeshGenerator
from elements import QUAD4Element, GaussianQuadrature

class FEMSolver:
    """
    2D Finite Element Method Solver for Poisson equation
    """

    def __init__(self, quadrature_order=2):
        """
        Initialize FEM solver

        Args:
            quadrature_order: Order of Gaussian quadrature (1, 2, or 3)
        """
        self.quad_order = quadrature_order
        self.quad_points, self.quad_weights = GaussianQuadrature.get_points_weights(quadrature_order)
        self.element = QUAD4Element()

    def solve(self, Nx, Ny, problem):
        """
        Solve the FEM problem

        Args:
            Nx, Ny: Number of elements in x, y directions
            problem: Problem definition (contains forcing function, etc.)

        Returns:
            solution: Solution vector d
            errors: [L2_error, H1_error] if exact solution available
            mesh_size: Characteristic mesh size h
        """
        # Assemble system
        K, F, eq_ids, coordinates, connectivity = self._assemble_system(Nx, Ny, problem)

        # Solve system
        solution = self._solve_system(K, F, eq_ids)

        # Calculate mesh size
        mesh_size = np.sqrt((problem.domain_x[1] - problem.domain_x[0]) / Nx *
                           (problem.domain_y[1] - problem.domain_y[0]) / Ny)

        # Calculate errors (if exact solution is available)
        errors = [0.0, 0.0]  # Default for real problems
        if hasattr(problem, 'exact_solution'):
            errors = self._calculate_errors(coordinates, connectivity, solution, problem)

        return solution, errors, mesh_size, coordinates, connectivity

    def _assemble_system(self, Nx, Ny, problem):
        """
        Assemble global stiffness matrix and force vector
        """
        # Generate mesh
        coordinates = MeshGenerator.create_coordinates(Nx, Ny, problem.domain_x, problem.domain_y)
        connectivity = MeshGenerator.create_connectivity(Nx, Ny)
        eq_ids = MeshGenerator.create_equation_ids(Nx, Ny)

        # Initialize global matrices
        n_equations = int(np.max(eq_ids))
        K_global = np.zeros((n_equations, n_equations))
        F_global = np.zeros((n_equations, 1))

        # Loop over elements
        for elem_id in range(len(connectivity)):
            # Get element coordinates
            elem_coords = []
            for node in connectivity[elem_id]:
                elem_coords.append(coordinates[node].tolist())

            # Assemble element matrices
            k_elem = self._assemble_element_stiffness(elem_coords)
            f_elem = self._assemble_element_force(elem_coords, problem)

            # Add to global system
            self._add_to_global(k_elem, f_elem, connectivity[elem_id], eq_ids, K_global, F_global)

        return K_global, F_global, eq_ids, coordinates, connectivity

    def _assemble_element_stiffness(self, elem_coords):
        """
        Assemble element stiffness matrix
        """
        k_elem = np.zeros((4, 4))

        for i, xi in enumerate(self.quad_points):
            for j, eta in enumerate(self.quad_points):
                # Compute Jacobian
                J = self.element.jacobian_matrix(xi, eta, elem_coords)
                det_J = np.linalg.det(J)
                J_inv = np.linalg.inv(J)

                # Integration weight
                weight = self.quad_weights[i] * self.quad_weights[j] * det_J

                # Loop over shape functions
                for a in range(4):
                    for b in range(4):
                        # Shape function gradients in local coordinates
                        dNa_dxi = self.element.shape_gradient_xi(a, eta)
                        dNa_deta = self.element.shape_gradient_eta(a, xi)
                        dNb_dxi = self.element.shape_gradient_xi(b, eta)
                        dNb_deta = self.element.shape_gradient_eta(b, xi)

                        # Transform to physical coordinates
                        grad_Na = J_inv @ np.array([dNa_dxi, dNa_deta])
                        grad_Nb = J_inv @ np.array([dNb_dxi, dNb_deta])

                        # Add to stiffness matrix
                        k_elem[a, b] += np.dot(grad_Na, grad_Nb) * weight

        return k_elem

    def _assemble_element_force(self, elem_coords, problem):
        """
        Assemble element force vector
        """
        f_elem = np.zeros((4, 1))

        for i, xi in enumerate(self.quad_points):
            for j, eta in enumerate(self.quad_points):
                # Compute Jacobian
                J = self.element.jacobian_matrix(xi, eta, elem_coords)
                det_J = np.linalg.det(J)

                # Physical coordinates
                x, y = self.element.physical_coordinates(xi, eta, elem_coords)

                # Integration weight
                weight = self.quad_weights[i] * self.quad_weights[j] * det_J

                # Forcing function value
                f_val = problem.forcing_function(x, y)

                # Loop over shape functions
                for a in range(4):
                    Na = self.element.shape_function(a, xi, eta)
                    f_elem[a] += Na * f_val * weight

        return f_elem

    def _add_to_global(self, k_elem, f_elem, elem_nodes, eq_ids, K_global, F_global):
        """
        Add element contributions to global system
        """
        for a in range(4):
            node_a = elem_nodes[a]
            eq_a = eq_ids[node_a]
            if eq_a == 0:  # Boundary node
                continue

            for b in range(4):
                node_b = elem_nodes[b]
                eq_b = eq_ids[node_b]
                if eq_b == 0:  # Boundary node
                    continue

                K_global[eq_a-1, eq_b-1] += k_elem[a, b]

            F_global[eq_a-1] += f_elem[a]

    def _solve_system(self, K, F, eq_ids):
        """
        Solve the linear system and reconstruct full solution vector
        """
        # Solve reduced system
        d_reduced = np.linalg.solve(K, F)

        # Reconstruct full solution (including boundary conditions)
        d_full = np.zeros(len(eq_ids))
        reduced_index = 0

        for node in range(len(eq_ids)):
            if eq_ids[node] > 0:  # Interior node
                d_full[node] = float(d_reduced[reduced_index])
                reduced_index += 1
            # Boundary nodes remain zero (Dirichlet BC)

        return d_full.tolist()

    def _calculate_errors(self, coordinates, connectivity, solution, problem):
        """
        Calculate L2 and H1 errors (for verification problems)
        """
        e0_global = 0.0  # L2 error
        e1_global = 0.0  # H1 error

        for elem_id in range(len(connectivity)):
            # Get element data
            elem_coords = []
            elem_solution = []
            for node in connectivity[elem_id]:
                elem_coords.append(coordinates[node].tolist())
                elem_solution.append(solution[node])

            # Integrate over element
            for i, xi in enumerate(self.quad_points):
                for j, eta in enumerate(self.quad_points):
                    # Jacobian and weight
                    J = self.element.jacobian_matrix(xi, eta, elem_coords)
                    det_J = np.linalg.det(J)
                    weight = self.quad_weights[i] * self.quad_weights[j] * det_J

                    # Physical coordinates
                    x, y = self.element.physical_coordinates(xi, eta, elem_coords)

                    # Exact solution and gradient
                    u_exact = problem.exact_solution(x, y)
                    du_exact = problem.exact_gradient(x, y)

                    # FEM solution
                    u_fem = sum(self.element.shape_function(k, xi, eta) * elem_solution[k] for k in range(4))

                    # FEM gradient
                    J_inv = np.linalg.inv(J)
                    du_fem = np.zeros(2)
                    for k in range(4):
                        dN_local = np.array([self.element.shape_gradient_xi(k, eta),
                                           self.element.shape_gradient_eta(k, xi)])
                        dN_global = J_inv @ dN_local
                        du_fem += elem_solution[k] * dN_global

                    # Error contributions
                    e0_global += (u_exact - u_fem)**2 * weight
                    e1_global += np.dot(du_exact - du_fem, du_exact - du_fem) * weight

        return [np.sqrt(e0_global), np.sqrt(e1_global)]