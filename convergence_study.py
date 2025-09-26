import numpy as np
import matplotlib.pyplot as plt

class ConvergenceStudy:
    """
    Performs convergence analysis for FEM solutions
    """

    def __init__(self, fem_solver, problem):
        """
        Initialize convergence study

        Args:
            fem_solver: FEMSolver instance
            problem: Problem definition with exact solution
        """
        self.solver = fem_solver
        self.problem = problem

    def run_study(self, element_counts):
        """
        Run convergence study for different mesh refinements

        Args:
            element_counts: List of total element counts to test
        """
        # Storage for results
        mesh_sizes = []
        l2_errors = []
        h1_errors = []

        print("--- CONVERGENCE STUDY ---")
        print("Elements\tMesh Size\tL2 Error\tH1 Error")
        print("-" * 50)

        # Test each mesh refinement
        for n_elem in element_counts:
            # Assume square mesh
            Nx = Ny = int(np.sqrt(n_elem))

            # Solve problem
            solution, errors, h, _, _ = self.solver.solve(Nx, Ny, self.problem)

            # Store results
            mesh_sizes.append(h)
            l2_errors.append(errors[0])
            h1_errors.append(errors[1])

            print(f"{n_elem:8d}\t{h:.6f}\t{errors[0]:.6e}\t{errors[1]:.6e}")

        # Calculate convergence rates
        rates = self._calculate_convergence_rates(mesh_sizes, l2_errors, h1_errors)

        print(f"\nConvergence Rates:")
        print(f"L2 Error: {rates[0]:.2f}")
        print(f"H1 Error: {rates[1]:.2f}")

        # Plot results
        self._plot_convergence(mesh_sizes, l2_errors, h1_errors, rates)

        return mesh_sizes, l2_errors, h1_errors, rates

    def _calculate_convergence_rates(self, mesh_sizes, l2_errors, h1_errors):
        """
        Calculate convergence rates using linear regression on log-log data
        """
        h_log = np.log10(mesh_sizes)
        l2_log = np.log10(l2_errors)
        h1_log = np.log10(h1_errors)

        # Linear regression: log(error) = slope * log(h) + intercept
        l2_rate = (l2_log[-1] - l2_log[0]) / (h_log[-1] - h_log[0])
        h1_rate = (h1_log[-1] - h1_log[0]) / (h_log[-1] - h_log[0])

        return [l2_rate, h1_rate]

    def _plot_convergence(self, mesh_sizes, l2_errors, h1_errors, rates):
        """
        Create convergence plots
        """
        plt.figure()

        # Log-log plot
        plt.loglog(mesh_sizes, l2_errors, linestyle='-', color='b', marker='*',
                  label='e0, Slope = ' + str(rates[0]))
        plt.loglog(mesh_sizes, h1_errors, linestyle='-', color='r', marker='*',
                  label='e1, Slope = ' + str(rates[1]))

        # Theoretical slopes for reference 
        h_ref = np.array(mesh_sizes)
        l2_theory = l2_errors[0] * (h_ref / mesh_sizes[0])**2
        h1_theory = h1_errors[0] * (h_ref / mesh_sizes[0])**1

        plt.loglog(h_ref, l2_theory, 'b--', alpha=0.5, label='h² (theoretical L2)')
        plt.loglog(h_ref, h1_theory, 'r--', alpha=0.5, label='h¹ (theoretical H1)')

        # Formatting 
        plt.title('Convergence Plot for 16, 64, 256, and 1025 Elements')
        plt.xlabel('Mesh Size, h')
        plt.ylabel('Error')
        plt.grid(which='both')
        plt.legend()
        plt.show()

        return plt.gcf()