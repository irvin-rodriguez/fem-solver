# Irvin Rodriguez
# 2D FEM Solver - Main Interface

from fem_solver import FEMSolver
from problem_setup import PoissonProblem
from convergence_study import ConvergenceStudy
from visualization import FEMVisualizer

def main():
    """
    INPUTS
    """

    # MESH PARAMETERS
    Nx = 10              # Number of elements in x-direction
    Ny = 10              # Number of elements in y-direction

    # QUADRATURE ORDER
    quadrature_order = 2    # Order of Gaussian quadrature (1, 2, or 3)

    # PROBLEM TYPE
    problem = PoissonProblem()  # Define your PDE and boundary conditions here

    # VISUALIZATION OPTIONS
    show_mesh = True           # Plot the finite element mesh
    show_solution = True       # Plot solution contours
    show_3d = False           # Plot 3D surface (can be slow for large meshes)
    show_comparison = True     # Compare FEM vs exact solution

    """
    SOLVER
    """

    # Initialize FEM solver and visualizer
    solver = FEMSolver(quadrature_order)
    visualizer = FEMVisualizer()

    # Run single solve
    solution, errors, mesh_size, coordinates, connectivity = solver.solve(Nx, Ny, problem)

    # Print results
    print(f"L2 Error (e0): {errors[0]:.6f}")
    print(f"H1 Error (e1): {errors[1]:.6f}")
    print(f"Mesh size (h): {mesh_size:.6f}")
    print(f"Solution vector d:\n{solution}")

    # VISUALIZATION
    visualizer.plot_mesh(coordinates, connectivity)
    visualizer.plot_solution_contour(coordinates, connectivity, solution)
    visualizer.plot_solution_3d(coordinates, connectivity, solution)

    if hasattr(problem, 'exact_solution'):
        # Calculate exact solution at nodes
        exact_solution = []
        for coord in coordinates:
            exact_solution.append(problem.exact_solution(coord[0], coord[1]))

        visualizer.plot_exact_vs_fem(coordinates, connectivity, solution, exact_solution)

    # Run convergence study
    convergence = ConvergenceStudy(solver, problem)
    convergence.run_study([16, 64, 256, 1024])

if __name__ == "__main__":
    main()