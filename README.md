# 2D FEM Solver

A 2D Finite Element Method solver specifically to solve the Poisson equation with homogeneous boundary conditons on rectangular domain.

## Features

- **Generates mesh**: By defining input parameters, this code takes care of the rectangular mesh generation
- **QUAD4 Elements**: Uses 4-node bilinear quadrilateral elements
- **Gaussian Quadrature**: Let's you switch between 1st, 2nd, or 3rd order integration
- **Error Analysis**: L2 and H1 error calculation for verification
- **Convergence Study**: Automatic mesh refinement analysis

## Quick Start

1. **Edit inputs in `main.py`**:
   ```python
   Nx = 3              # Elements in x-direction
   Ny = 2              # Elements in y-direction
   quadrature_order = 2 # Quadrature order
   ```

2. **Run the solver**:
   ```bash
   python main.py
   ```

3. **Enable convergence study**:
   ```python
   convergence = ConvergenceStudy(solver, problem)
   convergence.run_study([16, 64, 256, 1024])
   ```

## For Real Problems

To solve a new PDE with the same structure:

1. **Modify `problem_setup.py`**:
   - Change `forcing_function(x, y)` to your source term
   - Adjust domain size in `domain_x` and `domain_y`
   - Remove verification functions (`exact_solution`, `exact_gradient`)

2. **Run with your inputs** in `main.py`

**Note**: This code is specifically designed for the Poisson equation (-∇²u = f) with homogeneous Dirichlet boundary conditions (u = 0 on all boundaries). Changing the differential operator or boundary conditions requires some future code modifications.

The solution vector `d` contains the nodal values of your unknown field.

## Current Test Problem

Solves: `-∇²u = 2π²sin(πx)sin(πy)` on domain [0,2] × [0,1]
With: `u = 0` on all boundaries
Exact solution: `u = sin(πx)sin(πy)` (for verification)

## Test Problem Results

![Mesh Example](images/mesh-example.png)

![3D Solution Example](images/3d-solution-example.png)

![Comparison Example](images/comparison-example.png)

![Convergence Example](images/convergence-example.png)