import numpy as np

class PoissonProblem:
    """
    Defines the Poisson equation: -∇²u = f(x,y)
    with homogeneous Dirichlet boundary conditions (u = 0 on boundaries)
    """

    def __init__(self):
        self.domain_x = [0, 2]  # x-domain: [0, 2]
        self.domain_y = [0, 1]  # y-domain: [0, 1]

    def forcing_function(self, x, y):
        """
        Right-hand side of PDE: f(x,y)
        For verification: f(x,y) = 2π²sin(πx)sin(πy)
        """
        return 2 * np.pi ** 2 * np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- VERIFICATION FUNCTIONS (remove for real problems) ---
    def exact_solution(self, x, y):
        """
        Exact analytical solution (for verification only)
        u(x,y) = sin(πx)sin(πy)
        """
        return np.sin(np.pi * x) * np.sin(np.pi * y)

    def exact_gradient(self, x, y):
        """
        Exact gradient of solution (for verification only)
        ∇u = [π cos(πx)sin(πy), π cos(πy)sin(πx)]
        """
        du_vect = np.zeros(2)
        du_vect[0] = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
        du_vect[1] = np.pi * np.cos(np.pi * y) * np.sin(np.pi * x)
        return du_vect