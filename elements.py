import numpy as np

class QUAD4Element:
    """
    4-node bilinear quadrilateral element (QUAD4)
    Uses bilinear shape functions and Gaussian quadrature
    """

    def __init__(self):
        # Local node coordinates in parent element
        self.xi_coords = [-1, 1, 1, -1]
        self.eta_coords = [-1, -1, 1, 1]

    def shape_function(self, node, xi, eta):
        """
        Bilinear shape function for node 'node'
        """
        xi_n = self.xi_coords[node]
        eta_n = self.eta_coords[node]
        return 0.25 * (1 + xi_n * xi) * (1 + eta_n * eta)

    def shape_gradient_xi(self, node, eta):
        """
        Derivative of shape function w.r.t. xi
        """
        xi_n = self.xi_coords[node]
        eta_n = self.eta_coords[node]
        return xi_n * 0.25 * (1 + eta_n * eta)

    def shape_gradient_eta(self, node, xi):
        """
        Derivative of shape function w.r.t. eta
        """
        xi_n = self.xi_coords[node]
        eta_n = self.eta_coords[node]
        return eta_n * 0.25 * (1 + xi_n * xi)

    def jacobian_matrix(self, xi, eta, element_coords):
        """
        Compute Jacobian matrix for coordinate transformation

        Args:
            xi, eta: Local coordinates
            element_coords: Physical coordinates of element nodes

        Returns:
            J: 2x2 Jacobian matrix
        """
        x_coords = [coord[0] for coord in element_coords]
        y_coords = [coord[1] for coord in element_coords]

        # Compute derivatives of physical coordinates
        dx_dxi = sum(self.shape_gradient_xi(i, eta) * x_coords[i] for i in range(4))
        dx_deta = sum(self.shape_gradient_eta(i, xi) * x_coords[i] for i in range(4))
        dy_dxi = sum(self.shape_gradient_xi(i, eta) * y_coords[i] for i in range(4))
        dy_deta = sum(self.shape_gradient_eta(i, xi) * y_coords[i] for i in range(4))

        J = np.array([[dx_dxi, dx_deta],
                      [dy_dxi, dy_deta]])
        return J

    def physical_coordinates(self, xi, eta, element_coords):
        """
        Map from local to physical coordinates
        """
        x = sum(self.shape_function(i, xi, eta) * element_coords[i][0] for i in range(4))
        y = sum(self.shape_function(i, xi, eta) * element_coords[i][1] for i in range(4))
        return x, y


class GaussianQuadrature:
    """
    Gaussian quadrature rules for numerical integration
    """

    @staticmethod
    def get_points_weights(order):
        """
        Get Gaussian quadrature points and weights

        Args:
            order: Quadrature order (1, 2, or 3)

        Returns:
            points, weights: Quadrature points and weights
        """
        if order == 1:
            points = [0.0]
            weights = [2.0]
        elif order == 2:
            points = [-1/np.sqrt(3), 1/np.sqrt(3)]
            weights = [1.0, 1.0]
        elif order == 3:
            points = [-np.sqrt(3/5), 0.0, np.sqrt(3/5)]
            weights = [5/9, 8/9, 5/9]
        else:
            raise ValueError(f"Quadrature order {order} not supported")

        return points, weights