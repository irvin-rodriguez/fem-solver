# Visualization Module for FEM Results

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.tri import Triangulation
from mpl_toolkits.mplot3d import Axes3D

class FEMVisualizer:
    """
    Visualization tools for FEM meshes and solutions
    """

    def __init__(self):
        pass

    def plot_mesh(self, coordinates, connectivity, title="FEM Mesh", show_nodes=True, show_elements=True):
        """
        Plot the finite element mesh

        Args:
            coordinates: Node coordinates array
            connectivity: Element connectivity array
            title: Plot title
            show_nodes: Whether to show node numbers
            show_elements: Whether to show element numbers
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot elements
        for elem_id, elem_nodes in enumerate(connectivity):
            # Get element coordinates (close the loop for plotting)
            elem_coords = []
            for node_id in elem_nodes:
                elem_coords.append(coordinates[node_id])
            elem_coords.append(coordinates[elem_nodes[0]])  # Close the loop

            x_coords = [coord[0] for coord in elem_coords]
            y_coords = [coord[1] for coord in elem_coords]

            # Plot element edges
            ax.plot(x_coords, y_coords, 'b-', linewidth=1)

            # Show element numbers
            if show_elements:
                # Element centroid
                center_x = np.mean([coordinates[node][0] for node in elem_nodes])
                center_y = np.mean([coordinates[node][1] for node in elem_nodes])
                ax.text(center_x, center_y, str(elem_id), ha='center', va='center',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='lightblue', alpha=0.7))

        # Plot nodes
        x_nodes = [coord[0] for coord in coordinates]
        y_nodes = [coord[1] for coord in coordinates]
        ax.plot(x_nodes, y_nodes, 'ro', markersize=6)

        # Show node numbers
        if show_nodes:
            for node_id, (x, y) in enumerate(coordinates):
                ax.text(x, y, str(node_id), ha='center', va='bottom', fontsize=8,
                       bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.8))

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        plt.tight_layout()
        plt.show()

        return fig

    def plot_solution_contour(self, coordinates, connectivity, solution, title="FEM Solution", levels=20):
        """
        Plot solution as filled contours

        Args:
            coordinates: Node coordinates array
            connectivity: Element connectivity array
            solution: Solution values at nodes
            title: Plot title
            levels: Number of contour levels
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create triangulation for contour plotting
        # Convert quads to triangles
        triangles = []
        for quad in connectivity:
            # Split each quad into two triangles
            triangles.append([quad[0], quad[1], quad[2]])  # Triangle 1
            triangles.append([quad[0], quad[2], quad[3]])  # Triangle 2

        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]

        tri = Triangulation(x_coords, y_coords, triangles)

        # Create filled contour plot
        contour = ax.tricontourf(tri, solution, levels=levels, cmap='viridis')
        contour_lines = ax.tricontour(tri, solution, levels=levels, colors='black', alpha=0.3, linewidths=0.5)

        # Add colorbar
        cbar = plt.colorbar(contour, ax=ax)
        cbar.set_label('Solution Value')

        # Add contour labels
        ax.clabel(contour_lines, inline=True, fontsize=8, fmt='%.3f')

        # Plot mesh edges
        self._plot_mesh_edges(ax, coordinates, connectivity, alpha=0.3)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(title)
        ax.set_aspect('equal')
        plt.tight_layout()
        plt.show()

        return fig

    def plot_solution_3d(self, coordinates, connectivity, solution, title="FEM Solution (3D)"):
        """
        Plot solution as 3D surface

        Args:
            coordinates: Node coordinates array
            connectivity: Element connectivity array
            solution: Solution values at nodes
            title: Plot title
        """
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Create triangulation for 3D plotting
        triangles = []
        for quad in connectivity:
            triangles.append([quad[0], quad[1], quad[2]])
            triangles.append([quad[0], quad[2], quad[3]])

        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]

        tri = Triangulation(x_coords, y_coords, triangles)

        # Create 3D surface plot
        surface = ax.plot_trisurf(tri, solution, cmap='viridis', alpha=0.8, shade=True)

        # Add colorbar
        cbar = plt.colorbar(surface, ax=ax, shrink=0.5, aspect=20)
        cbar.set_label('Solution Value')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Solution')
        ax.set_title(title)
        plt.tight_layout()
        plt.show()

        return fig

    def plot_exact_vs_fem(self, coordinates, connectivity, fem_solution, exact_solution, title="FEM vs Exact Solution"):
        """
        Compare FEM solution with exact solution

        Args:
            coordinates: Node coordinates array
            connectivity: Element connectivity array
            fem_solution: FEM solution values at nodes
            exact_solution: Exact solution values at nodes
            title: Plot title
        """
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

        # Create triangulation
        triangles = []
        for quad in connectivity:
            triangles.append([quad[0], quad[1], quad[2]])
            triangles.append([quad[0], quad[2], quad[3]])

        x_coords = [coord[0] for coord in coordinates]
        y_coords = [coord[1] for coord in coordinates]
        tri = Triangulation(x_coords, y_coords, triangles)

        # Plot FEM solution
        contour1 = ax1.tricontourf(tri, fem_solution, levels=20, cmap='viridis')
        ax1.tricontour(tri, fem_solution, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        self._plot_mesh_edges(ax1, coordinates, connectivity, alpha=0.3)
        ax1.set_title('FEM Solution')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_aspect('equal')
        plt.colorbar(contour1, ax=ax1)

        # Plot exact solution
        contour2 = ax2.tricontourf(tri, exact_solution, levels=20, cmap='viridis')
        ax2.tricontour(tri, exact_solution, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        self._plot_mesh_edges(ax2, coordinates, connectivity, alpha=0.3)
        ax2.set_title('Exact Solution')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_aspect('equal')
        plt.colorbar(contour2, ax=ax2)

        # Plot error
        error = np.array(exact_solution) - np.array(fem_solution)
        contour3 = ax3.tricontourf(tri, error, levels=20, cmap='RdBu')
        ax3.tricontour(tri, error, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        self._plot_mesh_edges(ax3, coordinates, connectivity, alpha=0.3)
        ax3.set_title('Error (Exact - FEM)')
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_aspect('equal')
        plt.colorbar(contour3, ax=ax3)

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()

        return fig

    def _plot_mesh_edges(self, ax, coordinates, connectivity, alpha=0.5, color='black', linewidth=0.5):
        """
        Helper function to plot mesh edges on existing axes
        """
        for elem_nodes in connectivity:
            # Get element coordinates (close the loop)
            elem_coords = []
            for node_id in elem_nodes:
                elem_coords.append(coordinates[node_id])
            elem_coords.append(coordinates[elem_nodes[0]])  # Close the loop

            x_coords = [coord[0] for coord in elem_coords]
            y_coords = [coord[1] for coord in elem_coords]

            ax.plot(x_coords, y_coords, color=color, alpha=alpha, linewidth=linewidth)