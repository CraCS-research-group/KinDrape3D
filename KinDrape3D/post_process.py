"""
post_process.py

This module provides post-processing utilities for kinematic preforming 
analyses.

Authors: Peter Hede Broberg, Christian Krogh, Bastian Schäfer, Jan Paul Wank, 
         Luise Kärger, Brian Lau Verndal Bak, Esben Lindgaard
"""
import numpy as np
import meshio
import matplotlib.tri as mtri
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

def compute_e22_and_perp_strain(P, d):
    """
    Compute (1) E22 strain (transverse to fibre) and (2) perpendicular strain
    for each 4-node cell.

    Node order:
      node 1 = P[i][0], node 2 = P[i][1], node 3 = P[i][2], node 4 = P[i][3]

    Fibre direction edges:
      1->2 and 4->3

    Perpendicular strain:
      Average distance to BOTH fibre lines for symmetry.
    """
    def v(x):
        return np.asarray(x, dtype=float).reshape(3)

    def dist(a, b):
        return np.linalg.norm(v(b) - v(a))

    def point_line_distance(p, a, b):
        pa = v(p) - v(a)
        ba = v(b) - v(a)
        return np.linalg.norm(np.cross(pa, ba)) / np.linalg.norm(ba)

    n = len(P)
    e22 = np.zeros((n, 1), dtype=float)
    e_perp = np.zeros((n, 1), dtype=float)

    for i, cell in enumerate(P):
        n1, n2, n3, n4 = cell

        # E22: average of transverse edge strains based on distances 
        # (1-4) and (3-2)
        L14 = dist(n1, n4)
        L32 = dist(n3, n2)
        e22[i, 0] = 0.5 * ((L14 - d) / d + (L32 - d) / d)

        # Perpendicular: symmetric average distance to BOTH fibre lines 
        # (1-2) and (4-3)
        h4_to_12 = point_line_distance(n4, n1, n2)
        h3_to_12 = point_line_distance(n3, n1, n2)
        h1_to_43 = point_line_distance(n1, n4, n3)
        h2_to_43 = point_line_distance(n2, n4, n3)

        h_avg = 0.25 * (h4_to_12 + h3_to_12 + h1_to_43 + h2_to_43)
        e_perp[i, 0] = (h_avg - d) / d

    return e22, e_perp

def classify_drape_cells(P, tool):
    """Identify fabric cells with centres inside the original mould."""
    
    # Read original mould geometry
    mesh = meshio.read(tool['file_name'])
    xy = mesh.points[:, :2].copy()

    # Apply same centring as in tool_definition
    if tool['centre']:
        xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2

    # Original mould triangulation
    triangles = mesh.cells_dict['triangle']
    triangulation = mtri.Triangulation(
        xy[:, 0], xy[:, 1], triangles=triangles
    )

    # Fabric cell centres
    centres = np.asarray(P).mean(axis=1)

    # Check whether centres belong to an original mould triangle
    cell_mask = triangulation.get_trifinder()(
        centres[:, 0], centres[:, 1]
    ) != -1

    return cell_mask

def check_mould_coverage(P, tool):
    """Check whether all original mould vertices are covered by fabric."""

    # Read original mould vertices
    mesh = meshio.read(tool['file_name'])
    vertex_ids = np.unique(mesh.cells_dict['triangle'])
    xy = mesh.points[vertex_ids, :2].copy()

    # Apply same centring as in tool_definition
    if tool['centre']:
        xy -= (mesh.points[:, :2].max(axis=0)
               + mesh.points[:, :2].min(axis=0)) / 2

    # Convert fabric cells into triangles
    P = np.asarray(P)
    fabric_xy, inverse = np.unique(
        P[:, :, :2].reshape(-1, 2),
        axis=0, return_inverse=True
    )

    ids = inverse.reshape(-1, 4)
    triangles = np.vstack((
        ids[:, [0, 1, 2]],
        ids[:, [0, 2, 3]]
    ))

    # Check if each mould vertex is covered
    triangulation = mtri.Triangulation(
        fabric_xy[:, 0], fabric_xy[:, 1], triangles
    )

    covered = triangulation.get_trifinder()(
        xy[:, 0], xy[:, 1]
    ) != -1

    return np.all(covered), covered

def extract_flat_contours(tool_cell_mask, cell_inside_mask_1d, grid_sup, d_eff, 
                          mesh):
    """Extract the outer (cutting) contour of selected fabric cells."""
    print("Grid spans:", (np.array(grid_sup) - 1) * d_eff)
    print("Fabric L, W:", mesh['L'], mesh['W'])
    
    rows, cols = np.asarray(grid_sup, dtype=int) - 1

    if cell_inside_mask_1d is None:
        tool_mask = np.asarray(tool_cell_mask, dtype=bool)
    else:
        tool_mask = np.zeros(rows * cols, dtype=bool)
        tool_mask[cell_inside_mask_1d] = tool_cell_mask

    mask = tool_mask.reshape(rows, cols, order='F')

    if not mask.any():
        return []

    # Find exposed cell edges
    edges = []

    for i, j in np.argwhere(mask):
        if i == 0 or not mask[i - 1, j]:
            edges.append(((i, j), (i, j + 1)))
        if j == cols - 1 or not mask[i, j + 1]:
            edges.append(((i, j + 1), (i + 1, j + 1)))
        if i == rows - 1 or not mask[i + 1, j]:
            edges.append(((i + 1, j + 1), (i + 1, j)))
        if j == 0 or not mask[i, j - 1]:
            edges.append(((i + 1, j), (i, j)))

    # Connect edges into closed contours
    links = {}
    for a, b in edges:
        links.setdefault(a, []).append(b)

    contours = []

    while links:
        start = next(iter(links))
        path = [start]
        point, previous = start, None

        while True:
            candidates = links[point]

            if previous is None or len(candidates) == 1:
                index = 0
            else:
                # Choose left turn at corner contacts
                dx = point[1] - previous[1]
                dy = point[0] - previous[0]
                index = np.argmax([
                    dx * (q[0] - point[0])
                    - dy * (q[1] - point[1])
                    for q in candidates
                ])

            next_point = candidates.pop(index)
            if not candidates:
                del links[point]

            previous, point = point, next_point
            path.append(point)

            if point == start:
                break

        contours.append(np.asarray(path, dtype=float))

    # Select largest outer contour
    def area(c):
        return abs(np.sum(
            c[:-1, 1] * c[1:, 0]
            - c[1:, 1] * c[:-1, 0]
        ))

    contour = max(contours, key=area)

    # Transform superset coordinates to fabric coordinates
    alpha = np.deg2rad(mesh['orientation'])
    c, s = np.cos(alpha), np.sin(alpha)
    R = np.array([[c, -s], [s, c]])

    sup_centre = np.array([rows, cols]) * d_eff / 2
    fabric_centre = np.array([mesh['L'], mesh['W']]) / 2
    """
    contour = (
        (contour * d_eff - sup_centre) @ R
        + fabric_centre
    )
    """
    delta = (contour * d_eff - sup_centre) @ R
    delta[:, 0] *= -1

    contour = delta + fabric_centre
    return [contour]
