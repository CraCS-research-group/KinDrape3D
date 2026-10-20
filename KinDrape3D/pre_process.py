"""
pre_process.py

Module for pre-processing tool geometries and setting up surfaces
used in kinematic draping simulations.

Includes:
- Parametric surface generation (ramp, hemisphere)
- Point cloud interpolation


Authors: Peter Hede Broberg, Christian Krogh, Bastian Schäfer, Jan Paul Wank, 
         Luise Kärger, Brian Lau Verndal Bak, Esben Lindgaard
"""
import numpy as np
from scipy.interpolate import CloughTocher2DInterpolator as CT2DInt
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, cKDTree
import warnings
import meshio

# -------------------------------------------------------------------------
# Functions for fabric and draping initializations
# -------------------------------------------------------------------------

def setup_grid_and_initials(mesh, initial_conditions):
    """
    Prepare grid, discretisation, start data, and (optional) trimming masks.

    Parameters
    ----------
    mesh : dict
        Mesh definition.
    initial_conditions : dict
        Initial condition definition.

    Returns
    -------
    setup : dict
        Dictionary with stable keys:
        - "Grid" : array-like
        - "d" : float
        - "OrgNode" : array-like
        - "Org" : array-like
        - "Ang" : float
        - "masks" : dict with keys
            - "node_outside_mask" : array-like or None
            - "cell_inside_mask_1d" : array-like or None
    """
    # --- Define variables ---------------------------------------------------
    L = mesh["L"]
    W = mesh["W"]
    d_in = mesh["d"]
    orientation = mesh["orientation"]

    start_xy = initial_conditions["drape_start_mould_xy"]
    start_us = initial_conditions["drape_start_fabric_us"]
    Ang = initial_conditions["ang"]

    # --- Orientation-aware setup ------------------------------------------
    if orientation != 0: # If the fabric is oriented
        Grid, d, OrgNode, Org, Ang = preprocess_superset(
            L, W, d_in, orientation,
            start_xy,   # (x_m, y_m)
            start_us,   # (U, V) from fabric lower-left
            Ang,        # intended lay direction on mould
            margin_cells=0,
        )

        node_outside_mask, cell_inside_mask_1d = (
            compute_superset_masks(Grid, d, orientation, L, W, OrgNode, Org,
                require_all_nodes=True, )
        )
        
        
    else:  # If the fabric is not oriented other than 0
        Grid, d = fabric_size_to_grid(
            L, W, d_in, dimensions_driving=False
        )
        OrgNode, Org = startpoints_to_initials(
            start_xy, start_us, d, Grid, Ang, L, W
        )
        node_outside_mask = None
        cell_inside_mask_1d = None

    return {
        "Grid": Grid,
        "d": d,
        "OrgNode": OrgNode,
        "Org": Org,      # mould XY coordinates
        "Ang": Ang,
        "masks": {
            "node_outside_mask": node_outside_mask,
            "cell_inside_mask_1d": cell_inside_mask_1d,
        },
    }

def startpoints_to_initials(drape_start_mould_xy, drape_start_fabric_us, d,
                            grid, Ang, L=None, W=None):
    """Initialise the unrotated fabric in the solver's row/column frame.

    Physical coordinates: u increases transversely, s along the UD fibres.
    Solver row i increases towards decreasing u; column j increases with s.
    The returned Org is the global XY location of node OrgNode.
    """
    rows, cols = map(int, grid)
    if d <= 0 or rows < 2 or cols < 2:
        raise ValueError("Invalid grid or cell spacing.")

    span = (np.array([rows, cols]) - 1) * d
    L = span[0] if L is None else L
    W = span[1] if W is None else W
    u, s = map(float, drape_start_fabric_us)
    if not (0 <= u <= L and 0 <= s <= W):
        raise ValueError("The starting point must lie within the fabric.")

    # Fabric coordinates -> solver grid coordinates, at alpha = 0.
    start_sup = span / 2 + np.array([L / 2 - u, s - W / 2])
    org_node = np.clip(np.floor(start_sup / d).astype(int),
                       [0, 0], np.array([rows, cols]) - 2)
    offset = start_sup - org_node * d

    if np.any((offset / d < 0.25) | (offset / d > 0.75)):
        warnings.warn("Start point is close to a grid cell edge. The geodesic "
                      "lines should be compute in cell centre for best "
                      "performance. To alleviate this, change d.")

    theta = np.deg2rad(Ang)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    org = np.asarray(drape_start_mould_xy, dtype=float) - R @ offset

    return org_node.tolist(), org

def fabric_size_to_grid(L, W, d, dimensions_driving=False):
    """
    Convert fabric dimensions and discretization spacing to solver grid size.

    Parameters
    ----------
    L : float
        Fabric length along the transverse (u) direction.
    W : float
        Fabric width along the UD fibre (s) direction.
    d : float
        Desired cell spacing.
    dimensions_driving : bool, optional
        If False (default): 
            d is fixed, grid size is rounded to nearest whole number of cells.
        If True: 
            The fabric dimensions L and W are fixed, d may be adjusted slightly
            so the fabric length (and approximately width) is exactly satisfie

    Returns
    -------
    grid : list of int
        [rows, cols] = number of grid nodes (transverse u, UD fibre s).
    d_eff : float
        Effective discretization distance actually used.
    """

    # --- Basic checks
    if d <= 0:
        raise ValueError("Discretization distance d must be positive.")
    if L <= 0 or W <= 0:
        raise ValueError("Fabric dimensions L and W must be positive.")

    if not dimensions_driving:
        # d is fixed; adjust grid to nearest integer
        rows = int(round(L / d)) + 1
        cols = int(round(W / d)) + 1
        d_eff = d

    else:
        # L and W are fixed; adjust d slightly to make them fit exactly
        rows = int(round(L / d)) + 1
        cols = int(round(W / d)) + 1
        d_eff_L = L / (rows - 1)
        d_eff_W = W / (cols - 1)
        # Pick the smaller to ensure the entire fabric fits or use mean
        d_eff = min(d_eff_L, d_eff_W)

    return [rows, cols], d_eff

def compute_superset_masks(grid_sup, d_eff, alpha_deg, L, W, org_node, org,
                           require_all_nodes=True):
    """Mask original fabric nodes/cells within the computational superset.

    The solver indices are [row, col], with rows in decreasing physical u.
    Flattened cells follow F-order: CellNo = row + col * (rows - 1).
    org_node and org are retained for backward compatibility, but are unused.
    """
    rows, cols = map(int, grid_sup)
    r, v = np.meshgrid(np.arange(rows) * d_eff,
                       np.arange(cols) * d_eff, indexing='ij')
    r -= (rows - 1) * d_eff / 2
    v -= (cols - 1) * d_eff / 2

    a = np.deg2rad(alpha_deg)
    c, s = np.cos(a), np.sin(a)

    # Inverse of C + R(alpha) @ [L/2-u, s-W/2].
    u = L / 2 - c * r - s * v
    fibre_s = W / 2 - s * r + c * v
    tol = 1e-12 * max(L, W, 1.0)
    inside = ((u >= -tol) & (u <= L + tol)
              & (fibre_s >= -tol) & (fibre_s <= W + tol))

    corners = (inside[:-1, :-1], inside[1:, :-1],
               inside[1:, 1:], inside[:-1, 1:])
    if require_all_nodes:
        cell_inside = np.logical_and.reduce(corners)
    else:
        cell_inside = np.logical_or.reduce(corners)

    return ~inside, cell_inside.ravel(order='F')

def preprocess_superset(
    L, W, d, alpha_deg,
    drape_start_mould_xy,      # (x_m, y_m)
    drape_start_fabric_us,     # (u, s) from fabric lower-left
    theta_deg,                 # intended lay direction on mould
    margin_cells=2,
    dimensions_driving=False,
    theta_is_fabric_u=True
):
    """
    Build a superset grid for a fabric rotated by alpha_deg (rotation about 
    fabric CENTER).
    Returns solver-ready: grid_sup, d_eff, org_node, org, ang_sup.
    Row indices increase towards decreasing physical u; columns increase with s.
    """

    if d <= 0: raise ValueError("d must be positive.")
    if L <= 0 or W <= 0: raise ValueError("L and W must be positive.")
    U, S = map(float, drape_start_fabric_us)
    if not (0 <= U <= L and 0 <= S <= W):
        raise ValueError("The starting point must lie within the fabric.")
    x_m, y_m = map(float, drape_start_mould_xy)

    # Node counts for the unrotated fabric (used for d_eff if dimensions drive)
    rows0 = int(round(L / d)) + 1
    cols0 = int(round(W / d)) + 1
    if rows0 < 2 or cols0 < 2:
        raise ValueError("Grid must have at least 2 nodes per direction.")
    
    min_spacing = min(L / (rows0 - 1), W / (cols0 - 1))
    d_eff = min_spacing if dimensions_driving else float(d)

    # Axis-aligned bbox of the rotated rectangle (rotation about center)
    a = np.deg2rad(alpha_deg)
    theta_rad = np.deg2rad(theta_deg)
    c, s = np.cos(a), np.sin(a)
    Lsup = abs(L * c) + abs(W * s)   # extent along X/rows
    Wsup = abs(L * s) + abs(W * c)   # extent along Y/cols

    rows_sup = int(np.ceil(Lsup / d_eff)) + 1 + 2 * margin_cells
    cols_sup = int(np.ceil(Wsup / d_eff)) + 1 + 2 * margin_cells
    rows_sup = max(rows_sup, 2)
    cols_sup = max(cols_sup, 2)
    grid_sup = [rows_sup, cols_sup]

    # --- Fabric->superset mapping (rotation about center) ---
    # Center of the superset "usable area" after margin
    sup_L = (rows_sup - 1) * d_eff   # total length span in superset
    sup_W = (cols_sup - 1) * d_eff
    C = np.array([0.5*sup_L, 0.5*sup_W]) # Center of the set

    # Rotation matrix
    R = np.array([[ c, -s],
                  [ s,  c]])

    # Map a fabric point (U,V) (measured from lower-left) to superset (û, v̂):
    # 1) shift to fabric center, 2) rotate, 3) shift to superset center C
    def us_to_hat(US):
        us_centered = np.asarray(US) - np.array([L/2, W/2])
        us_centered[0] *= -1  # Solver rows run opposite to physical u
        return C + R @ us_centered

    # Superset coordinates of the *continuous* fabric start point
    uhat, shat = us_to_hat([U, S])

    # Lower-left node (cell origin) that contains (û, v̂)
    i0 = int(np.floor(uhat / d_eff))      # along Length (rows)
    j0 = int(np.floor(shat / d_eff))      # along Width  (cols)
    i0 = max(0, min(i0, rows_sup - 2))
    j0 = max(0, min(j0, cols_sup - 2))
    org_node = [i0, j0]

    # Solver origin so that org + (û, v̂) == drape_start_mould_xy
    uhat_node = i0 * d_eff
    shat_node = j0 * d_eff
    
    translation_x = (uhat - uhat_node)
    translation_y = (shat - shat_node) 
    
    offset = np.abs(np.array([translation_x, translation_y])) / d_eff

    if np.any((offset < 0.25) | (offset > 0.75)):
        warnings.warn(
            "The start point is close to the cell edges. The geodesic lines"
            " should be computed near the cell centre. To "
            "alleviate this, change the discretization d."
            )
    
    if theta_is_fabric_u:
        c, s = np.cos(theta_rad-a), np.sin(theta_rad-a)
    else: 
        c, s = np.cos(theta_rad), np.sin(theta_rad)
    R = np.array([[ c, -s],
                  [ s,  c]])
    
    org = np.array([x_m, y_m]) - R @ np.array([
        translation_x, translation_y
    ])


    # Initial drape direction
    drape_dir = float(theta_deg) - float(alpha_deg)
    ang_sup = drape_dir if theta_is_fabric_u else float(theta_deg)

    return grid_sup, d_eff, org_node, org, ang_sup


def _point_in_poly(x, y, poly_xy): # May be vectorized for performance
    """Point-in-polygon test. poly_xy must be closed or will be closed here."""
    poly = np.asarray(poly_xy, dtype=float)
    if not np.allclose(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[0]])
    inside = False
    for k in range(len(poly) - 1):
        x1, y1 = poly[k]
        x2, y2 = poly[k + 1]
        # Check edge intersection with horizontal ray
        if ((y1 <= y < y2) or (y2 <= y < y1)):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-16)
            if x <= x_int + 1e-16:
                inside = not inside
        # On-edge check (tolerance)
        denom = (x2 - x1)**2 + (y2 - y1)**2
        if denom > 0:
            t = ((x - x1)*(x2 - x1) + (y - y1)*(y2 - y1)) / denom
            if 0.0 <= t <= 1.0:
                xp = x1 + t*(x2 - x1); yp = y1 + t*(y2 - y1)
                if abs(x - xp) <= 1e-12 and abs(y - yp) <= 1e-12:
                    return True
    return inside


# -------------------------------------------------------------------------
# Functions for tool initializations
# -------------------------------------------------------------------------

def tool_definition(tool, mesh_dic, initial_conditions):
    """
    Constructs a surface interpolator F(x, y) and corresponding mesh grid 
    (X, Y, Z) from a tool definition dictionary.

    Parameters
    ----------
    tool: dict
        Tool definition

    Returns
    -------
    (F, X, Y, Z) : tuple
        F is an interpolator and X, Y, Z are mesh grids.
    """
    if tool['tool_type'] == 'ramp':
        X = tool['x_tool']
        Y = tool['y_tool']
        Z = ramp_geometry(X, tool['tool_parameters'])
        F = CT2DInt((X.ravel(), Y.ravel()), Z.ravel(), fill_value=np.min(Z))

    elif tool['tool_type'] == 'hemisphere':
        tool_parameters = tool['tool_parameters']
        The = tool['x_tool']
        Phi = tool['y_tool']
        # Spherical to Cartesian conversion
        X = tool_parameters['radius'] * np.cos(The) * np.sin(Phi)
        Y = tool_parameters['radius'] * np.sin(The) * np.sin(Phi)
        Z = tool_parameters['radius'] * np.cos(Phi)
        F = CT2DInt((X.ravel(), Y.ravel()), Z.ravel(), fill_value=np.min(Z))
        
    elif tool['tool_type'] == 'hemisphere_fillet':
        X = tool['x_tool']
        Y = tool['y_tool']
        Z = z_mould_hemisphere_fillet(X, Y, tool['tool_parameters']['R'], 
                                      tool['tool_parameters']['r_f'])
        F = make_mould_F(R= tool['tool_parameters']['R'], 
                         rf= tool['tool_parameters']['r_f'])

    elif tool['tool_type'] == 'point_cloud':
        if tool['file_name'].endswith(".msh"):
            mesh = meshio.read(tool['file_name'])
            data = mesh.points 
        elif tool['file_name'].endswith(".XYZ"):
            data = np.loadtxt(tool['file_name']) * 1e-3
        else:
            raise ValueError(
                "Only .msh and .XYZ files supported for point cloud."
                )

        if data.shape[1] != 3:
            raise ValueError("Each line must contain exactly three values:",
                             "X Y Z")

        # Assign to X, Y, and Z
        X, Y, Z = data[:, 0], data[:, 1], data[:, 2] 

        if tool['centre']:
            X -= (np.max(X) + np.min(X)) / 2
            Y -= (np.max(Y) + np.min(Y)) / 2
            
        if tool['extend_surface']:
            # Generate extended point cloud
            width = estimate_extension_width(X, Y, mesh_dic, 
                                             initial_conditions)
            X_ext, Y_ext, Z_ext = extend_point_cloud(
                X, Y, Z, width=width, n_layers=None
            )
            
            # Smooth only the virtual heights
            Z_ext = smooth_virtual_heights(
                X_ext, Y_ext, Z_ext, n_original=len(Z)
            )
            
            #X_ext, Y_ext, Z_ext = X, Y, Z
            F = CT2DInt((X_ext.ravel(), Y_ext.ravel()), Z_ext.ravel(), 
                        fill_value=np.nan)
        else: # Legacy method only kept to satisfy testing
            X_ext, Y_ext, Z_ext = make_meshgrid_from_unordered(X, Y, Z)
            F = CT2DInt((X_ext.ravel(), Y_ext.ravel()), Z_ext.ravel(), 
                        fill_value=np.min(Z))
            
        

    elif tool['tool_type'] == 'double_curved':
        X = tool['x_tool']
        Y = tool['y_tool']
        F = lambda x,y: 1.004*x + 1.089*y - 3.667*x**2 -4.4*x*y - 3.75*y**2 + \
            3.086*x**3 + 8.889*x**2*y + 4.321*y**3; 
        Z = F(X,Y)


    return F, X, Y, Z

def make_mould_F(R, rf):
    def F(x, y):
        return z_mould_hemisphere_fillet(x, y, R, rf)
    return F

def z_mould_hemisphere_fillet(x, y, R, rf):
    """
    Convex hemisphere with a circular fillet down to a flat flange (z=0).

    Parameters
    ----------
    x, y : float or ndarray
        Cartesian coordinates.
    R : float
        Hemisphere radius (R > 0).
    rf : float
        Fillet radius (0 < rf < R is a sensible range).

    Returns
    -------
    z : float or ndarray
        Height of the mould surface at (x, y).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = np.sqrt(x * x + y * y)

    # Join height from external tangency of the two circles in (r,z)
    z_join = (R * rf) / (R + rf)
    r_join = np.sqrt(R * R - z_join * z_join)

    # Fillet circle centre (r_c, z_c) = (r_c, rf)
    r_c = np.sqrt((R + rf) * (R + rf) - rf * rf)

    z = np.zeros_like(r)

    # Sphere region
    m_sphere = r <= r_join
    z[m_sphere] = np.sqrt(R * R - r[m_sphere] * r[m_sphere])

    # Fillet region (upper half of the fillet circle, which hit z=0 at r = r_c)
    m_fillet = (r > r_join) & (r <= r_c)
    dr = r[m_fillet] - r_c
    z[m_fillet] = rf - np.sqrt(np.maximum(0.0, rf * rf - dr * dr))

    # Flange region stays at z = 0
    return float(z) if z.shape == () else z

def ramp_geometry(x, tool_parameters):
    """
    Computes ramp geometry surface height Z based on x-coordinate and geometry 
    parameters.

    Args:
        x (ndarray): x-coordinates of the mesh grid.
        tool_parameters (dict): Dictionary with keys 'l_flanges', 'h_ramp',
                                'l_ramp', 'r_transition'.

    Returns:
        ndarray: z-values corresponding to the ramp surface.
    """
    
    # Unpack parameters
    l_flanges = tool_parameters['l_flanges']
    h_ramp = tool_parameters['h_ramp']
    l_ramp = tool_parameters['l_ramp']
    r_transition = tool_parameters['r_transition']

    x = np.asarray(x)
    original_shape = x.shape
    x_flat = x.ravel()

    theta_ramp = np.arctan(h_ramp / l_ramp)
    z0 = 0  # Initial flat section height

    # Define transition segment boundaries
    x1 = l_flanges - np.tan(theta_ramp / 2) * r_transition
    x2 = x1 + np.sin(theta_ramp) * r_transition
    x3 = l_flanges + l_ramp - ((np.sin(theta_ramp) - np.tan(theta_ramp / 2)) 
                               * r_transition)
    x4 = x3 + np.sin(theta_ramp) * r_transition

    a = -h_ramp / l_ramp  # Linear ramp slope
    b = z0 - a * l_flanges
    z3 = a * x3 + b

    # Allocate z-values and fill per region
    z_flat = np.full_like(x_flat, np.nan, dtype=np.float64)

    mask1 = x_flat < x1
    z_flat[mask1] = z0

    mask2 = (x_flat >= x1) & (x_flat < x2)
    theta = np.arcsin((x_flat[mask2] - x1) / r_transition)
    z_flat[mask2] = z0 - (1 - np.cos(theta)) * r_transition

    mask3 = (x_flat >= x2) & (x_flat < x3)
    z_flat[mask3] = a * x_flat[mask3] + b

    mask4 = (x_flat >= x3) & (x_flat < x4)
    theta = np.arcsin((x4 - x_flat[mask4]) / r_transition)
    z_flat[mask4] = z3 - ((1 - np.cos(theta_ramp)) - (1 - np.cos(theta))
                          ) * r_transition

    mask5 = x_flat >= x4
    z_flat[mask5] = z0 - h_ramp

    return z_flat.reshape(original_shape) 

def make_meshgrid_from_unordered(X,Y,Z):
    """
    Converts unordered 1D point cloud arrays (X, Y, Z) into regular mesh grids.

    Args:
        X, Y, Z (ndarray): Flattened point cloud data.

    Returns:
        tuple: (grid_x, grid_y, grid_z) regular grid for surface interpolation.
    """
    # Define grid resolution
    grid_x, grid_y = np.meshgrid(
        np.linspace(np.min(X), np.max(X), 100),
        np.linspace(np.min(Y), np.max(Y), 100)
    )
    
    # Interpolate Z values onto the grid
    grid_z = griddata(
        points=(X, Y),
        values=Z,
        xi=(grid_x, grid_y),
        method='linear', # 'cubic' or 'nearest' also available
        fill_value=np.min(Z)
    )

    return grid_x, grid_y, grid_z

def extend_point_cloud(X, Y, Z, width, spacing=None, n_layers=None):
    """Extend a point cloud using local tangent-plane extrapolation."""

    xyz = np.column_stack((X, Y, Z))
    xy = xyz[:, :2]
    
    # Original boundary, ordered counter-clockwise
    boundary = xy[ConvexHull(xy).vertices]
    
    
    # Estimate point spacing if not specified

    if spacing is None:
        edges = np.roll(boundary, -1, axis=0) - boundary
        spacing = np.median(np.linalg.norm(edges, axis=1))

    if width <= 0 or spacing <= 0:
        raise ValueError("width and spacing must be positive.")

    tree = cKDTree(xy)
    bases = []
    offsets = []
    #distances = np.linspace(width / 3, width, 3)
    if n_layers is None:
        n_layers = max(1, int(np.ceil(width / spacing)))
    distances = np.linspace(width / n_layers, width, n_layers)

    # Generate three layers of points outside each boundary edge
    for p1, p2 in zip(boundary, np.roll(boundary, -1, axis=0)):
        edge = p2 - p1
        length = np.linalg.norm(edge)
        normal = np.array([edge[1], -edge[0]]) / length

        n = max(2, int(np.ceil(length / spacing)) + 1)
        t = np.linspace(0, 1, n)
        base = p1 + t[:, None] * edge

        for distance in distances:
            bases.append(base)
            offsets.append(np.tile(distance * normal, (n, 1)))

    # Add points along the outward directions at the corners
    for i, point in enumerate(boundary):
        e1 = point - boundary[i - 1]
        e2 = boundary[(i + 1) % len(boundary)] - point
    
        n1 = np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)
        n2 = np.array([e2[1], -e2[0]]) / np.linalg.norm(e2)
    
        a1 = np.arctan2(n1[1], n1[0])
        a2 = np.arctan2(n2[1], n2[0])
        angle = (a2 - a1) % (2 * np.pi)
    
        for distance in distances:
            n = max(2, int(np.ceil(distance * angle / spacing)) + 1)
            theta = a1 + np.linspace(0, angle, n)[1:-1]
    
            if len(theta):
                bases.append(np.tile(point, (len(theta), 1)))
                offsets.append(distance * np.column_stack((
                    np.cos(theta), np.sin(theta)
                )))

    bases = np.vstack(bases)
    offsets = np.vstack(offsets)
    xy_new = bases + offsets
    
    # Identify unique boundary locations
    unique_bases, inverse = np.unique(
        bases, axis=0, return_inverse=True
    )
    
    # Heights from the original mould interpolation
    F_original = CT2DInt(xy, Z)
    z_base = F_original(unique_bases)
    
    # Calculate tangent gradients once per boundary location
    neighbours = tree.query(
        unique_bases, k=min(10, len(xy))
    )[1]
    
    gradients = np.empty((len(unique_bases), 2))
    
    for i, ids in enumerate(neighbours):
        A = np.column_stack((
            np.ones(len(ids)),
            xy[ids] - unique_bases[i]
        ))
        gradients[i] = np.linalg.lstsq(
            A, Z[ids], rcond=None
        )[0][1:]
    
    # Extrapolate all virtual points
    z_new = z_base[inverse] + np.sum(
        gradients[inverse] * offsets, axis=1
    )

    # Combine original and additional points
    xyz_ext = np.vstack((xyz, np.column_stack((xy_new, z_new))))

    return xyz_ext[:, 0], xyz_ext[:, 1], xyz_ext[:, 2]

def smooth_virtual_heights(X, Y, Z, n_original,
                           neighbours=24, iterations=4,
                           relaxation=0.6):
    """Smooth virtual point heights while preserving original points."""

    xy = np.column_stack((X, Y))
    z = np.asarray(Z, dtype=float).copy()

    # Find nearest neighbours of each virtual point
    tree = cKDTree(xy)
    ids = tree.query(
        xy[n_original:],
        k=min(neighbours, len(z))
    )[1]

    ids = np.atleast_2d(ids)
    
    # Distance from virtual points to original mould points
    original_tree = cKDTree(xy[:n_original])
    
    spacing = np.median(
        original_tree.query(xy[:n_original], k=2)[0][:, 1]
    )
    distance = original_tree.query(xy[n_original:])[0]
    
    # Gradually increase smoothing away from the original mould
    weight = np.clip((distance - 1.5 * spacing) / (2 * spacing), 0, 1)


    # Iterative local plane smoothing
    for _ in range(iterations):
        z_new = z.copy()

        for i, neighbours_ids in enumerate(ids, start=n_original):
            delta = xy[neighbours_ids] - xy[i]

            A = np.column_stack((
                np.ones(len(neighbours_ids)),
                delta
            ))

            # Height predicted by the fitted local plane
            z_local = np.linalg.lstsq(
                A, z[neighbours_ids], rcond=None
            )[0][0]

            z_new[i] = (
                z[i] + relaxation * weight[i - n_original] * (z_local - z[i])
                )

        z = z_new

    return z

def estimate_extension_width(X, Y, mesh, initial_conditions,
                             margin_cells=0):
    """Estimate virtual extension width from the fabric superset."""

    L, W, d = mesh['L'], mesh['W'], mesh['d']
    alpha = np.deg2rad(mesh['orientation'])
    theta = np.deg2rad(
        initial_conditions['ang'] - mesh['orientation']
    )

    # Superset dimensions (same as preprocess_superset)
    c, s = np.cos(alpha), np.sin(alpha)
    Lsup = abs(L*c) + abs(W*s)
    Wsup = abs(L*s) + abs(W*c)

    size = np.ceil(np.array([Lsup, Wsup]) / d) * d
    size += 2 * margin_cells * d

    # Starting point in superset coordinates
    R_alpha = np.array([[c, -s], [s, c]])
    start_fabric = np.asarray(
        initial_conditions['drape_start_fabric_us']
    )
    start_offset = start_fabric - np.array([L, W]) / 2
    start_offset[0] *= -1  # Solver rows run opposite to physical u
    start_sup = size / 2 + R_alpha @ start_offset

    # Project superset corners onto mould XY coordinates
    corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * size

    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])

    corners = (
        np.asarray(initial_conditions['drape_start_mould_xy'])
        + (corners - start_sup) @ R.T
    )

    # Original mould convex hull
    xy = np.column_stack((X, Y))
    hull = ConvexHull(xy)
    boundary = xy[hull.vertices]
    edges = np.roll(boundary, -1, axis=0) - boundary

    # Maximum distance of superset corners outside mould
    width = 0.0

    for point in corners:
        if np.all(hull.equations[:, :2] @ point
                  + hull.equations[:, 2] <= 1e-10):
            continue

        t = np.clip(
            np.sum((point - boundary) * edges, axis=1)
            / np.sum(edges**2, axis=1), 0, 1
        )

        closest = boundary + t[:, None] * edges
        width = max(
            width, np.linalg.norm(point - closest, axis=1).min()
        )

    # Add numerical margin only if extension is necessary
    return width + 3*d if width > 0 else 0.0
