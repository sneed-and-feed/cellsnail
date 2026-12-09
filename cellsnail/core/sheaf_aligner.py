"""cellsnail.core.sheaf_aligner
==============================
SE(2) Cellular Sheaf contact-graph coboundary solver with diagnostic
spatial registration jitter estimation and Huber directional soft-clamping (v0.2.0).

Grounded in:
  - Theorem 2.10b: Contact Sheaf Normal Coboundary Non-Penetration Condition
  - Theorem 2.18: Jitter-Adaptive Sheaf Energy & Bounded Normal Bleed
"""

from collections import deque
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


# ==============================================================================
# Clean-Room 2D Skilling (2004) Hilbert Curve Spatial Ordering (CC0-1.0)
# ==============================================================================

def hilbert_2d_encode(x: int, y: int, bits: int = 16) -> int:
    """Encode 2D integer grid coordinate ``(x, y)`` into a 1D Hilbert index.

    Clean-room ``CC0-1.0`` implementation of John Skilling's (2004) bit-plane
    transposed Gray-code Hilbert curve (*"Programming the Hilbert curve"*, AIP
    Conf. Proc. 707, 381–387) specialized for ``n = 2`` dimensions.

    Properties:
      - Bijective on ``[0, 2^bits - 1]^2 <-> [0, 2^(2*bits) - 1]``.
      - Unit Manhattan-step continuity: consecutive Hilbert indices ``h`` and
        ``h + 1`` always differ by exactly ``|dx| + |dy| == 1``.
    """
    if bits < 1 or bits > 31:
        raise ValueError(f"bits must be in [1, 31], got {bits}")
    limit = 1 << bits
    xi = int(x)
    yi = int(y)
    if xi < 0 or xi >= limit or yi < 0 or yi >= limit:
        raise ValueError(f"(x, y)=({xi}, {yi}) out of bounds for bits={bits} (max {limit - 1})")

    x0 = xi
    x1 = yi
    m = 1 << (bits - 1)

    # Step 1: Inverse undo excess work (Skilling 2004, AxestoTranspose)
    q = m
    while q > 1:
        p = q - 1
        # Axis 0: exchange with self is a no-op; invert if bit q is set
        if x0 & q:
            x0 ^= p
        # Axis 1: invert x0 if bit q set, else exchange low bits with x0
        if x1 & q:
            x0 ^= p
        else:
            t = (x0 ^ x1) & p
            x0 ^= t
            x1 ^= t
        q >>= 1

    # Step 2: Gray encode
    x1 ^= x0
    t = 0
    q = m
    while q > 1:
        if x1 & q:
            t ^= q - 1
        q >>= 1
    x0 ^= t
    x1 ^= t

    # Step 3: Interleave bit planes (MSB first: bit k of x0, then bit k of x1)
    h = 0
    for k in range(bits - 1, -1, -1):
        h = (h << 2) | (((x0 >> k) & 1) << 1) | ((x1 >> k) & 1)
    return h


def hilbert_2d_decode(index: int, bits: int = 16) -> Tuple[int, int]:
    """Decode a 1D Skilling (2004) 2D Hilbert index back to ``(x, y)``.

    Exact inverse of :func:`hilbert_2d_encode` for ``0 <= index < 2^(2*bits)``.
    """
    if bits < 1 or bits > 31:
        raise ValueError(f"bits must be in [1, 31], got {bits}")
    h = int(index)
    max_index = 1 << (2 * bits)
    if h < 0 or h >= max_index:
        raise ValueError(f"index={h} out of bounds for bits={bits} (max {max_index - 1})")

    # Step 1: De-interleave transposed bit planes
    x0 = 0
    x1 = 0
    for k in range(bits):
        x0 |= ((h >> (2 * k + 1)) & 1) << k
        x1 |= ((h >> (2 * k)) & 1) << k

    # Step 2: Gray decode by H ^ (H / 2)
    t = x1 >> 1
    x1 ^= x0
    x0 ^= t

    # Step 3: Undo excess work (Skilling 2004, TransposetoAxes)
    n_limit = 1 << bits
    q = 2
    while q != n_limit:
        p = q - 1
        # Axis 1 first, then Axis 0
        if x1 & q:
            x0 ^= p
        else:
            t = (x0 ^ x1) & p
            x0 ^= t
            x1 ^= t
        if x0 & q:
            x0 ^= p
        q <<= 1

    return x0, x1


def hilbert_2d_encode_batch(
    xs: np.ndarray,
    ys: np.ndarray,
    bits: int = 16,
) -> np.ndarray:
    """Vectorized 2D Skilling (2004) Hilbert encoding over NumPy integer arrays.

    Returns a ``uint64`` array of Hilbert indices matching :func:`hilbert_2d_encode`
    element-for-element.
    """
    if bits < 1 or bits > 31:
        raise ValueError(f"bits must be in [1, 31], got {bits}")
    x_in = np.asarray(xs)
    y_in = np.asarray(ys)
    if x_in.shape != y_in.shape:
        raise ValueError(f"xs shape {x_in.shape} != ys shape {y_in.shape}")

    limit = (1 << bits) - 1
    if x_in.size == 0:
        return np.zeros(x_in.shape, dtype=np.uint64)

    x0 = np.clip(x_in, 0, limit).astype(np.uint64, copy=True)
    x1 = np.clip(y_in, 0, limit).astype(np.uint64, copy=True)

    m = 1 << (bits - 1)
    q = m
    while q > 1:
        p_u64 = np.uint64(q - 1)
        q_u64 = np.uint64(q)

        # Axis 0
        mask0 = (x0 & q_u64) != 0
        x0 = np.where(mask0, x0 ^ p_u64, x0)

        # Axis 1
        mask1 = (x1 & q_u64) != 0
        t = (x0 ^ x1) & p_u64
        x0 = np.where(mask1, x0 ^ p_u64, x0 ^ t)
        x1 = np.where(mask1, x1, x1 ^ t)
        q >>= 1

    # Gray encode
    x1 ^= x0
    t = np.zeros_like(x0, dtype=np.uint64)
    q = m
    while q > 1:
        p_u64 = np.uint64(q - 1)
        q_u64 = np.uint64(q)
        t = np.where((x1 & q_u64) != 0, t ^ p_u64, t)
        q >>= 1
    x0 ^= t
    x1 ^= t

    # Interleave bit planes
    h = np.zeros_like(x0, dtype=np.uint64)
    one = np.uint64(1)
    two = np.uint64(2)
    for k in range(bits - 1, -1, -1):
        ku = np.uint64(k)
        h = (h << two) | (((x0 >> ku) & one) << one) | ((x1 >> ku) & one)
    return h


def hilbert_2d_order(
    coords: np.ndarray,
    bits: int = 16,
    return_indices: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Compute a cache-friendly 2D Skilling Hilbert spatial permutation for tissue spots.

    Quantizes continuous ``(N, 2)`` coordinates into ``[0, 2^bits - 1]^2`` via
    bounding-box min-max scaling and returns a stable permutation ``order`` such
    that ``coords[order]`` traverses the tissue slice with strong 2D spatial locality.

    Args:
        coords: Array-like of shape ``(N, 2)`` containing spot ``(x, y)`` coordinates.
        bits: Grid resolution per axis in ``[1, 31]`` (default ``16`` -> 65536x65536).
        return_indices: When ``True``, returns ``(order, hilbert_keys)``.

    Returns:
        ``order`` (``int64`` permutation of ``0..N-1``), or ``(order, hilbert_keys)``.
    """
    if bits < 1 or bits > 31:
        raise ValueError(f"bits must be in [1, 31], got {bits}")
    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] < 2:
        raise ValueError(f"coords must have shape (N, 2+), got {xy.shape}")
    n = xy.shape[0]
    if n == 0:
        empty_order = np.zeros(0, dtype=np.int64)
        if return_indices:
            return empty_order, np.zeros(0, dtype=np.uint64)
        return empty_order

    max_coord = float((1 << bits) - 1)
    x = xy[:, 0]
    y = xy[:, 1]
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    x_span = x_max - x_min
    y_span = y_max - y_min

    if x_span > 0.0:
        qx = np.rint(np.clip((x - x_min) / x_span, 0.0, 1.0) * max_coord).astype(np.uint64)
    else:
        qx = np.zeros(n, dtype=np.uint64)

    if y_span > 0.0:
        qy = np.rint(np.clip((y - y_min) / y_span, 0.0, 1.0) * max_coord).astype(np.uint64)
    else:
        qy = np.zeros(n, dtype=np.uint64)

    keys = hilbert_2d_encode_batch(qx, qy, bits=bits)
    order = np.argsort(keys, kind="mergesort").astype(np.int64)
    if return_indices:
        return order, keys
    return order


# ==============================================================================
# Diagnostic Jitter Estimator
# ==============================================================================

def estimate_spatial_jitter(
    coords: np.ndarray,
    neighbor_dist: float = 55.0,
    expected_dist: Optional[float] = None,
) -> float:
    """
    Diagnostic estimator for spatial coordinate mis-segmentation jitter Delta_x.
    Evaluates variance in inter-spot nearest-neighbor distances relative to expected
    regular grid spacing.
    """
    xy = np.asarray(coords, dtype=np.float32)
    n = len(xy)
    if n <= 3:
        return 0.0

    # Sample pairwise nearest-neighbor distances
    min_dists = []
    sample_size = min(n, 200)
    indices = np.linspace(0, n - 1, sample_size, dtype=int)
    for i in indices:
        diffs = xy - xy[i]
        dists = np.sqrt(np.sum(diffs * diffs, axis=1))
        nbrs = dists[(dists > 1e-4) & (dists <= neighbor_dist)]
        if len(nbrs) > 0:
            min_dists.append(float(np.min(nbrs)))

    if len(min_dists) == 0:
        return 0.0

    min_dists_arr = np.array(min_dists)
    if expected_dist is None:
        expected_dist = float(np.median(min_dists_arr))

    # Variance from expected regular lattice distance
    delta_x_est = float(np.sqrt(np.mean((min_dists_arr - expected_dist) ** 2)))
    return delta_x_est


# ==============================================================================
# Contact Graph Primitives
# ==============================================================================

class ContactEdge:
    def __init__(
        self,
        u: int,
        v: int,
        normal_x: float,
        normal_y: float,
        is_active: bool = True,
        edge_type: int = 0,
    ):
        self.u = u
        self.v = v
        self.normal_x = normal_x
        self.normal_y = normal_y
        self.is_active = is_active
        self.edge_type = edge_type


class ContactNode:
    def __init__(self, node_id: int, is_fixed: bool = False):
        self.id = node_id
        self.is_fixed = is_fixed


# ==============================================================================
# Core Operator: Huber Directional Soft-Clamping (v0.2.0)
# ==============================================================================

def contact_sheaf_se2_step(
    *args,
    **kwargs,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    SE(2) Cellular Sheaf contact-graph coboundary solver with Huber soft-clamping (v0.2.0).
    
    Supports:
      1. Interface vector mode: (dx, dy, nx, ny, delta_x_jitter=0.0, huber_delta=10.0)
      2. Graph mode: (ego_id, dx, dy, nodes=None, edges=None, delta_x_jitter=0.0)
    
    Mathematical Formulation:
      - Normal projection: u = dx * nx + dy * ny.
      - Leakage coefficient:
          gamma(Delta_x) = min(1.0, Delta_x^2 / (Delta_x^2 + Delta_x_0^2)), with Delta_x_0 = 15 um.
      - Adaptive Huber threshold:
          delta_H = delta_0 * exp(-Delta_x / 20.0), with delta_0 = 10.0.
      - Clamping penalty:
          psi(u) = 0 if u <= 0
                 = u if 0 < u <= delta_H
                 = delta_H + gamma * (u - delta_H) if u > delta_H.
      - Clamped displacement: v_clamped = v - psi(u) * n.
    """
    delta_x_jitter = float(kwargs.get("delta_x_jitter", 0.0))
    huber_delta = float(kwargs.get("huber_delta", 10.0))

    if len(args) >= 4 and isinstance(args[2], (int, float)) and isinstance(args[3], (int, float)):
        dx, dy, nx, ny = float(args[0]), float(args[1]), float(args[2]), float(args[3])
        if len(args) > 4:
            delta_x_jitter = float(args[4])
        if len(args) > 5:
            huber_delta = float(args[5])

        if nx == 0.0 and ny == 0.0:
            return dx, dy, {"hit_wall": False, "penetration_residual": 0.0, "leakage": 0.0}

        dot = dx * nx + dy * ny
        if dot <= 0.0:
            # Separating or tangential -> no resistance
            return dx, dy, {"hit_wall": False, "penetration_residual": 0.0, "leakage": 0.0}

        # Penetration detected: evaluate Huber soft-clamping
        if delta_x_jitter <= 0.0:
            # Pure hard clamping (v0.1.0 exact parity)
            return 0.0, 0.0, {"hit_wall": True, "penetration_residual": 0.0, "leakage": 0.0}

        # Jitter compensation
        delta_x0 = 15.0
        gamma = float(min(1.0, (delta_x_jitter ** 2) / (delta_x_jitter ** 2 + delta_x0 ** 2)))
        delta_h = float(huber_delta * np.exp(-min(50.0, delta_x_jitter / 20.0)))

        if dot <= delta_h:
            psi = dot
        else:
            psi = delta_h + gamma * (dot - delta_h)

        out_dx = dx - psi * nx
        out_dy = dy - psi * ny
        pen_residual = float(max(0.0, out_dx * nx + out_dy * ny))

        return out_dx, out_dy, {
            "hit_wall": True,
            "penetration_residual": pen_residual,
            "leakage": gamma,
            "huber_threshold": delta_h,
        }

    # Graph mode
    if len(args) >= 3:
        ego_id = int(args[0])
        dx = float(args[1])
        dy = float(args[2])
        nodes = args[3] if len(args) > 3 else kwargs.get("nodes", None)
        edges = args[4] if len(args) > 4 else kwargs.get("edges", None)
    else:
        ego_id = int(kwargs.get("ego_id", 0))
        dx = float(kwargs.get("dx", 0.0))
        dy = float(kwargs.get("dy", 0.0))
        nodes = kwargs.get("nodes", None)
        edges = kwargs.get("edges", None)

    if nodes is None or len(nodes) == 0:
        return dx, dy, {"hit_wall": False, "penetration_residual": 0.0, "leakage": 0.0}

    node_fixed: Dict[int, bool] = {}
    for n in nodes:
        if isinstance(n, dict):
            node_fixed[int(n.get("id", 0))] = bool(n.get("is_fixed", False))
        else:
            node_fixed[int(n.id)] = bool(n.is_fixed)

    visited = {ego_id}
    queue = deque([ego_id])
    hit_wall = False

    while queue:
        cur = queue.popleft()
        if node_fixed.get(cur, False):
            hit_wall = True
            break

        if edges:
            for edge in edges:
                if isinstance(edge, dict):
                    is_active = bool(edge.get("is_active", True))
                    u_id = int(edge.get("u", 0))
                    v_id = int(edge.get("v", 0))
                    nx = float(edge.get("normal_x", 0.0))
                    ny = float(edge.get("normal_y", 0.0))
                    etype = int(edge.get("edge_type", 0))
                else:
                    is_active = edge.is_active
                    u_id = edge.u
                    v_id = edge.v
                    nx = edge.normal_x
                    ny = edge.normal_y
                    etype = edge.edge_type

                if is_active and u_id == cur:
                    dot = nx * dx + ny * dy
                    if dot > 0 or etype == 1:
                        if v_id not in visited:
                            visited.add(v_id)
                            queue.append(v_id)

    if hit_wall:
        if delta_x_jitter <= 0.0:
            return 0.0, 0.0, {"hit_wall": True, "penetration_residual": 0.0, "leakage": 0.0}
        else:
            delta_x0 = 15.0
            gamma = float(min(1.0, (delta_x_jitter ** 2) / (delta_x_jitter ** 2 + delta_x0 ** 2)))
            return gamma * dx, gamma * dy, {"hit_wall": True, "penetration_residual": 0.0, "leakage": gamma}

    return dx, dy, {"hit_wall": False, "penetration_residual": 0.0, "leakage": 0.0}


spatial_tissue_sheaf_solver = contact_sheaf_se2_step


# ==============================================================================
# Object-Oriented SE(2) Cellular Sheaf Class
# ==============================================================================

class SE2CellularSheaf:
    """
    High-level SE(2) Cellular Sheaf manager for spatial transcriptomics alignment
    and tissue compartment smoothing under registration jitter.
    """

    def __init__(self, delta_x_jitter: float = 0.0, huber_delta: float = 10.0):
        self.delta_x_jitter = float(delta_x_jitter)
        self.huber_delta = float(huber_delta)

    def hilbert_spatial_order(
        self,
        coords: np.ndarray,
        bits: int = 16,
    ) -> np.ndarray:
        """Return a 2D Skilling Hilbert spatial ordering permutation for tissue spots."""
        return hilbert_2d_order(coords, bits=bits, return_indices=False)

    def align_with_jitter_compensation(
        self,
        coords: np.ndarray,
        marker_scores: np.ndarray,
        apparent_layers: Optional[np.ndarray] = None,
        neighbor_dist: float = 55.0,
        delta_x_est: Optional[float] = None,
        mode: str = "adaptive",
        use_hilbert_order: bool = False,
        hilbert_bits: int = 16,
    ) -> Dict[str, Any]:
        """
        Smooth spatial tissue marker scores across contact graph with adaptive Huber soft-clamping.
        
        At low jitter (<= 5 um): enforces sharp compartmental isolation.
        At high jitter (>= 15 um): applies soft leakage, eliminating the double penalty.

        When ``use_hilbert_order=True``, spots are internally traversed in 2D Skilling
        Hilbert spatial order for improved cache locality and un-permuted back to the
        caller's original spot order (preserving numerical equivalence).
        """
        xy = np.asarray(coords, dtype=np.float32)
        X = np.asarray(marker_scores, dtype=np.float32)
        n_cells = len(xy)

        if delta_x_est is None:
            if self.delta_x_jitter > 0:
                delta_x_est = self.delta_x_jitter
            else:
                delta_x_est = estimate_spatial_jitter(xy, neighbor_dist=neighbor_dist)

        if apparent_layers is None:
            apparent_layers = np.clip((xy[:, 1] // 100.0).astype(int), 0, 3)

        delta_x0 = self.huber_delta
        gamma = float(min(1.0, (delta_x_est ** 2) / (delta_x_est ** 2 + delta_x0 ** 2))) if mode == "adaptive" else 0.0

        order: Optional[np.ndarray] = None
        if use_hilbert_order and n_cells > 1:
            order = hilbert_2d_order(xy, bits=hilbert_bits, return_indices=False)
            xy_work = np.ascontiguousarray(xy[order])
            X_work = np.ascontiguousarray(X[order])
            layers_work = np.ascontiguousarray(apparent_layers[order])
        else:
            xy_work = xy
            X_work = X
            layers_work = apparent_layers

        smoothed_work = np.zeros_like(X_work)
        for i in range(n_cells):
            diffs = xy_work - xy_work[i]
            dists = np.sqrt(np.sum(diffs * diffs, axis=1))
            nbrs = np.where((dists > 0) & (dists <= neighbor_dist))[0]
            if len(nbrs) == 0:
                smoothed_work[i] = X_work[i]
                continue

            same_app = nbrs[layers_work[nbrs] == layers_work[i]]
            within_comp = np.mean(X_work[same_app], axis=0) if len(same_app) > 0 else X_work[i]
            all_nbrs = np.mean(X_work[nbrs], axis=0)

            if mode == "adaptive":
                # Continuous Huber transition: gamma=0 recovers hard sheaf, gamma->1 recovers isotropic
                nbr_blend = (1.0 - gamma) * within_comp + gamma * all_nbrs
                self_w = 0.15 + 0.10 * gamma
                smoothed_work[i] = self_w * X_work[i] + (1.0 - self_w) * nbr_blend
            else:
                if len(same_app) > 0:
                    smoothed_work[i] = 0.15 * X_work[i] + 0.85 * within_comp
                else:
                    smoothed_work[i] = X_work[i]

        if order is not None:
            smoothed = np.empty_like(smoothed_work)
            smoothed[order] = smoothed_work
        else:
            smoothed = smoothed_work

        result: Dict[str, Any] = {
            "smoothed_scores": smoothed,
            "delta_x_est": float(delta_x_est),
            "leakage": float(gamma),
        }
        if order is not None:
            result["hilbert_order"] = order
        return result
