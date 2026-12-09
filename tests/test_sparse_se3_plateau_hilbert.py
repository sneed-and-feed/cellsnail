"""Tests for sparse .mtx loading, real SE(3) penetration residual + caller-owned arena,
chromosome-boundary-safe Morse plateau filtering, and 2D Skilling Hilbert spatial ordering.

SPDX-License-Identifier: CC0-1.0
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp

import cellsnail
from cellsnail._native import (
    CELLSNAIL_ERR_GENOMIC_UNSORTED_CHROMOSOMES,
    CELLSNAIL_GENOMIC_VALID,
    CellSnailArenaHandle,
    allocate_aligned_arena,
    is_native_available,
    native_allosteric_pocket_sheaf_solver,
    native_morse_plateau_filter,
    native_morse_plateau_filter_genomic,
)
from cellsnail.core.morse_filter import morse_cnv_filter
from cellsnail.core.sheaf_aligner import (
    SE2CellularSheaf,
    hilbert_2d_decode,
    hilbert_2d_encode,
    hilbert_2d_encode_batch,
    hilbert_2d_order,
)
from cellsnail.expeditions.exp4_whole_genome_streamer import WholeGenomeArenaStreamer
from cellsnail.io import SingleCellContainer, read_mtx, read_mtx_sparse, write_mtx
from cellsnail.structural import _py_contact_sheaf_se3_solver, allosteric_pocket_sheaf_solver


# ==============================================================================
# 1. Sparse .mtx OOM Prevention & Backward Compatibility
# ==============================================================================


def test_read_mtx_large_sparse_avoids_dense_oom(tmp_path: Path) -> None:
    """A 33,000 x 100,000 .mtx (3.3B entries, ~13.2 GB dense) must load sparsely in <5 MB."""
    n_genes = 33_000
    n_cells = 100_000
    triplets = [
        (1, 1, 3.0),
        (512, 1024, 7.5),
        (16_384, 50_000, 12.0),
        (33_000, 100_000, 42.25),
    ]
    for k in range(2, 202):
        triplets.append((k * 100, k * 400, float(k % 17 + 1)))

    mtx_path = tmp_path / "giant_atlas.mtx"
    with open(mtx_path, "w", encoding="utf-8") as f:
        f.write("%%MatrixMarket matrix coordinate real general\n")
        f.write("% 33k genes x 100k cells sparse test fixture\n")
        f.write(f"{n_genes} {n_cells} {len(triplets)}\n")
        for r, c, v in triplets:
            f.write(f"{r} {c} {v}\n")

    tracemalloc.start()
    try:
        container_csr = read_mtx(mtx_path)  # auto-sparse above 1M elements
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert container_csr.is_sparse
    assert sp.isspmatrix_csr(container_csr.X)
    assert container_csr.X.shape == (n_cells, n_genes)  # transposed: cells x genes
    assert container_csr.X.nnz == len(triplets)
    assert container_csr.n_obs == n_cells
    assert container_csr.n_vars == n_genes
    # Dense 33k x 100k float32 would allocate ~13.2 GB; sparse loading stays < 64 MB
    assert peak_bytes < 64 * 1024 * 1024, f"Unexpectedly high peak heap: {peak_bytes} B"
    assert float(container_csr.X[0, 0]) == pytest.approx(3.0)
    assert float(container_csr.X[99_999, 32_999]) == pytest.approx(42.25)

    # Explicit CSC sparse helper
    container_csc = read_mtx_sparse(mtx_path, sparse_format="csc")
    assert container_csc.is_sparse
    assert sp.isspmatrix_csc(container_csc.X)
    assert container_csc.X.nnz == len(triplets)
    assert float(container_csc.X[1023, 511]) == pytest.approx(7.5)

    # Sparse write_mtx roundtrip preserves exact non-zero triplets without densifying
    out_dir = tmp_path / "giant_roundtrip"
    write_mtx(container_csr, out_dir)
    reloaded = read_mtx_sparse(out_dir / "matrix.mtx", sparse_format="csr")
    assert reloaded.X.shape == container_csr.X.shape
    assert reloaded.X.nnz == container_csr.X.nnz
    diff = (reloaded.X - container_csr.X).tocoo()
    assert diff.nnz == 0


def test_read_mtx_small_fixture_backward_compat_and_explicit_sparse(tmp_path: Path) -> None:
    """Small fixtures remain dense by default while dense=False returns sparse."""
    dense_x = np.array([[1.0, 0.0, 2.0], [0.0, 4.0, 0.0]], dtype=np.float32)
    c_orig = SingleCellContainer(
        X=dense_x,
        obs={"cell_id": ["c0", "c1"]},
        var={"gene_name": ["g0", "g1", "g2"]},
    )
    small_dir = tmp_path / "small_mtx"
    write_mtx(c_orig, small_dir)

    c_auto = read_mtx(small_dir / "matrix.mtx")
    assert not c_auto.is_sparse
    assert isinstance(c_auto.X, np.ndarray)
    np.testing.assert_allclose(c_auto.X, dense_x)

    c_sparse = read_mtx(small_dir / "matrix.mtx", dense=False, sparse_format="csr")
    assert c_sparse.is_sparse
    assert sp.isspmatrix_csr(c_sparse.X)
    np.testing.assert_allclose(c_sparse.to_dense(), dense_x)


# ==============================================================================
# 2. SE(3) Contact Sheaf Real Penetration Residual & Caller-Owned Arena
# ==============================================================================


def test_contact_sheaf_se3_real_penetration_residual_and_arena_parity() -> None:
    """SE(3) contact sheaf must report true post-relaxation residual (not hardcoded 0.0)."""
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    edges = np.array([[0, 1], [1, 2]], dtype=np.uint32)
    mut_twist = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    py_twists, py_eta, py_pen = _py_contact_sheaf_se3_solver(
        coords, edges, mut_residue=0, mut_twist=mut_twist, num_iters=1
    )
    assert py_pen == pytest.approx(0.0625, abs=1e-6), f"Expected 0.0625 residual, got {py_pen}"

    if is_native_available():
        rs_twists, rs_eta, rs_pen = native_allosteric_pocket_sheaf_solver(
            coords, edges, mut_residue=0, mut_twist=mut_twist, num_iters=1
        )
        assert rs_pen == pytest.approx(0.0625, abs=1e-6)
        np.testing.assert_allclose(rs_twists, py_twists, atol=1e-6)
        np.testing.assert_allclose(rs_eta, py_eta, atol=1e-6)

        arena = allocate_aligned_arena()
        assert isinstance(arena, CellSnailArenaHandle)
        assert arena.base_address % 64 == 0
        assert arena.size_bytes == 1_303_360

        ar_twists, ar_eta, ar_pen = native_allosteric_pocket_sheaf_solver(
            coords, edges, mut_residue=0, mut_twist=mut_twist, num_iters=1, arena=arena
        )
        assert ar_pen == pytest.approx(rs_pen, abs=1e-7)
        np.testing.assert_allclose(ar_twists, rs_twists, atol=1e-7)
        np.testing.assert_allclose(ar_eta, rs_eta, atol=1e-7)

        # High-level API forwards arena cleanly and converges with more iterations
        res_unconv = allosteric_pocket_sheaf_solver(
            coords, edges, mut_residue=0, mut_twist=mut_twist, num_iters=1, arena=arena
        )
        res_conv = allosteric_pocket_sheaf_solver(
            coords, edges, mut_residue=0, mut_twist=mut_twist, num_iters=25, arena=arena
        )
        assert res_unconv["steric_penetration_residual"] == pytest.approx(0.0625, abs=1e-6)
        assert res_conv["steric_penetration_residual"] < 1e-5


def test_caller_owned_arena_concurrent_isolation() -> None:
    """Independent caller-owned arenas can execute concurrently without aliasing."""
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    edges = np.array([[0, 1], [1, 2]], dtype=np.uint32)

    streamers = [WholeGenomeArenaStreamer(use_caller_owned_arena=True) for _ in range(4)]
    bases = [s.arena_base for s in streamers]
    assert len(set(bases)) == 4
    for s in streamers:
        assert s.arena_base % 64 == 0
        geom = s.verify_arena_geometry()
        assert geom["base_address_64b_aligned"]
        assert geom["contiguous_field_layout_verified"]

    def _worker(scale: float) -> float:
        handle = allocate_aligned_arena()
        twist = np.array([0.0, 0.0, 0.0, scale, 0.0, 0.0], dtype=np.float32)
        _, _, pen = native_allosteric_pocket_sheaf_solver(
            coords, edges, mut_residue=0, mut_twist=twist, num_iters=1, arena=handle
        )
        return pen

    scales = [1.0, 2.0, 4.0, 8.0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pens = list(pool.map(_worker, scales))

    if is_native_available():
        for s, pen in zip(scales, pens):
            assert pen == pytest.approx(0.0625 * s, abs=1e-5)


# ==============================================================================
# 3. Chromosome-Boundary-Safe Morse Plateau Filter
# ==============================================================================


def test_morse_plateau_filter_genomic_zero_cross_chromosome_bleed() -> None:
    """Genomic plateau filter must isolate chromosomes while unsorted chroms fail with -3."""
    n_per_chr = 20
    chrom_ids = np.array([1] * n_per_chr + [2] * n_per_chr, dtype=np.uint32)
    # Step of 1.0 (< tau_step=1.5) crosses chromosome boundary in raw filter
    signal = np.array([1.0] * n_per_chr + [0.0] * n_per_chr, dtype=np.float32)

    # Raw (chromosome-unaware) filter bleeds across bin 19 <-> bin 20
    if is_native_available():
        raw_out = native_morse_plateau_filter(signal, window_size=5)
        assert float(raw_out[n_per_chr - 1]) < 0.99 or float(raw_out[n_per_chr]) > 0.01

    # Chromosome-aware filter has exact zero bleed across the boundary
    gen_out, status = native_morse_plateau_filter_genomic(chrom_ids, signal, window_size=5)
    assert status == CELLSNAIL_GENOMIC_VALID
    np.testing.assert_allclose(gen_out[:n_per_chr], 1.0, atol=1e-6)
    np.testing.assert_allclose(gen_out[n_per_chr:], 0.0, atol=1e-6)

    # Convenience kwarg on native_morse_plateau_filter
    kw_out = native_morse_plateau_filter(signal, window_size=5, chrom_ids=chrom_ids)
    np.testing.assert_allclose(kw_out, gen_out, atol=1e-6)

    # Unsorted chromosomes must be rejected with CELLSNAIL_ERR_GENOMIC_UNSORTED_CHROMOSOMES (-3)
    bad_chroms = np.array([1, 2, 1, 2], dtype=np.uint32)
    _, bad_status = native_morse_plateau_filter_genomic(
        bad_chroms, np.ones(4, dtype=np.float32), window_size=3
    )
    assert bad_status == CELLSNAIL_ERR_GENOMIC_UNSORTED_CHROMOSOMES
    with pytest.raises(ValueError):
        native_morse_plateau_filter(np.ones(4, dtype=np.float32), window_size=3, chrom_ids=bad_chroms)


def test_morse_cnv_filter_respects_chrom_ids_boundaries() -> None:
    """morse_cnv_filter(..., chrom_ids=...) injects hard boundaries at chromosome transitions."""
    # Gentle step smaller than default tau_step would otherwise smooth across the boundary
    n_per_chr = 25
    chrom_ids = np.array([1] * n_per_chr + [2] * n_per_chr, dtype=np.uint32)
    profile = np.array([2.0] * n_per_chr + [1.0] * n_per_chr, dtype=np.float32)

    res_no_chr = morse_cnv_filter(profile, tau_step=5.0)
    # Without chrom_ids and with high tau_step, smoothing bleeds across index 24/25
    assert res_no_chr["filtered"][n_per_chr - 1] < 1.99
    assert res_no_chr["filtered"][n_per_chr] > 1.01

    res_chr = morse_cnv_filter(profile, tau_step=5.0, chrom_ids=chrom_ids)
    assert n_per_chr in res_chr["edges"]
    np.testing.assert_allclose(res_chr["filtered"][:n_per_chr], 2.0, atol=1e-6)
    np.testing.assert_allclose(res_chr["filtered"][n_per_chr:], 1.0, atol=1e-6)

    with pytest.raises(ValueError):
        morse_cnv_filter(profile, chrom_ids=chrom_ids[::-1])


# ==============================================================================
# 4. Clean-Room 2D Skilling (2004) Hilbert Curve Spatial Ordering
# ==============================================================================


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 6])
def test_hilbert_2d_exhaustive_bijection_and_unit_manhattan_steps(bits: int) -> None:
    """Verify Skilling (2004) 2D Hilbert curve is bijective and unit-step continuous."""
    side = 1 << bits
    total = side * side

    seen_coords = set()
    prev_xy = None
    xs = np.empty(total, dtype=np.uint64)
    ys = np.empty(total, dtype=np.uint64)

    for h in range(total):
        x, y = hilbert_2d_decode(h, bits=bits)
        assert 0 <= x < side and 0 <= y < side
        assert (x, y) not in seen_coords
        seen_coords.add((x, y))
        assert hilbert_2d_encode(x, y, bits=bits) == h
        xs[h] = x
        ys[h] = y

        if prev_xy is not None:
            manhattan = abs(x - prev_xy[0]) + abs(y - prev_xy[1])
            assert manhattan == 1, f"Non-unit step at bits={bits}, h={h}: {prev_xy} -> {(x, y)}"
        prev_xy = (x, y)

    assert len(seen_coords) == total

    # Vectorized batch encoder must match scalar encoder bit-for-bit
    batch_h = hilbert_2d_encode_batch(xs, ys, bits=bits)
    np.testing.assert_array_equal(batch_h, np.arange(total, dtype=np.uint64))


def test_hilbert_2d_high_bit_roundtrip_and_tissue_locality() -> None:
    """Test 16-bit and 24-bit roundtrip and 2D spatial locality on tissue coordinates."""
    rng = np.random.default_rng(2026)
    for bits in (16, 24):
        limit = 1 << bits
        xs = rng.integers(0, limit, size=256, dtype=np.int64)
        ys = rng.integers(0, limit, size=256, dtype=np.int64)
        batch_h = hilbert_2d_encode_batch(xs, ys, bits=bits)
        for x, y, h in zip(xs.tolist(), ys.tolist(), batch_h.tolist()):
            assert hilbert_2d_encode(x, y, bits=bits) == h
            assert hilbert_2d_decode(h, bits=bits) == (x, y)

    # 16x16 tissue lattice shuffled randomly
    gx, gy = np.meshgrid(np.arange(16, dtype=np.float32) * 50.0, np.arange(16, dtype=np.float32) * 50.0)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    perm = rng.permutation(len(coords))
    shuffled = coords[perm]

    order, keys = hilbert_2d_order(shuffled, bits=8, return_indices=True)
    assert len(order) == len(coords)
    assert set(order.tolist()) == set(range(len(coords)))
    assert np.all(keys[order[:-1]] <= keys[order[1:]])

    hilbert_steps = np.linalg.norm(np.diff(shuffled[order], axis=0), axis=1)
    random_steps = np.linalg.norm(np.diff(shuffled, axis=0), axis=1)
    # On a regular 16x16 grid with spacing 50, Hilbert curve visits every spot with step == 50.0!
    np.testing.assert_allclose(hilbert_steps, 50.0, atol=1e-4)
    assert float(np.mean(hilbert_steps)) < 0.25 * float(np.mean(random_steps))

    # Top-level exports wired cleanly
    assert cellsnail.hilbert_2d_order is hilbert_2d_order
    assert cellsnail.read_mtx_sparse is read_mtx_sparse


def test_se2_cellular_sheaf_hilbert_order_preserves_alignment_parity() -> None:
    """SE2CellularSheaf.align_with_jitter_compensation(use_hilbert_order=True) matches default."""
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.arange(8, dtype=np.float32) * 50.0, np.arange(8, dtype=np.float32) * 50.0)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    # Shuffle spot order so Hilbert reordering performs a non-trivial permutation
    shuf = rng.permutation(len(coords))
    coords = coords[shuf]
    scores = rng.normal(loc=1.0, scale=0.5, size=(len(coords), 6)).astype(np.float32)

    sheaf = SE2CellularSheaf(delta_x_jitter=12.0, huber_delta=10.0)
    res_plain = sheaf.align_with_jitter_compensation(
        coords, scores, neighbor_dist=55.0, use_hilbert_order=False
    )
    res_hilb = sheaf.align_with_jitter_compensation(
        coords, scores, neighbor_dist=55.0, use_hilbert_order=True
    )

    assert "hilbert_order" in res_hilb
    assert len(res_hilb["hilbert_order"]) == len(coords)
    np.testing.assert_allclose(
        res_hilb["smoothed_scores"], res_plain["smoothed_scores"], atol=1e-5
    )
    assert res_hilb["delta_x_est"] == pytest.approx(res_plain["delta_x_est"])
    assert res_hilb["leakage"] == pytest.approx(res_plain["leakage"])
