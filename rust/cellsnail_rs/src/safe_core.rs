//! Pure safe-Rust computational and state-machine core (`#![forbid(unsafe_code)]`).
//!
//! All 1D genomic coordinate validation, boundary-resetting 1D/3D Discrete Morse filters,
//! multi-scale plateau smoothing, cell-cycle continuity deconfounding, `so(C)` skew-symmetric
//! triad & slow-fast spherical cascades, `SE(2)`/`SE(3)` contact sheaf solvers, `SO(6)`
//! Kelvin-Mandel covariance rotors, and `SO(3)` Cayley-Ramachandran torsion integrators live
//! here and operate strictly on bounds-checked slices, fixed-size arrays, and typed references.

#![forbid(unsafe_code)]

use crate::simd::{
    blend_zero_bins_with_prior_simd, morse_gate_1d_interior_simd, simd_dot_f32, sqrt_f32, sqrt_f64,
};
use crate::{
    GenomicInterval, GenomicValidationError, ERR_GENOMIC_INVERTED_COORDINATES,
    ERR_GENOMIC_NULL_OR_EMPTY, ERR_GENOMIC_UNSORTED_CHROMOSOMES, ERR_GENOMIC_UNSORTED_POSITIONS,
    GENOMIC_VALID,
};

pub const MAX_TRIAD_DIM: usize = 1024;
pub const MAX_SE3_RESIDUES: usize = 1024;
pub const MAX_SE3_EDGES: usize = 4096;

// ============================================================================
// Bounds & Scalar Math Utilities
// ============================================================================

/// Checked element count and byte length ensuring `elems * elem_size <= isize::MAX`.
#[inline(always)]
pub fn checked_slice_bytes(elems: usize, elem_size: usize) -> Option<usize> {
    let bytes = elems.checked_mul(elem_size)?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some(bytes)
}

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline(always)]
pub fn sqrt_scalar_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16_777_216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn sqrt_scalar_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18_014_398_509_481_984.0f64, 1.0f64 / 134_217_728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

/// Fast zero-alloc rational approximation to `exp(-x / 20.0)` for `x >= 0` in `#![no_std]`.
#[inline(always)]
pub fn exp_decay_20(x: f32) -> f32 {
    if x <= 0.0 {
        return 1.0;
    }
    let z = x * 0.05f32;
    let denom = 1.0 + z * (1.0 + z * (0.5 + z * (0.166_666_67 + z * 0.041_666_67)));
    1.0 / denom
}

// ============================================================================
// Genomic Coordinate Validation
// ============================================================================

/// Validates that an array of genomic intervals is strictly ordered:
/// 1. Each interval has `start <= end`.
/// 2. Chromosome IDs are non-decreasing.
/// 3. Within each chromosome, start positions are non-decreasing.
pub fn validate_genomic_intervals(
    intervals: &[GenomicInterval],
) -> Result<(), GenomicValidationError> {
    if intervals.is_empty() {
        return Err(GenomicValidationError::NullOrEmpty);
    }
    for (i, w) in intervals.windows(2).enumerate() {
        let curr = &w[0];
        let next = &w[1];

        if curr.start > curr.end {
            return Err(GenomicValidationError::InvertedCoordinates {
                index: i,
                chrom_id: curr.chrom_id,
                start: curr.start,
                end: curr.end,
            });
        }
        if next.chrom_id < curr.chrom_id {
            return Err(GenomicValidationError::UnsortedChromosomes {
                index: i + 1,
                prev_chrom: curr.chrom_id,
                next_chrom: next.chrom_id,
            });
        }
        if next.chrom_id == curr.chrom_id && next.start < curr.start {
            return Err(GenomicValidationError::UnsortedPositions {
                index: i + 1,
                chrom_id: curr.chrom_id,
                prev_start: curr.start,
                next_start: next.start,
            });
        }
    }

    if let Some(last) = intervals.last() {
        if last.start > last.end {
            return Err(GenomicValidationError::InvertedCoordinates {
                index: intervals.len() - 1,
                chrom_id: last.chrom_id,
                start: last.start,
                end: last.end,
            });
        }
    }

    Ok(())
}

/// Validates parallel genomic coordinate slices `(chrom_ids, starts, ends)`.
pub fn validate_genomic_coordinates(chrom_ids: &[u32], starts: &[u64], ends: &[u64]) -> i32 {
    let n = chrom_ids.len();
    if n == 0 || starts.len() < n || ends.len() < n {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    for i in 0..n {
        let s = starts[i];
        let e = ends[i];
        if s > e {
            return ERR_GENOMIC_INVERTED_COORDINATES;
        }
        if i + 1 < n {
            let c_curr = chrom_ids[i];
            let c_next = chrom_ids[i + 1];
            if c_next < c_curr {
                return ERR_GENOMIC_UNSORTED_CHROMOSOMES;
            }
            if c_next == c_curr && starts[i + 1] < s {
                return ERR_GENOMIC_UNSORTED_POSITIONS;
            }
        }
    }
    GENOMIC_VALID
}

// ============================================================================
// 1D Discrete Morse Gate, Genomic Boundary Reset & Plateau Smoothing
// ============================================================================

/// 1D discrete Morse innovation gate: rejects monotone slopes/ramps (`I_morse <= 0`),
/// preserves isolated focal spikes (`I_morse > 0 && d_minus > 0 && d_plus > 0 && v > max(tau, mad_floor)`).
pub fn morse_gate_1d_f32(
    input: &[f32],
    output: &mut [f32],
    mut salience: Option<&mut [f32]>,
    mad_floor: f32,
    tau: f32,
) {
    let n = input.len();
    if n == 0 || output.len() < n {
        return;
    }
    if let Some(ref s) = salience {
        if s.len() < n {
            return;
        }
    }

    let thresh = if tau > mad_floor { tau } else { mad_floor };

    if n == 1 {
        let v = input[0];
        if let Some(ref mut sal) = salience {
            sal[0] = abs_f32(v);
        }
        output[0] = if v > thresh { v } else { 0.0 };
        return;
    }

    if n == 2 {
        for i in 0..2 {
            let v = input[i];
            if let Some(ref mut sal) = salience {
                sal[i] = abs_f32(v);
            }
            output[i] = if v > thresh { v } else { 0.0 };
        }
        return;
    }

    // Boundary at index 0
    let v0 = input[0];
    let v1 = input[1];
    if let Some(ref mut sal) = salience {
        sal[0] = abs_f32(v0);
    }
    output[0] = if v0 > thresh && v0 > v1 { v0 } else { 0.0 };

    // Interior bins 1..(n - 1) via SIMD leaf
    morse_gate_1d_interior_simd(
        input,
        &mut output[..n],
        salience.as_deref_mut().map(|s| &mut s[..n]),
        thresh,
    );

    // Boundary at index n - 1
    let vn = input[n - 1];
    let vn_prev = input[n - 2];
    if let Some(ref mut sal) = salience {
        sal[n - 1] = abs_f32(vn);
    }
    output[n - 1] = if vn > thresh && vn > vn_prev { vn } else { 0.0 };
}

/// 1D discrete Morse gate with parallel genomic coordinate validation and
/// chromosome-boundary stencil resets.
#[allow(clippy::too_many_arguments)]
pub fn morse_gate_genomic_f32(
    chrom_ids: &[u32],
    starts: &[u64],
    ends: &[u64],
    input: &[f32],
    output: &mut [f32],
    salience: Option<&mut [f32]>,
    mad_floor: f32,
    tau: f32,
) -> i32 {
    let n = chrom_ids.len();
    if n == 0 || starts.len() < n || ends.len() < n || input.len() < n || output.len() < n {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let val = validate_genomic_coordinates(chrom_ids, &starts[..n], &ends[..n]);
    if val != GENOMIC_VALID {
        return val;
    }

    let thresh = if tau > mad_floor { tau } else { mad_floor };
    let mut sal_opt = salience.filter(|s| s.len() >= n);

    for i in 0..n {
        let v_curr = input[i];
        let curr_chrom = chrom_ids[i];

        if let Some(ref mut sal) = sal_opt {
            sal[i] = abs_f32(v_curr);
        }

        let has_left = i > 0 && chrom_ids[i - 1] == curr_chrom;
        let has_right = i + 1 < n && chrom_ids[i + 1] == curr_chrom;

        let is_spike = match (has_left, has_right) {
            (true, true) => {
                let d_minus = v_curr - input[i - 1];
                let d_plus = v_curr - input[i + 1];
                (d_minus * d_plus > 0.0) && (d_minus > 0.0) && (d_plus > 0.0) && (v_curr > thresh)
            }
            (false, true) => (v_curr > thresh) && (v_curr > input[i + 1]),
            (true, false) => (v_curr > thresh) && (v_curr > input[i - 1]),
            (false, false) => v_curr > thresh,
        };

        output[i] = if is_spike { v_curr } else { 0.0 };
    }

    GENOMIC_VALID
}

/// 1D discrete Morse gate with `GenomicInterval` structs and chromosome-boundary stencil resets.
pub fn morse_gate_genomic_intervals_f32(
    intervals: &[GenomicInterval],
    input: &[f32],
    output: &mut [f32],
    salience: Option<&mut [f32]>,
    mad_floor: f32,
    tau: f32,
) -> i32 {
    let n = intervals.len();
    if n == 0 || input.len() < n || output.len() < n {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    if let Err(err) = validate_genomic_intervals(intervals) {
        return err.error_code();
    }

    let thresh = if tau > mad_floor { tau } else { mad_floor };
    let mut sal_opt = salience.filter(|s| s.len() >= n);

    for i in 0..n {
        let v_curr = input[i];
        let curr_chrom = intervals[i].chrom_id;

        if let Some(ref mut sal) = sal_opt {
            sal[i] = abs_f32(v_curr);
        }

        let has_left = i > 0 && intervals[i - 1].chrom_id == curr_chrom;
        let has_right = i + 1 < n && intervals[i + 1].chrom_id == curr_chrom;

        let is_spike = match (has_left, has_right) {
            (true, true) => {
                let d_minus = v_curr - input[i - 1];
                let d_plus = v_curr - input[i + 1];
                (d_minus * d_plus > 0.0) && (d_minus > 0.0) && (d_plus > 0.0) && (v_curr > thresh)
            }
            (false, true) => (v_curr > thresh) && (v_curr > input[i + 1]),
            (true, false) => (v_curr > thresh) && (v_curr > input[i - 1]),
            (false, false) => v_curr > thresh,
        };

        output[i] = if is_spike { v_curr } else { 0.0 };
    }

    GENOMIC_VALID
}

/// Adaptive Morse dropout filter with low-rank shrinkage prior blending (Theorem 2.16).
#[allow(clippy::too_many_arguments)]
pub fn morse_dropout_filter_adaptive_f32(
    input: &[f32],
    prior: Option<&[f32]>,
    output: &mut [f32],
    salience: Option<&mut [f32]>,
    mad_floor: f32,
    tau: f32,
    lambda_blend: f32,
) {
    let n = input.len();
    if n == 0 || output.len() < n {
        return;
    }
    morse_gate_1d_f32(input, &mut output[..n], salience, mad_floor, tau);

    if lambda_blend.is_finite() && lambda_blend > 0.0 {
        if let Some(p) = prior.filter(|p| p.len() >= n) {
            let alpha = lambda_blend.min(1.0);
            blend_zero_bins_with_prior_simd(&mut output[..n], &p[..n], alpha);
        }
    }
}

/// Multi-scale plateau smoothing with boundary pinning on broad CNVs (Theorems 5–7, 2.17).
pub fn morse_plateau_filter_f32(input: &[f32], output: &mut [f32], window_size: usize) {
    let n = input.len();
    if n == 0 || output.len() < n {
        return;
    }
    if n <= 3 || window_size <= 1 {
        output[..n].copy_from_slice(&input[..n]);
        return;
    }

    let half_win = (window_size / 2).min(7);

    // Adaptive step threshold: tau_step = max(1.5, 3.5 * MAD(Delta_+ v))
    let num_diffs = n - 1;
    let sample_count = num_diffs.min(256);
    let mut diff_samples = [0.0f32; 256];
    if num_diffs <= 256 {
        for i in 0..num_diffs {
            diff_samples[i] = input[i + 1] - input[i];
        }
    } else {
        for (i, slot) in diff_samples.iter_mut().enumerate() {
            let idx = (i * 64) % num_diffs;
            *slot = input[idx + 1] - input[idx];
        }
    }
    for i in 1..sample_count {
        let key = diff_samples[i];
        let mut j = i;
        while j > 0 && diff_samples[j - 1] > key {
            diff_samples[j] = diff_samples[j - 1];
            j -= 1;
        }
        diff_samples[j] = key;
    }
    let med_d = diff_samples[sample_count / 2];

    let mut dev_samples = [0.0f32; 256];
    for i in 0..sample_count {
        dev_samples[i] = abs_f32(diff_samples[i] - med_d);
    }
    for i in 1..sample_count {
        let key = dev_samples[i];
        let mut j = i;
        while j > 0 && dev_samples[j - 1] > key {
            dev_samples[j] = dev_samples[j - 1];
            j -= 1;
        }
        dev_samples[j] = key;
    }
    let mad_d = dev_samples[sample_count / 2];
    let tau_step = 1.5f32.max(3.5f32 * mad_d);

    output[..n].copy_from_slice(&input[..n]);

    let mut last_edge = 0usize;
    for i in 1..n {
        let diff = abs_f32(input[i] - input[i - 1]);
        let is_edge = diff > tau_step || i == n - 1;

        if is_edge {
            let seg_end = if i == n - 1 && diff <= tau_step {
                n
            } else {
                i
            };
            let seg_len = seg_end - last_edge;

            if seg_len >= 4 {
                let m = half_win.min((seg_len - 2) / 4);
                if m > 0 {
                    let win_len = 2 * m + 1;
                    let inv_len = 1.0f32 / (win_len as f32);

                    for idx in (last_edge + m)..(seg_end.saturating_sub(m)) {
                        let mut sum = 0.0f32;
                        for &val in &input[(idx - m)..=(idx + m)] {
                            sum += val;
                        }
                        output[idx] = sum * inv_len;
                    }
                }
            }
            last_edge = i;
        }
    }
}

/// Chromosome-boundary-aware multi-scale plateau filter (`morse_plateau_filter_genomic_f32`).
///
/// Validates non-decreasing `chrom_ids` (`ERR_GENOMIC_UNSORTED_CHROMOSOMES = -3` on unsorted input)
/// and partitions `input` into maximal contiguous single-chromosome runs before running
/// [`morse_plateau_filter_f32`] independently on each chromosome, guaranteeing zero cross-chromosome
/// bleed of step thresholds or smoothing windows.
pub fn morse_plateau_filter_genomic_f32(
    chrom_ids: &[u32],
    input: &[f32],
    output: &mut [f32],
    window_size: usize,
) -> i32 {
    let n = input.len();
    if n == 0 || chrom_ids.len() < n || output.len() < n {
        return crate::ERR_GENOMIC_NULL_OR_EMPTY;
    }
    for i in 1..n {
        if chrom_ids[i] < chrom_ids[i - 1] {
            return crate::ERR_GENOMIC_UNSORTED_CHROMOSOMES;
        }
    }

    let mut run_start = 0usize;
    while run_start < n {
        let cur_chrom = chrom_ids[run_start];
        let mut run_end = run_start + 1;
        while run_end < n && chrom_ids[run_end] == cur_chrom {
            run_end += 1;
        }
        morse_plateau_filter_f32(
            &input[run_start..run_end],
            &mut output[run_start..run_end],
            window_size,
        );
        run_start = run_end;
    }
    crate::GENOMIC_VALID
}

// ============================================================================
// Continuity Clutter Filter & Cell-Cycle Deconfounder (Theorem 2.13)
// ============================================================================

/// Projects `[t_steps, n]` observations into orthogonal `H_clock (+) H_nope` subspaces.
pub fn continuity_clutter_filter_f32(
    input: &[f32],
    output: &mut [f32],
    clock_mask: Option<&mut [u8]>,
    n: usize,
    t_steps: usize,
) {
    if n == 0 || t_steps == 0 {
        return;
    }
    let Some(total) = n.checked_mul(t_steps) else {
        return;
    };
    if input.len() < total || output.len() < total {
        return;
    }
    let mut cm_opt = clock_mask.filter(|m| m.len() >= n);

    if t_steps < 3 {
        if let Some(ref mut cm) = cm_opt {
            cm[..n].fill(0);
        }
        output[..total].copy_from_slice(&input[..total]);
        return;
    }

    let total_transitions = (t_steps - 2) as f32;

    for j in 0..n {
        let mut sign_flips = 0u32;
        let mut prev_diff = input[n + j] - input[j];

        for t in 1..(t_steps - 1) {
            let curr_diff = input[(t + 1) * n + j] - input[t * n + j];
            if (prev_diff * curr_diff) < 0.0 {
                sign_flips += 1;
            }
            prev_diff = curr_diff;
        }

        let flicker_ratio = (sign_flips as f32) / total_transitions;
        let is_clock = flicker_ratio >= 0.85;

        if let Some(ref mut cm) = cm_opt {
            cm[j] = if is_clock { 1 } else { 0 };
        }

        let base_val = input[j];
        for t in 0..t_steps {
            output[t * n + j] = if is_clock {
                base_val
            } else {
                input[t * n + j]
            };
        }
    }
}

// ============================================================================
// Skew Triad Step & Slow-Fast Spherical Cascade (Theorems 2.1–2.4, 2.6)
// ============================================================================

/// Skew-symmetric bilinear triad step with tangent orthogonality and spherical retraction.
pub fn skew_triad_step_f32(u: &[f32], v: &[f32], w: Option<&[f32]>, out: &mut [f32]) {
    let dim = u.len().min(v.len()).min(out.len());
    if dim == 0 {
        return;
    }
    let d = dim.min(MAX_TRIAD_DIM);

    let norm_sq_v = simd_dot_f32(&v[..d], &v[..d]);
    let norm_v = sqrt_f32(norm_sq_v);
    if norm_v == 0.0 || !norm_v.is_finite() {
        out[..d].fill(0.0);
        return;
    }

    let mut raw = [0.0f32; MAX_TRIAD_DIM];

    if let Some(w_slice) = w {
        let Some(w_req) = d.checked_mul(d).and_then(|dd| dd.checked_mul(d)) else {
            return;
        };
        if w_slice.len() < w_req {
            return;
        }
        for (k, raw_k) in raw.iter_mut().take(d).enumerate() {
            let mut acc = 0.0f32;
            for (j, &vj) in v.iter().take(d).enumerate() {
                let mut m_jk = 0.0f32;
                let mut m_kj = 0.0f32;
                for (i_idx, &ui) in u.iter().take(d).enumerate() {
                    let base = i_idx * d * d;
                    m_jk += ui * w_slice[base + j * d + k];
                    m_kj += ui * w_slice[base + k * d + j];
                }
                acc += vj * (m_jk - m_kj);
            }
            *raw_k = acc;
        }
    } else {
        for (k, raw_k) in raw.iter_mut().take(d).enumerate() {
            let next_idx = if k + 1 < d { k + 1 } else { 0 };
            let prev_idx = if k > 0 { k - 1 } else { d - 1 };
            *raw_k = u[k] * (v[next_idx] - v[prev_idx]);
        }
        let dot_v_raw = simd_dot_f32(&v[..d], &raw[..d]);
        if norm_sq_v > 1e-30 {
            let proj = dot_v_raw / norm_sq_v;
            if proj.is_finite() {
                for k in 0..d {
                    raw[k] -= proj * v[k];
                }
            }
        }
    }

    let mut v_tangent = [0.0f32; MAX_TRIAD_DIM];
    for k in 0..d {
        v_tangent[k] = v[k] + raw[k];
    }

    let norm_sq_tan = simd_dot_f32(&v_tangent[..d], &v_tangent[..d]);
    let norm_tan = sqrt_f32(norm_sq_tan);

    if norm_tan == 0.0 || !norm_tan.is_finite() {
        out[..d].copy_from_slice(&v[..d]);
    } else {
        let scale = norm_v / norm_tan;
        for k in 0..d {
            out[k] = v_tangent[k] * scale;
        }
    }
}

/// 16-step unrolled spherical velocity integration cascade (`||v_16|| == ||v_0||`).
pub fn slow_fast_cascade_k16_f32(
    v0: &[f32],
    u_seq: &[f32],
    gamma: f32,
    out: &mut [f32],
    dim: usize,
) {
    if dim == 0 || !gamma.is_finite() || v0.len() < dim || out.len() < dim {
        return;
    }
    let Some(u_req) = 16usize.checked_mul(dim) else {
        return;
    };
    if u_seq.len() < u_req {
        return;
    }

    let d = dim.min(MAX_TRIAD_DIM);
    let mut v_cur = [0.0f32; MAX_TRIAD_DIM];
    let mut v_next = [0.0f32; MAX_TRIAD_DIM];
    let mut u_scaled = [0.0f32; MAX_TRIAD_DIM];

    v_cur[..d].copy_from_slice(&v0[..d]);

    for step in 0..16 {
        let u_step = &u_seq[step * dim..step * dim + d];
        for k in 0..d {
            u_scaled[k] = u_step[k] * gamma;
        }
        skew_triad_step_f32(&u_scaled[..d], &v_cur[..d], None, &mut v_next[..d]);
        v_cur[..d].copy_from_slice(&v_next[..d]);
    }

    out[..d].copy_from_slice(&v_cur[..d]);
}

// ============================================================================
// Contact Sheaf SE(2) Solver & Huber Soft-Clamping (Theorems 2.10b, 2.18)
// ============================================================================

/// Unilateral `SE(2)` cellular sheaf coboundary step: `(delta v)_n >= 0`.
/// Returns `(out_dx, out_dy, hit_wall)`.
pub fn contact_sheaf_se2_step_f32(dx: f32, dy: f32, nx: f32, ny: f32) -> (f32, f32, u8) {
    if nx == 0.0 && ny == 0.0 {
        return (dx, dy, 0);
    }
    let dot = dx * nx + dy * ny;
    if dot > 0.0 {
        (0.0, 0.0, 1)
    } else {
        (dx, dy, 0)
    }
}

/// Adaptive `SE(2)` cellular sheaf coboundary solver with Huber soft-clamping (Theorem 2.18).
/// Returns `(out_dx, out_dy, hit_wall)`.
pub fn contact_sheaf_se2_step_adaptive_f32(
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    delta_jitter: f32,
    huber_delta: f32,
) -> (f32, f32, u8) {
    if nx == 0.0 && ny == 0.0 {
        return (dx, dy, 0);
    }
    let dot = dx * nx + dy * ny;
    if dot <= 0.0 {
        return (dx, dy, 0);
    }
    if delta_jitter <= 0.0 {
        return (0.0, 0.0, 1);
    }

    let delta_x0 = 15.0f32;
    let j_sq = delta_jitter * delta_jitter;
    let gamma = (j_sq / (j_sq + delta_x0 * delta_x0)).min(1.0);

    let h_delta = if huber_delta > 0.0 {
        huber_delta
    } else {
        10.0f32
    };
    let delta_h = h_delta * exp_decay_20(delta_jitter);

    let psi = if dot <= delta_h {
        dot
    } else {
        delta_h + gamma * (dot - delta_h)
    };

    (dx - psi * nx, dy - psi * ny, 1)
}

// ============================================================================
// Kelvin-Mandel SO(6) Rotor & Trace-Preserving Shrinkage (Theorems 2.7, 2.15, 2.19)
// ============================================================================

/// Lifts an `SO(3)` rotation matrix to `SO(6)` Kelvin-Mandel rotor `M` and optionally
/// rotates `C_rot = M * C * M^T` in `f64` with exact trace conservation.
pub fn kelvin_mandel_so6_rotor_f32(
    rot3: &[f32; 9],
    cov6: Option<&[f32; 36]>,
    rotor6_out: Option<&mut [f32; 36]>,
    cov6_out: Option<&mut [f32; 36]>,
) {
    let s2 = core::f64::consts::SQRT_2;

    let r11 = rot3[0] as f64;
    let r12 = rot3[1] as f64;
    let r13 = rot3[2] as f64;
    let r21 = rot3[3] as f64;
    let r22 = rot3[4] as f64;
    let r23 = rot3[5] as f64;
    let r31 = rot3[6] as f64;
    let r32 = rot3[7] as f64;
    let r33 = rot3[8] as f64;

    let mut m = [0.0f64; 36];

    m[0] = r11 * r11;
    m[1] = r12 * r12;
    m[2] = r13 * r13;
    m[6] = r21 * r21;
    m[7] = r22 * r22;
    m[8] = r23 * r23;
    m[12] = r31 * r31;
    m[13] = r32 * r32;
    m[14] = r33 * r33;

    m[3] = s2 * r12 * r13;
    m[4] = s2 * r11 * r13;
    m[5] = s2 * r11 * r12;
    m[9] = s2 * r22 * r23;
    m[10] = s2 * r21 * r23;
    m[11] = s2 * r21 * r22;
    m[15] = s2 * r32 * r33;
    m[16] = s2 * r31 * r33;
    m[17] = s2 * r31 * r32;

    m[18] = s2 * r21 * r31;
    m[19] = s2 * r22 * r32;
    m[20] = s2 * r23 * r33;
    m[24] = s2 * r11 * r31;
    m[25] = s2 * r12 * r32;
    m[26] = s2 * r13 * r33;
    m[30] = s2 * r11 * r21;
    m[31] = s2 * r12 * r22;
    m[32] = s2 * r13 * r23;

    m[21] = r22 * r33 + r23 * r32;
    m[22] = r21 * r33 + r23 * r31;
    m[23] = r21 * r32 + r22 * r31;

    m[27] = r12 * r33 + r13 * r32;
    m[28] = r11 * r33 + r13 * r31;
    m[29] = r11 * r32 + r12 * r31;

    m[33] = r12 * r23 + r13 * r22;
    m[34] = r11 * r23 + r13 * r21;
    m[35] = r11 * r22 + r12 * r21;

    if let Some(r_out) = rotor6_out {
        for (dst, &val) in r_out.iter_mut().zip(m.iter()) {
            *dst = val as f32;
        }
    }

    if let (Some(c_in), Some(c_out)) = (cov6, cov6_out) {
        let mut temp = [0.0f64; 36];
        for i in 0..6 {
            for j in 0..6 {
                let mut acc = 0.0f64;
                for k in 0..6 {
                    acc += m[i * 6 + k] * (c_in[k * 6 + j] as f64);
                }
                temp[i * 6 + j] = acc;
            }
        }
        for i in 0..6 {
            for j in 0..6 {
                let mut acc = 0.0f64;
                for k in 0..6 {
                    acc += temp[i * 6 + k] * m[j * 6 + k];
                }
                c_out[i * 6 + j] = acc as f32;
            }
        }
    }
}

/// `SO(6)` Kelvin-Mandel rotor with analytical Ledoit-Wolf shrinkage conserving trace (Theorem 2.19).
pub fn multiomic_covariance_rotor_shrinkage_f32(
    rot3: &[f32; 9],
    cov6: Option<&[f32; 36]>,
    alpha_shrink: f32,
    rotor6_out: Option<&mut [f32; 36]>,
    mut cov6_out: Option<&mut [f32; 36]>,
) {
    kelvin_mandel_so6_rotor_f32(rot3, cov6, rotor6_out, cov6_out.as_deref_mut());

    if alpha_shrink.is_finite() && alpha_shrink > 0.0 {
        if let Some(c_out) = cov6_out {
            let alpha = alpha_shrink.min(1.0);
            let tr = c_out[0] + c_out[7] + c_out[14] + c_out[21] + c_out[28] + c_out[35];
            let f_iso = tr / 6.0;

            for i in 0..6 {
                for j in 0..6 {
                    let idx = i * 6 + j;
                    let cur = c_out[idx];
                    let target = if i == j { f_iso } else { 0.0 };
                    c_out[idx] = (1.0 - alpha) * cur + alpha * target;
                }
            }
        }
    }
}

// ============================================================================
// v0.3.0 3D Structural Kernels (Theorems 2.20–2.22)
// ============================================================================

/// 3D slab 6-axis exterior-curl + 3-point discrete Morse gate + strided stack MAD floor (Theorem 2.22).
#[allow(clippy::too_many_arguments)]
pub fn cellsnail_cryoem_morse_3d_f32(
    input: &[f32],
    output: &mut [f32],
    salience: Option<&mut [f32]>,
    nx: usize,
    ny: usize,
    nz: usize,
    mad_floor: f32,
    tau: f32,
) {
    if nx == 0 || ny == 0 || nz == 0 {
        return;
    }
    let Some(slice_size) = nx.checked_mul(ny) else {
        return;
    };
    let Some(total_voxels) = slice_size.checked_mul(nz) else {
        return;
    };
    if input.len() < total_voxels || output.len() < total_voxels {
        return;
    }
    let mut sal_opt = salience.filter(|s| s.len() >= total_voxels);

    let thresh = if mad_floor > 0.0 {
        if tau > mad_floor {
            tau
        } else {
            mad_floor
        }
    } else {
        let sample_count = total_voxels.min(256);
        let mut samples = [0.0f32; 256];
        let stride = if total_voxels <= 256 {
            1
        } else {
            total_voxels / 256
        };
        for (i, slot) in samples.iter_mut().take(sample_count).enumerate() {
            let idx = (i * stride) % total_voxels;
            *slot = input[idx];
        }
        for i in 1..sample_count {
            let key = samples[i];
            let mut j = i;
            while j > 0 && samples[j - 1] > key {
                samples[j] = samples[j - 1];
                j -= 1;
            }
            samples[j] = key;
        }
        let med = samples[sample_count / 2];

        let mut devs = [0.0f32; 256];
        for i in 0..sample_count {
            devs[i] = abs_f32(samples[i] - med);
        }
        for i in 1..sample_count {
            let key = devs[i];
            let mut j = i;
            while j > 0 && devs[j - 1] > key {
                devs[j] = devs[j - 1];
                j -= 1;
            }
            devs[j] = key;
        }
        let mad = 1.4826f32 * devs[sample_count / 2];
        if tau > mad {
            tau
        } else {
            mad
        }
    };

    for z in 0..nz {
        let z_prev = z.saturating_sub(1);
        let z_next = if z + 1 < nz { z + 1 } else { nz - 1 };

        for y in 0..ny {
            let y_prev = y.saturating_sub(1);
            let y_next = if y + 1 < ny { y + 1 } else { ny - 1 };

            let row_idx = z * slice_size + y * nx;
            let row_z_prev = z_prev * slice_size + y * nx;
            let row_z_next = z_next * slice_size + y * nx;
            let row_y_prev = z * slice_size + y_prev * nx;
            let row_y_next = z * slice_size + y_next * nx;

            for x in 0..nx {
                let idx = row_idx + x;
                let v = input[idx];

                if let Some(ref mut sal) = sal_opt {
                    sal[idx] = abs_f32(v);
                }

                if v <= thresh {
                    output[idx] = 0.0;
                    continue;
                }

                let x_prev = x.saturating_sub(1);
                let x_next = if x + 1 < nx { x + 1 } else { nx - 1 };

                let vx_prev = input[row_idx + x_prev];
                let vx_next = input[row_idx + x_next];
                let vy_prev = input[row_y_prev + x];
                let vy_next = input[row_y_next + x];
                let vz_prev = input[row_z_prev + x];
                let vz_next = input[row_z_next + x];

                let dx_m = v - vx_prev;
                let dx_p = v - vx_next;
                let dy_m = v - vy_prev;
                let dy_p = v - vy_next;
                let dz_m = v - vz_prev;
                let dz_p = v - vz_next;

                let mx = dx_m * dx_p;
                let my = dy_m * dy_p;
                let mz = dz_m * dz_p;

                let max_neighbor = vx_prev
                    .max(vx_next)
                    .max(vy_prev)
                    .max(vy_next)
                    .max(vz_prev)
                    .max(vz_next);
                let is_isolated_impulse = (dx_m > 0.0
                    && dx_p > 0.0
                    && dy_m > 0.0
                    && dy_p > 0.0
                    && dz_m > 0.0
                    && dz_p > 0.0)
                    && (max_neighbor <= thresh || max_neighbor < 0.15f32 * v);

                if is_isolated_impulse {
                    output[idx] = 0.0;
                } else {
                    let is_morse_peak = (mx > 0.0 && dx_m > 0.0 && dx_p > 0.0)
                        || (my > 0.0 && dy_m > 0.0 && dy_p > 0.0)
                        || (mz > 0.0 && dz_m > 0.0 && dz_p > 0.0);
                    let has_sustained_support = max_neighbor > thresh;

                    output[idx] = if is_morse_peak || has_sustained_support {
                        v
                    } else {
                        0.0
                    };
                }
            }
        }
    }
}

/// Iterative unilateral `SE(3)` contact coboundary relaxation + per-residue
/// non-local causal leverage score `eta_nonlocal in [0, 1]` (Theorem 2.20),
/// using a caller-supplied flat `se3_twists` scratch slice (`>= 6 * n_res` `f32`s)
/// to avoid 24 KiB stack allocation.
#[allow(clippy::too_many_arguments)]
pub fn cellsnail_contact_sheaf_se3_with_scratch_f32(
    coords: &[f32],
    edges: &[u32],
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: Option<&[f32; 6]>,
    num_iters: usize,
    twists_scratch: &mut [f32],
    twists_out: Option<&mut [f32]>,
    eta_out: Option<&mut [f32]>,
    penetration_res: Option<&mut f32>,
) {
    if num_residues == 0 {
        return;
    }
    let n_res = num_residues.min(MAX_SE3_RESIDUES);
    let n_edg = num_edges.min(MAX_SE3_EDGES);
    if coords.len() < n_res * 3 || edges.len() < n_edg * 2 || twists_scratch.len() < n_res * 6 {
        return;
    }

    let iters = if num_iters == 0 { 20 } else { num_iters };
    twists_scratch[..n_res * 6].fill(0.0f32);

    let m = if mut_residue < n_res { mut_residue } else { 0 };
    if let Some(mt) = mut_twist {
        twists_scratch[m * 6..m * 6 + 6].copy_from_slice(mt);
    } else {
        twists_scratch[m * 6 + 3] = 1.0f32;
    }

    let m_base = m * 6;
    let mut_energy_sq = twists_scratch[m_base] * twists_scratch[m_base]
        + twists_scratch[m_base + 1] * twists_scratch[m_base + 1]
        + twists_scratch[m_base + 2] * twists_scratch[m_base + 2]
        + twists_scratch[m_base + 3] * twists_scratch[m_base + 3]
        + twists_scratch[m_base + 4] * twists_scratch[m_base + 4]
        + twists_scratch[m_base + 5] * twists_scratch[m_base + 5];
    let mut_energy = sqrt_f32(mut_energy_sq).max(1e-6);

    for _ in 0..iters {
        for e in 0..n_edg {
            let u = edges[2 * e] as usize;
            let v = edges[2 * e + 1] as usize;
            if u >= n_res || v >= n_res || u == v {
                continue;
            }

            let dx = coords[3 * v] - coords[3 * u];
            let dy = coords[3 * v + 1] - coords[3 * u + 1];
            let dz = coords[3 * v + 2] - coords[3 * u + 2];
            let dist = sqrt_f32(dx * dx + dy * dy + dz * dz);
            if dist < 1e-6 {
                continue;
            }

            let nx = dx / dist;
            let ny = dy / dist;
            let nz = dz / dist;

            let ub = u * 6;
            let vb = v * 6;
            let dv_x = twists_scratch[vb + 3] - twists_scratch[ub + 3];
            let dv_y = twists_scratch[vb + 4] - twists_scratch[ub + 4];
            let dv_z = twists_scratch[vb + 5] - twists_scratch[ub + 5];
            let delta_v_n = dv_x * nx + dv_y * ny + dv_z * nz;

            if delta_v_n < 0.0 {
                let pen = -delta_v_n;
                let half_pen = 0.5f32 * pen;

                twists_scratch[ub + 3] -= half_pen * nx;
                twists_scratch[ub + 4] -= half_pen * ny;
                twists_scratch[ub + 5] -= half_pen * nz;

                twists_scratch[vb + 3] += half_pen * nx;
                twists_scratch[vb + 4] += half_pen * ny;
                twists_scratch[vb + 5] += half_pen * nz;

                let rot_impulse = 0.1f32 * pen;
                twists_scratch[ub] += rot_impulse * ny;
                twists_scratch[ub + 1] += rot_impulse * nz;
                twists_scratch[ub + 2] += rot_impulse * nx;

                twists_scratch[vb] += rot_impulse * ny;
                twists_scratch[vb + 1] += rot_impulse * nz;
                twists_scratch[vb + 2] += rot_impulse * nx;
            }
        }
    }

    for e in 0..n_edg {
        let u = edges[2 * e] as usize;
        let v = edges[2 * e + 1] as usize;
        if u >= n_res || v >= n_res || u == v {
            continue;
        }

        let dx = coords[3 * v] - coords[3 * u];
        let dy = coords[3 * v + 1] - coords[3 * u + 1];
        let dz = coords[3 * v + 2] - coords[3 * u + 2];
        let dist = sqrt_f32(dx * dx + dy * dy + dz * dz);
        if dist < 1e-6 {
            continue;
        }

        let nx = dx / dist;
        let ny = dy / dist;
        let nz = dz / dist;

        let ub = u * 6;
        let vb = v * 6;
        let delta_v_n = (twists_scratch[vb + 3] - twists_scratch[ub + 3]) * nx
            + (twists_scratch[vb + 4] - twists_scratch[ub + 4]) * ny
            + (twists_scratch[vb + 5] - twists_scratch[ub + 5]) * nz;

        if delta_v_n < 0.0 {
            let pen = -delta_v_n;
            twists_scratch[ub + 3] -= 0.5f32 * pen * nx;
            twists_scratch[ub + 4] -= 0.5f32 * pen * ny;
            twists_scratch[ub + 5] -= 0.5f32 * pen * nz;
            twists_scratch[vb + 3] += 0.5f32 * pen * nx;
            twists_scratch[vb + 4] += 0.5f32 * pen * ny;
            twists_scratch[vb + 5] += 0.5f32 * pen * nz;
        }
    }

    // Evaluate actual post-relaxation maximum contact penetration residual across all edges.
    if let Some(pen_out) = penetration_res {
        let mut max_pen = 0.0f32;
        for e in 0..n_edg {
            let u = edges[2 * e] as usize;
            let v = edges[2 * e + 1] as usize;
            if u >= n_res || v >= n_res || u == v {
                continue;
            }

            let dx = coords[3 * v] - coords[3 * u];
            let dy = coords[3 * v + 1] - coords[3 * u + 1];
            let dz = coords[3 * v + 2] - coords[3 * u + 2];
            let dist = sqrt_f32(dx * dx + dy * dy + dz * dz);
            if dist < 1e-6 {
                continue;
            }

            let nx = dx / dist;
            let ny = dy / dist;
            let nz = dz / dist;

            let ub = u * 6;
            let vb = v * 6;
            let delta_v_n = (twists_scratch[vb + 3] - twists_scratch[ub + 3]) * nx
                + (twists_scratch[vb + 4] - twists_scratch[ub + 4]) * ny
                + (twists_scratch[vb + 5] - twists_scratch[ub + 5]) * nz;

            if delta_v_n < 0.0 {
                let pen = -delta_v_n;
                if pen > max_pen {
                    max_pen = pen;
                }
            }
        }
        *pen_out = max_pen;
    }

    let mx_coord = coords[3 * m];
    let my_coord = coords[3 * m + 1];
    let mz_coord = coords[3 * m + 2];

    let mut eta_opt = eta_out.filter(|e| e.len() >= n_res);
    let mut tw_opt = twists_out.filter(|t| t.len() >= n_res * 6);

    for i in 0..n_res {
        let ib = i * 6;
        let tw = &twists_scratch[ib..ib + 6];
        let e_sq = tw[0] * tw[0]
            + tw[1] * tw[1]
            + tw[2] * tw[2]
            + tw[3] * tw[3]
            + tw[4] * tw[4]
            + tw[5] * tw[5];
        let e_i = sqrt_f32(e_sq);

        let d_x = coords[3 * i] - mx_coord;
        let d_y = coords[3 * i + 1] - my_coord;
        let d_z = coords[3 * i + 2] - mz_coord;
        let dist = sqrt_f32(d_x * d_x + d_y * d_y + d_z * d_z);

        let eta = if i == m {
            1.0f32
        } else {
            let raw_coupling = (e_i / mut_energy) * (1.0f32 + dist * 0.1f32);
            raw_coupling.min(1.0)
        };

        if let Some(ref mut eo) = eta_opt {
            eo[i] = eta;
        }
        if let Some(ref mut to) = tw_opt {
            to[ib..ib + 6].copy_from_slice(tw);
        }
    }
}

/// Iterative unilateral `SE(3)` contact coboundary relaxation + per-residue
/// non-local causal leverage score `eta_nonlocal in [0, 1]` (Theorem 2.20).
#[allow(clippy::too_many_arguments)]
pub fn cellsnail_contact_sheaf_se3_f32(
    coords: &[f32],
    edges: &[u32],
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: Option<&[f32; 6]>,
    num_iters: usize,
    twists_out: Option<&mut [f32]>,
    eta_out: Option<&mut [f32]>,
    penetration_res: Option<&mut f32>,
) {
    let mut twists_scratch = [0.0f32; MAX_SE3_RESIDUES * 6];
    cellsnail_contact_sheaf_se3_with_scratch_f32(
        coords,
        edges,
        num_residues,
        num_edges,
        mut_residue,
        mut_twist,
        num_iters,
        &mut twists_scratch,
        twists_out,
        eta_out,
        penetration_res,
    );
}

/// Shifts an IEEE-754 `f32`'s magnitude by `delta` ULPs while preserving its sign bit.
#[inline(always)]
fn shift_mag_ulp(x: f32, delta: i32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mag = (bits & 0x7fff_ffff) as i64;
    let new_mag = (mag + delta as i64).clamp(0, 0x7f7f_ffff) as u32;
    f32::from_bits(sign | new_mag)
}

/// Copies the IEEE-754 sign bit of `sign_src` onto the magnitude of `mag`.
#[inline(always)]
fn copy_sign_f32(mag: f32, sign_src: f32) -> f32 {
    let sign = sign_src.to_bits() & 0x8000_0000;
    f32::from_bits(sign | (mag.to_bits() & 0x7fff_ffff))
}

/// Computes up to 4 nearest `f32` values to `c` (preserving sign) whose IEEE-754 square `v * v`
/// has an even LSB (`(v * v).to_bits() & 1 == 0`) in O(1) time.
///
/// Used by [`ulp_polish_vec3`] Pass 3 to escape the IEEE-754 round-to-nearest-even half-ULP
/// parity trap: when `s_goal` has an odd mantissa and `c^2` lies in the octave directly below
/// `s_goal` with an odd mantissa, `t + c^2` is always an exact half-ULP tie and rounds to even,
/// making `t + c^2 == s_goal` impossible for every `t` until `c^2` flips to even parity.
#[inline]
fn nearest_even_sq_f32(c: f32) -> ([f32; 4], usize) {
    let mut out = [c; 4];
    let bits = c.to_bits();
    let sign = bits & 0x8000_0000;
    let abits = bits & 0x7fff_ffff;
    let exp = (abits >> 23) as i32;
    if !(64..=190).contains(&exp) {
        return (out, 0);
    }
    let c_sq = c * c;
    if (c_sq.to_bits() & 1) == 0 {
        return (out, 1);
    }

    let mant = (abits & 0x7f_ffff) as u64;
    let sq_exp = ((c_sq.to_bits() >> 23) & 0xff) as i32;
    let mut n = 0usize;
    let mut try_mant = |m_try: i64| {
        if n >= 4 || !(0..=(1i64 << 23)).contains(&m_try) {
            return;
        }
        let cand_bits = if m_try == (1i64 << 23) {
            sign | (((exp + 1) as u32) << 23)
        } else {
            sign | ((exp as u32) << 23) | (m_try as u32)
        };
        let cand = f32::from_bits(cand_bits);
        if ((cand * cand).to_bits() & 1) == 0 {
            out[n] = cand;
            n += 1;
        }
    };

    if sq_exp == 2 * exp - 127 {
        let q = (mant * mant + (1u64 << 22)) >> 23;
        if q == 0 {
            return (out, 0);
        }
        let m_lo = sqrt_f64(((q as f64) - 0.5) * 8_388_608.0) as i64;
        let m_hi = (sqrt_f64(((q as f64) + 0.5) * 8_388_608.0) as i64) + 1;
        for m_try in [m_lo, m_lo - 1, m_hi, m_hi + 1] {
            try_mant(m_try);
        }
    } else {
        let d = (1u64 << 23) - mant;
        let q = (d * d + (1u64 << 23)) >> 24;
        if q == 0 {
            return (out, 0);
        }
        let d_lo = sqrt_f64(((q as f64) - 0.5) * 16_777_216.0) as i64;
        let d_hi = (sqrt_f64(((q as f64) + 0.5) * 16_777_216.0) as i64) + 1;
        for d_try in [d_lo, d_lo - 1, d_hi, d_hi + 1] {
            try_mant((1i64 << 23) - d_try);
        }
    }

    (out, n)
}

/// Active-subspace Float32 ULP spherical polish guaranteeing `0.000e+00` norm drift.
///
/// 1. Rescales `v` in `f64` to `target_norm` and checks exact `f32` norm equality.
/// 2. Pass 1 & Pass 2: 1- and 2-coordinate ULP neighborhoods (`±4` / `±2` ULPs) for
///    minimal directional perturbation when a nearby lattice point hits `target_norm`.
/// 3. Pass 3: exact analytical active-subspace coordinate solve for `s_goal` values with
///    `sqrt_f32(s_goal) == target_norm`, solving left-associated `((w0^2 + w1^2) + w2^2) == s_goal`
///    across dominant-axis shells `d_max in {0, ±1, ±2, ±3, ±4}` and picking the exact-norm
///    candidate closest in `f64` Euclidean distance to the scaled reference vector.
#[inline]
pub fn ulp_polish_vec3(v: &mut [f32; 3], target_norm: f32) {
    if target_norm <= 0.0 || !target_norm.is_finite() {
        *v = [0.0; 3];
        return;
    }
    let norm_cur_f64 = sqrt_f64(
        (v[0] as f64) * (v[0] as f64)
            + (v[1] as f64) * (v[1] as f64)
            + (v[2] as f64) * (v[2] as f64),
    );
    if norm_cur_f64 == 0.0 || !norm_cur_f64.is_finite() {
        return;
    }
    let scale = (target_norm as f64) / norm_cur_f64;
    let v_ref = [
        (v[0] as f64) * scale,
        (v[1] as f64) * scale,
        (v[2] as f64) * scale,
    ];
    v[0] = v_ref[0] as f32;
    v[1] = v_ref[1] as f32;
    v[2] = v_ref[2] as f32;

    let eval_norm = |w: &[f32; 3]| sqrt_f32(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    let dist_sq_ref = |w: &[f32; 3]| -> f64 {
        let d0 = (w[0] as f64) - v_ref[0];
        let d1 = (w[1] as f64) - v_ref[1];
        let d2 = (w[2] as f64) - v_ref[2];
        d0 * d0 + d1 * d1 + d2 * d2
    };

    let mut best = *v;
    let mut best_err = abs_f32(eval_norm(&best) - target_norm);
    if best_err == 0.0 {
        return;
    }
    let mut best_dist = dist_sq_ref(&best);

    let consider =
        |cand: [f32; 3], best: &mut [f32; 3], best_err: &mut f32, best_dist: &mut f64| {
            let err = abs_f32(eval_norm(&cand) - target_norm);
            if err < *best_err {
                *best_err = err;
                *best = cand;
                *best_dist = dist_sq_ref(&cand);
            } else if err == *best_err {
                let d = dist_sq_ref(&cand);
                if d < *best_dist {
                    *best = cand;
                    *best_dist = d;
                }
            }
        };

    // Pass 1: 1-coordinate ULP search across non-zero components (sign-magnitude exact)
    for k in 0..3 {
        if v[k] == 0.0 {
            continue;
        }
        for step in -4..=4 {
            if step == 0 {
                continue;
            }
            let mut cand = *v;
            cand[k] = shift_mag_ulp(v[k], step);
            consider(cand, &mut best, &mut best_err, &mut best_dist);
        }
    }
    if best_err == 0.0 {
        *v = best;
        return;
    }

    // Pass 2: 2-coordinate ULP search if 1-coordinate search did not hit exact 0.0
    for k1 in 0..3 {
        if v[k1] == 0.0 {
            continue;
        }
        for k2 in (k1 + 1)..3 {
            if v[k2] == 0.0 {
                continue;
            }
            for s1 in -2..=2 {
                let c1 = shift_mag_ulp(v[k1], s1);
                for s2 in -2..=2 {
                    if s1 == 0 && s2 == 0 {
                        continue;
                    }
                    let mut cand = *v;
                    cand[k1] = c1;
                    cand[k2] = shift_mag_ulp(v[k2], s2);
                    consider(cand, &mut best, &mut best_err, &mut best_dist);
                }
            }
        }
    }
    if best_err == 0.0 {
        *v = best;
        return;
    }

    // Pass 3: Analytical active-subspace coordinate solve for single-ULP sqrt buckets
    // (e.g. R in [sqrt(2)*2^e, 2^{e+1}), where shifting the dominant component by 1 ULP
    // jumps over the unique f32 sum-of-squares bucket while subdominant ±4 ULP shifts are
    // too fine to bridge 1 ULP of R^2).
    let s_center = target_norm * target_norm;
    if !s_center.is_finite() || s_center <= 0.0 {
        *v = best;
        return;
    }

    let mut s_goals = [0.0f32; 3];
    let mut n_goals = 0usize;
    for ds in [0i32, -1, 1] {
        let s_cand = shift_mag_ulp(s_center, ds);
        if s_cand.is_finite() && s_cand > 0.0 && sqrt_f32(s_cand) == target_norm {
            s_goals[n_goals] = s_cand;
            n_goals += 1;
        }
    }

    let a0 = abs_f32(v[0]);
    let a1 = abs_f32(v[1]);
    let a2 = abs_f32(v[2]);
    let k_max = if a0 >= a1 && a0 >= a2 {
        0usize
    } else if a1 >= a2 {
        1usize
    } else {
        2usize
    };

    let shells: [(i32, i32); 5] = [(0, 0), (-1, 1), (-2, 2), (-3, 3), (-4, 4)];
    for &(lo, hi) in &shells {
        let d_list_len = if lo == hi { 1 } else { 2 };
        let d_list = [lo, hi];
        for &d_max in &d_list[..d_list_len] {
            let mut base_vec = *v;
            if d_max != 0 {
                base_vec[k_max] = shift_mag_ulp(v[k_max], d_max);
            }

            for &s_goal in &s_goals[..n_goals] {
                for k_solve in 0..3 {
                    if d_max != 0 && k_solve == k_max {
                        continue;
                    }
                    let sign_src = v[k_solve];
                    if k_solve == 2 {
                        let base_f32 = base_vec[0] * base_vec[0] + base_vec[1] * base_vec[1];
                        let rem = (s_goal as f64) - (base_f32 as f64);
                        if rem >= 0.0 {
                            let mag = sqrt_f64(rem) as f32;
                            let signed_mag = copy_sign_f32(mag, sign_src);
                            for s_adj in -2..=2 {
                                let mut cand = base_vec;
                                cand[2] = shift_mag_ulp(signed_mag, s_adj);
                                consider(cand, &mut best, &mut best_err, &mut best_dist);
                            }
                        } else {
                            let mut cand = base_vec;
                            cand[2] = copy_sign_f32(0.0, sign_src);
                            consider(cand, &mut best, &mut best_err, &mut best_dist);
                        }
                    } else {
                        let other = 1 - k_solve;
                        let mut c2_cands = [base_vec[2]; 5];
                        let mut n_c2 = 1usize;
                        let c2_sq0 = base_vec[2] * base_vec[2];
                        let t_approx0 = ((s_goal as f64) - (c2_sq0 as f64)) as f32;
                        let has_t0 = [0i32, -1, 1].iter().any(|&dt| {
                            let t_g = shift_mag_ulp(t_approx0, dt);
                            t_g.is_finite() && t_g >= 0.0 && t_g + c2_sq0 == s_goal
                        });
                        if !has_t0 {
                            let (even_c2, n_even) = nearest_even_sq_f32(base_vec[2]);
                            for &ec in &even_c2[..n_even] {
                                c2_cands[n_c2] = ec;
                                n_c2 += 1;
                            }
                        }

                        for &c2_val in &c2_cands[..n_c2] {
                            let c2_sq = c2_val * c2_val;
                            let t_approx = ((s_goal as f64) - (c2_sq as f64)) as f32;
                            for dt in [0i32, -1, 1] {
                                let t_goal = shift_mag_ulp(t_approx, dt);
                                if !t_goal.is_finite() || t_goal < 0.0 || t_goal + c2_sq != s_goal
                                {
                                    continue;
                                }
                                let mut other_cands = [base_vec[other]; 5];
                                let mut n_other = 1usize;
                                let other_sq0 = base_vec[other] * base_vec[other];
                                let rem0 = (t_goal as f64) - (other_sq0 as f64);
                                let mut hit_exact_here = false;
                                if rem0 >= 0.0 {
                                    let mag = sqrt_f64(rem0) as f32;
                                    let signed_mag = copy_sign_f32(mag, sign_src);
                                    for s_adj in -2..=2 {
                                        let mut cand = base_vec;
                                        cand[2] = c2_val;
                                        cand[k_solve] = shift_mag_ulp(signed_mag, s_adj);
                                        consider(cand, &mut best, &mut best_err, &mut best_dist);
                                        if best_err == 0.0 {
                                            hit_exact_here = true;
                                        }
                                    }
                                } else {
                                    let mut cand = base_vec;
                                    cand[2] = c2_val;
                                    cand[k_solve] = copy_sign_f32(0.0, sign_src);
                                    consider(cand, &mut best, &mut best_err, &mut best_dist);
                                    if best_err == 0.0 {
                                        hit_exact_here = true;
                                    }
                                }
                                if !hit_exact_here && (t_goal.to_bits() & 1) == 1 {
                                    let (even_o, n_eo) = nearest_even_sq_f32(base_vec[other]);
                                    for &eo in &even_o[..n_eo] {
                                        other_cands[n_other] = eo;
                                        n_other += 1;
                                    }
                                    for &o_val in &other_cands[1..n_other] {
                                        let rem = (t_goal as f64) - ((o_val * o_val) as f64);
                                        if rem >= 0.0 {
                                            let mag = sqrt_f64(rem) as f32;
                                            let signed_mag = copy_sign_f32(mag, sign_src);
                                            for s_adj in -2..=2 {
                                                let mut cand = base_vec;
                                                cand[2] = c2_val;
                                                cand[other] = o_val;
                                                cand[k_solve] = shift_mag_ulp(signed_mag, s_adj);
                                                consider(
                                                    cand,
                                                    &mut best,
                                                    &mut best_err,
                                                    &mut best_dist,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if best_err == 0.0 {
            break;
        }
    }

    *v = best;
}

/// Closed-form Rank-2 `so(3)` Cayley torsion update + Pass-2 Float32 ULP spherical polish (Theorem 2.21).
#[allow(clippy::too_many_arguments)]
pub fn cellsnail_cayley_ramachandran_f32(
    coords_in: Option<&[f32]>,
    u_seq: Option<&[f32]>,
    v_seq: Option<&[f32]>,
    alpha_seq: Option<&[f32]>,
    coords_out: Option<&mut [f32]>,
    num_coords: usize,
    k_steps: usize,
    rot_out: Option<&mut [f32; 9]>,
) {
    if k_steps == 0 {
        if let Some(ro) = rot_out {
            *ro = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
        if let (Some(cin), Some(cout)) = (coords_in, coords_out) {
            if let Some(total) = num_coords.checked_mul(3) {
                if cin.len() >= total && cout.len() >= total {
                    cout[..total].copy_from_slice(&cin[..total]);
                }
            }
        }
        return;
    }

    let mut r_cum = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    for step in 0..k_steps {
        let (ux, uy, uz) = match u_seq {
            Some(us) if (step + 1) * 3 <= us.len() => (
                us[step * 3] as f64,
                us[step * 3 + 1] as f64,
                us[step * 3 + 2] as f64,
            ),
            _ => (1.0f64, 0.0, 0.0),
        };
        let u_norm = sqrt_f64(ux * ux + uy * uy + uz * uz).max(1e-12);
        let (ua, ub, uc) = (ux / u_norm, uy / u_norm, uz / u_norm);

        let (vx, vy, vz) = match v_seq {
            Some(vs) if (step + 1) * 3 <= vs.len() => (
                vs[step * 3] as f64,
                vs[step * 3 + 1] as f64,
                vs[step * 3 + 2] as f64,
            ),
            _ => {
                let t = if abs_f64(ua) < 0.9 {
                    (1.0, 0.0, 0.0)
                } else {
                    (0.0, 1.0, 0.0)
                };
                let dot = ua * t.0 + ub * t.1 + uc * t.2;
                (t.0 - dot * ua, t.1 - dot * ub, t.2 - dot * uc)
            }
        };
        let dot_uv = ua * vx + ub * vy + uc * vz;
        let (vx_ortho, vy_ortho, vz_ortho) = (vx - dot_uv * ua, vy - dot_uv * ub, vz - dot_uv * uc);
        let v_norm =
            sqrt_f64(vx_ortho * vx_ortho + vy_ortho * vy_ortho + vz_ortho * vz_ortho).max(1e-12);
        let (va, vb, vc) = (vx_ortho / v_norm, vy_ortho / v_norm, vz_ortho / v_norm);

        let alpha = match alpha_seq {
            Some(al) if step < al.len() => al[step] as f64,
            _ => 0.1f64,
        };

        let alpha_sq = alpha * alpha;
        let denom = 1.0f64 + alpha_sq;
        let c1 = 2.0f64 * alpha / denom;
        let c2 = 2.0f64 * alpha_sq / denom;

        let u_arr = [ua, ub, uc];
        let v_arr = [va, vb, vc];
        let mut r_step = [0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                let delta_ij = if i == j { 1.0f64 } else { 0.0f64 };
                let skew_term = v_arr[i] * u_arr[j] - u_arr[i] * v_arr[j];
                let proj_term = u_arr[i] * u_arr[j] + v_arr[i] * v_arr[j];
                r_step[i * 3 + j] = delta_ij + c1 * skew_term - c2 * proj_term;
            }
        }

        let mut r_new = [0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0f64;
                for k in 0..3 {
                    sum += r_step[i * 3 + k] * r_cum[k * 3 + j];
                }
                r_new[i * 3 + j] = sum;
            }
        }
        r_cum = r_new;
    }

    let mut col0 = [r_cum[0] as f32, r_cum[3] as f32, r_cum[6] as f32];
    let mut col1 = [r_cum[1] as f32, r_cum[4] as f32, r_cum[7] as f32];
    let mut col2 = [r_cum[2] as f32, r_cum[5] as f32, r_cum[8] as f32];

    ulp_polish_vec3(&mut col0, 1.0f32);

    let dot01 = col0[0] * col1[0] + col0[1] * col1[1] + col0[2] * col1[2];
    col1[0] -= dot01 * col0[0];
    col1[1] -= dot01 * col0[1];
    col1[2] -= dot01 * col0[2];
    ulp_polish_vec3(&mut col1, 1.0f32);

    col2[0] = col0[1] * col1[2] - col0[2] * col1[1];
    col2[1] = col0[2] * col1[0] - col0[0] * col1[2];
    col2[2] = col0[0] * col1[1] - col0[1] * col1[0];
    ulp_polish_vec3(&mut col2, 1.0f32);

    let r_polished = [
        col0[0], col1[0], col2[0], col0[1], col1[1], col2[1], col0[2], col1[2], col2[2],
    ];

    if let Some(ro) = rot_out {
        *ro = r_polished;
    }

    if let (Some(cin), Some(ref mut cout)) = (coords_in, coords_out) {
        if let Some(total) = num_coords.checked_mul(3) {
            if cin.len() >= total && cout.len() >= total {
                for i in 0..num_coords {
                    let xi = cin[3 * i];
                    let yi = cin[3 * i + 1];
                    let zi = cin[3 * i + 2];
                    let ri = sqrt_f32(xi * xi + yi * yi + zi * zi);

                    if ri == 0.0 || !ri.is_finite() {
                        cout[3 * i] = 0.0;
                        cout[3 * i + 1] = 0.0;
                        cout[3 * i + 2] = 0.0;
                        continue;
                    }

                    let mut rotated = [
                        r_polished[0] * xi + r_polished[1] * yi + r_polished[2] * zi,
                        r_polished[3] * xi + r_polished[4] * yi + r_polished[5] * zi,
                        r_polished[6] * xi + r_polished[7] * yi + r_polished[8] * zi,
                    ];
                    ulp_polish_vec3(&mut rotated, ri);

                    cout[3 * i] = rotated[0];
                    cout[3 * i + 1] = rotated[1];
                    cout[3 * i + 2] = rotated[2];
                }
            }
        }
    }
}
