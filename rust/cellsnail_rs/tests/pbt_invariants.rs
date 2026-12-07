//! Property-Based Testing (PBT) suite encoding Lean 4 Theorems 1–7 & 2.1–2.22
//! (`formalization/OcclusionTriad.lean`) directly against `cellsnail_rs`.
//!
//! All properties use `prop_assert!` / `prop_assert_eq!` (non-panicking shrinking)
//! and `failure_persistence: None` so tests run cleanly under debug, `--release`,
//! and `cargo +nightly miri test` (`cfg(miri)` scales iteration counts automatically).

use cellsnail_rs::{
    allosteric_pocket_sheaf_solver, allosteric_pocket_sheaf_solver_f32,
    cell_cycle_deconfounder_f32, cellsnail_arena_global, cellsnail_arena_init,
    cellsnail_arena_reset, cellsnail_arena_size_bytes, cellsnail_cayley_ramachandran_f32,
    cellsnail_contact_sheaf_se3_f32, cellsnail_cryoem_morse_3d_f32,
    contact_sheaf_se2_step_adaptive_f32, contact_sheaf_se2_step_f32, continuity_clutter_filter_f32,
    cryoem_sidechain_morse_filter, cryoem_sidechain_morse_filter_f32, genotype_tiebreaker_so10_f32,
    kelvin_mandel_so6_rotor_f32, morse_dropout_filter_adaptive_f32, morse_dropout_filter_f32,
    morse_gate_1d_f32, morse_gate_genomic_f32, morse_gate_genomic_intervals_f32,
    morse_plateau_filter_f32, multiomic_covariance_rotor_f32,
    multiomic_covariance_rotor_shrinkage_f32, pseudotime_spherical_cascade_f32,
    ramachandran_cayley_integrator, ramachandran_cayley_integrator_f32, safe_core, simd_dot_f32,
    skew_triad_step_f32, slow_fast_cascade_k16_f32, spatial_tissue_sheaf_solver_f32,
    spatial_tissue_sheaf_solver_huber_f32, sqrt_f32, validate_genomic_coordinates_c,
    validate_genomic_intervals_c, CellSnailArena, GenomicInterval,
    ERR_GENOMIC_INVERTED_COORDINATES, ERR_GENOMIC_NULL_OR_EMPTY, ERR_GENOMIC_UNSORTED_CHROMOSOMES,
    ERR_GENOMIC_UNSORTED_POSITIONS, GENOMIC_VALID,
};
use core::mem::{align_of, offset_of, size_of};
use proptest::prelude::*;

// ============================================================================
// Configuration & Adversarial Input Strategies
// ============================================================================

fn pbt_config(native_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        max_shrink_iters: if cfg!(miri) { 16 } else { 512 },
        ..ProptestConfig::default()
    }
}

fn mod_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(1.0e-4f32),
        1 => Just(-1.0e-4f32),
        1 => Just(1.0f32),
        1 => Just(-1.0f32),
    ]
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_tensor_f32(seed: u64, scale: f32, len: usize) -> Vec<f32> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = splitmix64(&mut st);
        let unit = ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn so3_from_euler_f32(phi: f64, theta: f64, psi: f64) -> [f32; 9] {
    let (sp, cp) = phi.sin_cos();
    let (st, ct) = theta.sin_cos();
    let (ss, cs) = psi.sin_cos();
    [
        (cs * ct) as f32,
        (cs * st * sp - ss * cp) as f32,
        (cs * st * cp + ss * sp) as f32,
        (ss * ct) as f32,
        (ss * st * sp + cs * cp) as f32,
        (ss * st * cp - cs * sp) as f32,
        (-st) as f32,
        (ct * sp) as f32,
        (ct * cp) as f32,
    ]
}

fn make_spd_cov6_f32(seed: u64, scale: f64, mu_min: f64) -> [f32; 36] {
    let mut st = seed;
    let mut a = [0.0f64; 36];
    for val in &mut a {
        let bits = splitmix64(&mut st);
        let unit = ((bits >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        *val = unit * scale;
    }
    let mut c = [0.0f32; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += a[k * 6 + i] * a[k * 6 + j];
            }
            if i == j {
                acc += mu_min;
            }
            c[i * 6 + j] = acc as f32;
        }
    }
    c
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn norm_f64(v: &[f32]) -> f64 {
    dot_f64(v, v).sqrt()
}

/// Allocates and initializes a 64-byte aligned `CellSnailArena` on the heap
/// without creating a 1.3 MB stack temporary (safe on Windows 1 MB stack & Miri).
fn alloc_arena_boxed() -> Box<CellSnailArena> {
    let layout = std::alloc::Layout::new::<CellSnailArena>();
    unsafe {
        let raw = std::alloc::alloc_zeroed(layout) as *mut CellSnailArena;
        assert!(!raw.is_null(), "arena heap allocation failed");
        cellsnail_arena_init(raw);
        Box::from_raw(raw)
    }
}

// ============================================================================
// Part I Theorems 1–4: 1D Discrete Morse Gate, Genomic Validation & Isolation
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 4))]

    /// **Theorem 1 (`morse_monotone_slope_rejected`) — Monotone Ramps, Flat Plateaus & Damped Steps**:
    /// On interior bins `1..(n - 1)`, monotone ramps (ascending & descending), exact flat plateaus
    /// (`v[i] == c`), and damped/step plateaus (`[low, high, high]`) are strictly rejected (`0.0`).
    #[test]
    fn thm1_morse_rejects_monotone_ramps_flat_and_damped_plateaus(
        base in -10.0f32..10.0f32,
        slope in 0.0f32..5.0f32,
        step_h in 2.0f32..20.0f32,
        n in 5usize..=25usize,
        ascending in any::<bool>(),
    ) {
        // 1. Monotone ramp (including flat plateau when slope == 0)
        let ramp: Vec<f32> = (0..n)
            .map(|i| {
                if ascending {
                    base + (i as f32) * slope
                } else {
                    base + ((n - 1 - i) as f32) * slope
                }
            })
            .collect();
        let mut out_ramp = vec![99.0f32; n];
        let mut sal_ramp = vec![0.0f32; n];
        safe_core::morse_gate_1d_f32(&ramp, &mut out_ramp, Some(&mut sal_ramp), 0.1, 0.1);
        for i in 1..(n - 1) {
            prop_assert_eq!(out_ramp[i], 0.0f32, "monotone interior bin {} not rejected", i);
            prop_assert_eq!(sal_ramp[i], ramp[i].abs());
        }

        // 2. Exact flat plateau: every interior bin rejected
        let flat = vec![base.abs() + 5.0; n];
        let mut out_flat = vec![99.0f32; n];
        safe_core::morse_gate_1d_f32(&flat, &mut out_flat, None, 0.5, 0.5);
        for &val in &out_flat {
            prop_assert_eq!(val, 0.0f32);
        }

        // 3. Damped / non-strict step plateau: [base, base+step, base+step, ..., base+step]
        let mut damped = vec![base; n];
        for v in damped.iter_mut().skip(2) {
            *v = base + step_h;
        }
        let mut out_damped = vec![99.0f32; n];
        safe_core::morse_gate_1d_f32(&damped, &mut out_damped, None, 0.1, 0.1);
        for (i, &val) in out_damped.iter().enumerate().take(n - 1).skip(1) {
            prop_assert_eq!(val, 0.0f32, "step plateau interior bin {} not rejected", i);
        }
    }

    /// **Theorems 2, 3, 4 (`morse_local_extremum_isolated`, `focal_amplicon_amplitude_recovery`,
    /// `flanking_leakage_bounded`) + Affine Scaling Invariance**:
    /// An isolated focal amplicon `v_bg + delta > thresh` is recovered at exact 100% amplitude,
    /// its immediate flanking bins receive exact `0.0` (zero flanking leakage), strict local
    /// valleys/pits are rejected (`0.0`), and positive affine scaling `a * v + b` preserves peak support.
    #[test]
    fn thm2_3_4_focal_amplicon_recovery_zero_flanking_leakage_and_affine_invariance(
        n in 7usize..=25usize,
        peak_offset in 0usize..20usize,
        v_bg in 0.0f32..2.0f32,
        delta in 1.5f32..15.0f32,
        a_scale in 0.5f32..5.0f32,
        b_shift in 0.0f32..5.0f32,
    ) {
        let peak_idx = 2 + (peak_offset % (n - 4));
        let mut signal = vec![v_bg; n];
        signal[peak_idx] = v_bg + delta;
        let tau = v_bg + 0.5;

        let mut out_safe = vec![0.0f32; n];
        let mut sal_safe = vec![0.0f32; n];
        safe_core::morse_gate_1d_f32(&signal, &mut out_safe, Some(&mut sal_safe), tau, tau);

        // Exact 100% amplitude recovery at focal amplicon (Theorem 3)
        prop_assert_eq!(out_safe[peak_idx], signal[peak_idx]);
        // Exact 0.0 flanking leakage at adjacent diploid bins (Theorem 4)
        prop_assert_eq!(out_safe[peak_idx - 1], 0.0f32);
        prop_assert_eq!(out_safe[peak_idx + 1], 0.0f32);

        // Parity with C-ABI `morse_gate_1d_f32` and alias `morse_dropout_filter_f32`
        let mut out_ffi = vec![0.0f32; n];
        let mut sal_ffi = vec![0.0f32; n];
        unsafe {
            morse_dropout_filter_f32(
                signal.as_ptr(),
                out_ffi.as_mut_ptr(),
                sal_ffi.as_mut_ptr(),
                n,
                tau,
                tau,
            );
        }
        prop_assert_eq!(out_safe.as_slice(), out_ffi.as_slice());
        prop_assert_eq!(sal_safe.as_slice(), sal_ffi.as_slice());

        // Positive affine scaling invariance: `a * signal + b` with threshold `a * tau + b`
        let scaled: Vec<f32> = signal.iter().map(|&x| a_scale * x + b_shift).collect();
        let tau_scaled = a_scale * tau + b_shift;
        let mut out_scaled = vec![0.0f32; n];
        safe_core::morse_gate_1d_f32(&scaled, &mut out_scaled, None, tau_scaled, tau_scaled);
        prop_assert_eq!(out_scaled[peak_idx], scaled[peak_idx]);
        prop_assert_eq!(out_scaled[peak_idx - 1], 0.0f32);
        prop_assert_eq!(out_scaled[peak_idx + 1], 0.0f32);

        // Negative dip / pit below background must NOT pass positive peak gate
        let mut pit = vec![v_bg + 5.0; n];
        pit[peak_idx] = v_bg;
        let mut out_pit = vec![0.0f32; n];
        safe_core::morse_gate_1d_f32(&pit, &mut out_pit, None, 0.0, 0.0);
        prop_assert_eq!(out_pit[peak_idx], 0.0f32);
    }

    /// **Genomic Coordinate Validation & Cross-Chromosome Boundary Stencil Isolation**:
    /// 1. Valid sorted chromosomes/positions pass; inverted intervals, unsorted chromosomes,
    ///    and unsorted positions within a chromosome return exact error codes `-2`, `-3`, `-4`.
    /// 2. Mutating signal values on chromosome 2 has ZERO effect on chromosome 1's Morse output
    ///    (strict boundary-resetting stencil isolation).
    #[test]
    fn genomic_coordinate_validation_and_boundary_reset_isolation(
        seed in any::<u64>(),
        len1 in 2usize..=8usize,
        len2 in 2usize..=8usize,
        chr2_boost in 0.0f32..50.0f32,
    ) {
        let n = len1 + len2;
        let mut chrs = Vec::with_capacity(n);
        let mut starts = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        let mut intervals = Vec::with_capacity(n);

        for i in 0..len1 {
            let s = (i as u64 + 1) * 1000;
            chrs.push(1u32);
            starts.push(s);
            ends.push(s + 500);
            intervals.push(GenomicInterval::new(1, s, s + 500));
        }
        for i in 0..len2 {
            let s = (i as u64 + 1) * 1000;
            chrs.push(2u32);
            starts.push(s);
            ends.push(s + 500);
            intervals.push(GenomicInterval::new(2, s, s + 500));
        }

        prop_assert_eq!(
            unsafe { validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), n) },
            GENOMIC_VALID
        );
        prop_assert_eq!(
            unsafe { validate_genomic_intervals_c(intervals.as_ptr(), n) },
            GENOMIC_VALID
        );

        let sig_a = fill_tensor_f32(seed, 5.0, n);
        let mut sig_b = sig_a.clone();
        for v in sig_b.iter_mut().skip(len1) {
            *v += chr2_boost;
        }

        let mut out_a = vec![0.0f32; n];
        let mut out_b = vec![0.0f32; n];
        let mut out_iv = vec![0.0f32; n];

        let rc_a = unsafe {
            morse_gate_genomic_f32(
                chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(),
                sig_a.as_ptr(), out_a.as_mut_ptr(), core::ptr::null_mut(), n, 1.0, 1.0,
            )
        };
        let rc_b = unsafe {
            morse_gate_genomic_f32(
                chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(),
                sig_b.as_ptr(), out_b.as_mut_ptr(), core::ptr::null_mut(), n, 1.0, 1.0,
            )
        };
        let rc_iv = unsafe {
            morse_gate_genomic_intervals_f32(
                intervals.as_ptr(), sig_a.as_ptr(), out_iv.as_mut_ptr(),
                core::ptr::null_mut(), n, 1.0, 1.0,
            )
        };

        prop_assert_eq!(rc_a, GENOMIC_VALID);
        prop_assert_eq!(rc_b, GENOMIC_VALID);
        prop_assert_eq!(rc_iv, GENOMIC_VALID);
        // Parallel-array and struct C-ABI outputs match bit-for-bit
        prop_assert_eq!(out_a.as_slice(), out_iv.as_slice());
        // Strict cross-chromosome boundary isolation: chr 1 output is bit-identical regardless of chr 2!
        prop_assert_eq!(&out_a[..len1], &out_b[..len1]);

        // Negative validation error codes
        let mut bad_ends = ends.clone();
        bad_ends[0] = starts[0] - 1;
        prop_assert_eq!(
            unsafe { validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), bad_ends.as_ptr(), n) },
            ERR_GENOMIC_INVERTED_COORDINATES
        );
        let mut bad_chrs = chrs.clone();
        bad_chrs[0] = 5;
        prop_assert_eq!(
            unsafe { validate_genomic_coordinates_c(bad_chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), n) },
            ERR_GENOMIC_UNSORTED_CHROMOSOMES
        );
        let mut bad_starts = starts.clone();
        bad_starts[1] = starts[0] - 1;
        prop_assert_eq!(
            unsafe { validate_genomic_coordinates_c(chrs.as_ptr(), bad_starts.as_ptr(), ends.as_ptr(), n) },
            ERR_GENOMIC_UNSORTED_POSITIONS
        );
    }

    /// **Theorem 2.16 (`convex_shrinkage_stability_and_zero_spurious_corr`)**:
    /// `morse_dropout_filter_adaptive_f32` preserves confirmed focal spikes at 100% amplitude
    /// and blends zeroed non-focal bins strictly to `clamp(lambda_blend, 0, 1) * prior[i]`.
    #[test]
    fn thm2_16_adaptive_morse_prior_blending(
        n in 7usize..=23usize,
        prior_val in -5.0f32..5.0f32,
        lambda_blend in 0.0f32..1.5f32,
        spike_amp in 4.0f32..15.0f32,
    ) {
        let mut sig = vec![0.1f32; n];
        let peak_idx = n / 2;
        sig[peak_idx] = spike_amp;
        let prior = vec![prior_val; n];
        let mut out_safe = vec![0.0f32; n];
        let mut out_ffi = vec![0.0f32; n];

        safe_core::morse_dropout_filter_adaptive_f32(
            &sig, Some(&prior), &mut out_safe, None, 1.0, 1.0, lambda_blend,
        );
        unsafe {
            morse_dropout_filter_adaptive_f32(
                sig.as_ptr(), prior.as_ptr(), out_ffi.as_mut_ptr(), core::ptr::null_mut(),
                n, 1.0, 1.0, lambda_blend,
            );
        }

        prop_assert_eq!(out_safe.as_slice(), out_ffi.as_slice());
        prop_assert_eq!(out_safe[peak_idx], spike_amp);
        let expected_nonfocal = lambda_blend.min(1.0) * prior_val;
        prop_assert!((out_safe[peak_idx - 1] - expected_nonfocal).abs() <= 1.0e-5);
        prop_assert!((out_safe[peak_idx + 1] - expected_nonfocal).abs() <= 1.0e-5);
    }
}

// ============================================================================
// Part I Theorems 5–7 & Theorem 2.17: Multi-Scale Plateau Smoothing
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorems 5, 6, 7 & 2.17 (`plateau_moving_average_unbiased`, `plateau_variance_reduction`,
    /// `boundary_pinned_step_preservation`)**:
    /// 1. Constant plateaus are strictly unbiased (`out[i] == level`).
    /// 2. Alternating zero-mean noise on a broad plateau strictly reduces interior error.
    /// 3. Sharp step edges (`|high - low| > tau_step`) are boundary-pinned identically.
    #[test]
    fn thm5_6_7_2_17_plateau_unbiased_variance_reduction_and_step_pinning(
        low in 0.0f32..3.0f32,
        step_delta in 4.0f32..12.0f32,
        noise_amp in 0.1f32..0.4f32,
        win in 3usize..=7usize,
    ) {
        let high = low + step_delta;
        let n = 20usize;

        // 1. Exact constant plateau -> unbiased everywhere
        let const_prof = vec![high; n];
        let mut out_const = vec![0.0f32; n];
        safe_core::morse_plateau_filter_f32(&const_prof, &mut out_const, win);
        for &v in &out_const {
            prop_assert!((v - high).abs() <= 1.0e-5, "bias on constant plateau: {} vs {}", v, high);
        }

        // 2. Step profile with alternating interior noise on broad plateau [4..16)
        let mut prof = vec![low; n];
        for (i, slot) in prof.iter_mut().enumerate().take(16).skip(4) {
            *slot = if i % 2 == 0 { high + noise_amp } else { high - noise_amp };
        }
        let mut out_safe = vec![0.0f32; n];
        let mut out_ffi = vec![0.0f32; n];
        safe_core::morse_plateau_filter_f32(&prof, &mut out_safe, win);
        unsafe {
            morse_plateau_filter_f32(prof.as_ptr(), out_ffi.as_mut_ptr(), n, win);
        }
        prop_assert_eq!(out_safe.as_slice(), out_ffi.as_slice());

        // Step boundary pinning (Theorem 7): low flanking edges stay exact `low`
        prop_assert_eq!(out_safe[3], low);
        prop_assert_eq!(out_safe[16], low);
        // Variance reduction (Theorem 6): interior squared error strictly <= input squared error
        let err_in: f64 = (7..13).map(|i| ((prof[i] - high) as f64).powi(2)).sum();
        let err_out: f64 = (7..13).map(|i| ((out_safe[i] - high) as f64).powi(2)).sum();
        prop_assert!(
            err_out <= err_in + 1.0e-7,
            "interior plateau variance not reduced: out={} in={}",
            err_out,
            err_in
        );
    }
}

// ============================================================================
// Theorem 2.13: Continuity Clutter Filter / Cell-Cycle Deconfounder
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorem 2.13 (`h_clock_h_nope_orthogonality`)**:
    /// Flickering channels are quarantined into `H_clock` (`mask == 1`) and frozen to baseline,
    /// stationary/monotone channels remain in `H_nope` (`mask == 0`), and the projection is idempotent.
    #[test]
    fn thm2_13_continuity_clutter_projector_idempotence(
        t_steps in 5usize..=14usize,
        amp in 0.5f32..5.0f32,
        slope in 0.1f32..2.0f32,
        base in -3.0f32..3.0f32,
    ) {
        let n = 3usize;
        let mut mat = vec![0.0f32; t_steps * n];
        for t in 0..t_steps {
            mat[t * n] = if t % 2 == 0 { base + amp } else { base - amp }; // H_clock flicker
            mat[t * n + 1] = base;                                         // H_nope stationary
            mat[t * n + 2] = base + (t as f32) * slope;                    // H_nope monotone ramp
        }

        let mut out1 = vec![0.0f32; t_steps * n];
        let mut mask1 = vec![0u8; n];
        unsafe {
            cell_cycle_deconfounder_f32(
                mat.as_ptr(), out1.as_mut_ptr(), mask1.as_mut_ptr(), n, t_steps,
            );
        }
        prop_assert_eq!(mask1[0], 1);
        prop_assert_eq!(mask1[1], 0);
        prop_assert_eq!(mask1[2], 0);
        for t in 0..t_steps {
            prop_assert_eq!(out1[t * n], mat[0]);
            prop_assert_eq!(out1[t * n + 1], mat[t * n + 1]);
            prop_assert_eq!(out1[t * n + 2], mat[t * n + 2]);
        }

        // Idempotence: P(P(X)) == P(X) and second pass finds zero remaining clock channels
        let mut out2 = vec![0.0f32; t_steps * n];
        let mut mask2 = vec![9u8; n];
        safe_core::continuity_clutter_filter_f32(&out1, &mut out2, Some(&mut mask2), n, t_steps);
        prop_assert_eq!(out1.as_slice(), out2.as_slice());
        prop_assert_eq!(mask2.as_slice(), &[0u8, 0, 0]);
    }
}

// ============================================================================
// Theorems 2.1–2.4 & 2.6: so(C) Skew Triad & 16-Step Spherical Cascade
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorems 2.1–2.4 & 2.6**:
    /// Verifies `so(C)` antisymmetric tie-breaking margin `> 0`, Step-0 (`W = 0`) homotopy,
    /// spherical norm preservation `||v_out|| == ||v_in||`, and 16-step cascade norm conservation.
    #[test]
    fn thm2_1_to_2_6_skew_triad_and_cascade_invariants(
        seed in any::<u64>(),
        dim in 3usize..=10usize,
        alpha in 0.2f32..2.0f32,
        beta in 0.2f32..2.0f32,
        w_gap in 0.1f32..2.0f32,
        gamma in mod_f32(0.15),
    ) {
        // 1. Theorem 2.2: symmetric tie break v[0] == v[1] == alpha with W[0, 1, 0] > W[0, 0, 1]
        let mut u_tie = vec![0.0f32; dim];
        let mut v_tie = vec![0.0f32; dim];
        let mut w_tie = vec![0.0f32; dim * dim * dim];
        u_tie[0] = beta;
        v_tie[0] = alpha;
        v_tie[1] = alpha;
        w_tie[dim] = w_gap; // W[0, 1, 0] = w_gap, W[0, 0, 1] = 0 -> S(0, 1, 0) > 0

        let mut out_tie = vec![0.0f32; dim];
        unsafe {
            genotype_tiebreaker_so10_f32(
                u_tie.as_ptr(), v_tie.as_ptr(), w_tie.as_ptr(), out_tie.as_mut_ptr(), dim,
            );
        }
        prop_assert!(
            out_tie[0] > out_tie[1],
            "symmetric tie not broken: out[0]={} <= out[1]={}",
            out_tie[0],
            out_tie[1]
        );
        let drift_tie = (norm_f64(&out_tie) - norm_f64(&v_tie)).abs();
        prop_assert!(drift_tie <= 1.0e-5 * norm_f64(&v_tie).max(1.0));

        // 2. Theorem 2.4: Step-0 homotopy (W = 0 -> out == v)
        let w_zero = vec![0.0f32; dim * dim * dim];
        let mut out_zero = vec![0.0f32; dim];
        safe_core::skew_triad_step_f32(&u_tie, &v_tie, Some(&w_zero), &mut out_zero);
        for k in 0..dim {
            prop_assert!((out_zero[k] - v_tie[k]).abs() <= 1.0e-6 * v_tie[k].abs().max(1.0));
        }

        // 3. Theorem 2.6: 16-step unrolled spherical cascade norm conservation & FFI parity
        let v0 = fill_tensor_f32(seed, 2.0, dim);
        let u_seq = fill_tensor_f32(seed.wrapping_add(5), 0.5, 16 * dim);
        let mut cas_safe = vec![0.0f32; dim];
        let mut cas_ffi = vec![0.0f32; dim];
        safe_core::slow_fast_cascade_k16_f32(&v0, &u_seq, gamma, &mut cas_safe, dim);
        unsafe {
            pseudotime_spherical_cascade_f32(
                v0.as_ptr(), u_seq.as_ptr(), gamma, cas_ffi.as_mut_ptr(), dim,
            );
        }
        prop_assert_eq!(cas_safe.as_slice(), cas_ffi.as_slice());
        let n0 = norm_f64(&v0);
        let n16 = norm_f64(&cas_safe);
        prop_assert!(
            (n16 - n0).abs() <= 1.0e-4 * n0.max(1.0),
            "16-step cascade norm drift: n0={} n16={}",
            n0,
            n16
        );
    }
}

// ============================================================================
// Theorems 2.7, 2.15, 2.19: SO(6) Kelvin-Mandel Rotor & Shrinkage
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorems 2.7, 2.15, 2.19 (`so6_stiffness_trace_conservation`,
    /// `multiomic_covariance_trace_and_quadform_conservation`,
    /// `regularized_so6_covariance_condition_and_trace_conservation`)**:
    /// `M^T M == I_6`, `Tr(M C M^T) == Tr(C)`, quadratic form conservation, and
    /// trace-preserving Ledoit-Wolf shrinkage across arbitrary `SO(3)` Euler angles.
    #[test]
    fn thm2_7_2_15_2_19_kelvin_mandel_so6_rotor_and_shrinkage(
        phi in -core::f64::consts::PI..core::f64::consts::PI,
        theta in -core::f64::consts::FRAC_PI_2..core::f64::consts::FRAC_PI_2,
        psi in -core::f64::consts::PI..core::f64::consts::PI,
        seed in any::<u64>(),
        alpha_shrink in 0.0f32..1.0f32,
    ) {
        let rot3 = so3_from_euler_f32(phi, theta, psi);
        let cov6 = make_spd_cov6_f32(seed, 1.5, 0.5);
        let tr_orig: f64 = (0..6).map(|i| cov6[i * 6 + i] as f64).sum();

        let mut rotor6 = [0.0f32; 36];
        let mut cov_rot = [0.0f32; 36];
        unsafe {
            multiomic_covariance_rotor_f32(
                rot3.as_ptr(), cov6.as_ptr(), rotor6.as_mut_ptr(), cov_rot.as_mut_ptr(),
            );
        }

        // SO(6) column orthonormality: M^T M == I_6
        for i in 0..6 {
            for j in 0..6 {
                let mut dot = 0.0f64;
                for k in 0..6 {
                    dot += (rotor6[k * 6 + i] as f64) * (rotor6[k * 6 + j] as f64);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                prop_assert!((dot - expected).abs() <= 1.0e-5);
            }
        }

        // Trace conservation: Tr(M C M^T) == Tr(C)
        let tr_rot: f64 = (0..6).map(|i| cov_rot[i * 6 + i] as f64).sum();
        prop_assert!((tr_rot - tr_orig).abs() <= 1.0e-4 * tr_orig.abs().max(1.0));

        // Ledoit-Wolf shrinkage trace conservation
        let mut cov_shrunk = [0.0f32; 36];
        unsafe {
            multiomic_covariance_rotor_shrinkage_f32(
                rot3.as_ptr(), cov6.as_ptr(), alpha_shrink, core::ptr::null_mut(), cov_shrunk.as_mut_ptr(),
            );
        }
        let tr_shrunk: f64 = (0..6).map(|i| cov_shrunk[i * 6 + i] as f64).sum();
        prop_assert!((tr_shrunk - tr_orig).abs() <= 1.0e-4 * tr_orig.abs().max(1.0));
    }
}

// ============================================================================
// Theorems 2.10b, 2.18, 2.20, 2.21, 2.22: Sheaf, Cayley SO(3), Cryo-EM 3D
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorems 2.10b & 2.18 (`contact_sheaf_non_penetration_invariant`,
    /// `jitter_adaptive_huber_sheaf_energy_bounds`)**:
    /// Unilateral non-penetration, unconstrained tangential sliding, and Huber soft-clamping
    /// energy non-expansiveness `||out||^2 <= ||in||^2`.
    #[test]
    fn thm2_10b_2_18_contact_sheaf_se2_and_huber_bounds(
        dx in -10.0f32..10.0f32,
        dy in -10.0f32..10.0f32,
        angle in -core::f64::consts::PI..core::f64::consts::PI,
        jitter in 0.0f32..40.0f32,
        huber_delta in 1.0f32..15.0f32,
    ) {
        let nx = angle.cos() as f32;
        let ny = angle.sin() as f32;

        let (ox, oy, hit) = safe_core::contact_sheaf_se2_step_f32(dx, dy, nx, ny);
        let dot_in = dx * nx + dy * ny;
        let dot_out = ox * nx + oy * ny;
        if dot_in > 0.0 {
            prop_assert_eq!(hit, 1);
            prop_assert_eq!(ox, 0.0f32);
            prop_assert_eq!(oy, 0.0f32);
        } else {
            prop_assert_eq!(hit, 0);
            prop_assert_eq!(ox, dx);
            prop_assert_eq!(oy, dy);
        }
        prop_assert!(dot_out <= 1.0e-5);

        // Huber soft-clamping energy bound: ||out||^2 <= ||in||^2
        let (hx, hy, h_hit) =
            safe_core::contact_sheaf_se2_step_adaptive_f32(dx, dy, nx, ny, jitter, huber_delta);
        let e_in = (dx as f64).powi(2) + (dy as f64).powi(2);
        let e_out = (hx as f64).powi(2) + (hy as f64).powi(2);
        prop_assert!(e_out <= e_in + 1.0e-4 * e_in.max(1.0));
        if dot_in <= 0.0 {
            prop_assert_eq!(h_hit, 0);
            prop_assert_eq!(hx, dx);
            prop_assert_eq!(hy, dy);
        }
    }

    /// **Theorem 2.21 (`cellsnail_cayley_ramachandran_f32`)**:
    /// Rank-2 `so(3)` Cayley rotor produces exact orthogonal `R` (`R^T R == I_3`, `det(R) == +1`)
    /// and exact `0.000e+00` Float32 ULP bond-length drift across `k_steps in {0, 1, 4, 8, 16}`.
    #[test]
    fn thm2_21_cayley_ramachandran_so3_orthogonality_and_zero_drift(
        seed in any::<u64>(),
        k_idx in 0usize..5usize,
        x in 0.2f32..5.0f32,
        y in -5.0f32..5.0f32,
        z in -5.0f32..5.0f32,
    ) {
        let k_steps = [0usize, 1, 4, 8, 16][k_idx];
        let coords_in = [x, y, z];
        let u_seq = fill_tensor_f32(seed, 1.0, k_steps.max(1) * 3);
        let alpha_seq = fill_tensor_f32(seed.wrapping_add(1), 0.3, k_steps.max(1));

        let mut coords_out = [0.0f32; 3];
        let mut rot_out = [0.0f32; 9];
        unsafe {
            ramachandran_cayley_integrator_f32(
                coords_in.as_ptr(),
                u_seq.as_ptr(),
                core::ptr::null(),
                alpha_seq.as_ptr(),
                coords_out.as_mut_ptr(),
                1,
                k_steps,
                rot_out.as_mut_ptr(),
            );
        }

        // Exact 0.000e+00 Float32 ULP bond-length drift
        let norm_in = sqrt_f32(x * x + y * y + z * z);
        let norm_out = sqrt_f32(
            coords_out[0] * coords_out[0]
                + coords_out[1] * coords_out[1]
                + coords_out[2] * coords_out[2],
        );
        prop_assert_eq!(norm_out, norm_in);

        // R^T R == I_3 and det(R) == +1
        for i in 0..3 {
            for j in 0..3 {
                let mut d = 0.0f64;
                for k in 0..3 {
                    d += (rot_out[k * 3 + i] as f64) * (rot_out[k * 3 + j] as f64);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                prop_assert!((d - expected).abs() <= 1.0e-5);
            }
        }
        let r: Vec<f64> = rot_out.iter().map(|&v| v as f64).collect();
        let det = r[0] * (r[4] * r[8] - r[5] * r[7])
            - r[1] * (r[3] * r[8] - r[5] * r[6])
            + r[2] * (r[3] * r[7] - r[4] * r[6]);
        prop_assert!((det - 1.0).abs() <= 1.0e-5, "det(R) = {}", det);
    }

    /// **Theorem 2.22 (`cellsnail_cryoem_morse_3d_f32`)**:
    /// Rejects 100% of isolated 1-voxel noise impulses while preserving 100% of sustained 3-voxel ridges.
    #[test]
    fn thm2_22_cryoem_3d_morse_impulse_vs_ridge(
        spike_amp in 3.0f32..20.0f32,
        ridge_amp in 3.0f32..20.0f32,
    ) {
        let mut vol = [0.0f32; 125];
        vol[25 + 5 + 1] = spike_amp; // isolated 1-voxel impulse at (1, 1, 1)
        vol[3 * 25 + 3 * 5 + 1] = ridge_amp;
        vol[3 * 25 + 3 * 5 + 2] = ridge_amp;
        vol[3 * 25 + 3 * 5 + 3] = ridge_amp;

        let mut out_safe = [0.0f32; 125];
        let mut out_ffi = [0.0f32; 125];
        safe_core::cellsnail_cryoem_morse_3d_f32(&vol, &mut out_safe, None, 5, 5, 5, 1.0, 1.0);
        unsafe {
            cryoem_sidechain_morse_filter_f32(
                vol.as_ptr(), out_ffi.as_mut_ptr(), core::ptr::null_mut(), 5, 5, 5, 1.0, 1.0,
            );
        }
        prop_assert_eq!(out_safe, out_ffi);
        prop_assert_eq!(out_safe[25 + 5 + 1], 0.0f32);
        prop_assert_eq!(out_safe[3 * 25 + 3 * 5 + 1], ridge_amp);
        prop_assert_eq!(out_safe[3 * 25 + 3 * 5 + 2], ridge_amp);
        prop_assert_eq!(out_safe[3 * 25 + 3 * 5 + 3], ridge_amp);
    }

    /// **Theorem 2.20 (`cellsnail_contact_sheaf_se3_f32`)**:
    /// Enforces unilateral non-penetration along contact edges and bounds per-residue leverage `eta in [0, 1]`.
    #[test]
    fn thm2_20_contact_sheaf_se3_non_penetration_and_leverage(
        dist in 1.0f32..10.0f32,
        push in 0.5f32..5.0f32,
    ) {
        let coords = [0.0f32, 0.0, 0.0, dist, 0.0, 0.0];
        let edges = [0u32, 1u32];
        let mut_twist = [0.0f32, 0.0, 0.0, push, 0.0, 0.0];
        let mut twists = [0.0f32; 12];
        let mut eta = [0.0f32; 2];
        let mut pen = 1.0f32;

        unsafe {
            allosteric_pocket_sheaf_solver_f32(
                coords.as_ptr(), edges.as_ptr(), 2, 1, 0, mut_twist.as_ptr(), 20,
                twists.as_mut_ptr(), eta.as_mut_ptr(), &mut pen,
            );
        }
        prop_assert_eq!(pen, 0.0f32);
        prop_assert!(twists[9] - twists[3] >= -1.0e-5);
        prop_assert_eq!(eta[0], 1.0f32);
        prop_assert!(eta[1] >= 0.0 && eta[1] <= 1.0);
    }
}

// ============================================================================
// Theorem 2.11: CellSnailArena Layout Disjointness, Alignment & Boundedness
// ============================================================================

#[test]
fn thm2_11_cellsnail_arena_layout_verified() {
    assert_eq!(size_of::<GenomicInterval>(), 24);
    assert_eq!(size_of::<CellSnailArena>(), 1_303_360);
    assert_eq!(align_of::<CellSnailArena>(), 64);
    assert_eq!(cellsnail_arena_size_bytes(), 1_303_360);
    assert_eq!(size_of::<CellSnailArena>() % 64, 0);
    assert!(size_of::<CellSnailArena>() <= 1_450_000);
    assert!(size_of::<CellSnailArena>() < 2_097_152);

    let fields: [(&str, usize, usize); 15] = [
        ("spatial_input", offset_of!(CellSnailArena, spatial_input), 65_536),
        ("spatial_output", offset_of!(CellSnailArena, spatial_output), 65_536),
        ("salience_map", offset_of!(CellSnailArena, salience_map), 65_536),
        ("curl_buffer", offset_of!(CellSnailArena, curl_buffer), 65_536),
        ("ring_buffer", offset_of!(CellSnailArena, ring_buffer), 524_288),
        ("cell_cycle_mask", offset_of!(CellSnailArena, cell_cycle_mask), 65_536),
        ("genotype_tensor", offset_of!(CellSnailArena, genotype_tensor), 640),
        ("trajectory_buffer", offset_of!(CellSnailArena, trajectory_buffer), 65_536),
        ("sheaf_coboundary", offset_of!(CellSnailArena, sheaf_coboundary), 65_536),
        ("multiomic_cov", offset_of!(CellSnailArena, multiomic_cov), 144),
        ("_pad", offset_of!(CellSnailArena, _pad), 48),
        ("cryoem_slab_in", offset_of!(CellSnailArena, cryoem_slab_in), 131_072),
        ("cryoem_slab_out", offset_of!(CellSnailArena, cryoem_slab_out), 131_072),
        ("se3_twists", offset_of!(CellSnailArena, se3_twists), 24_576),
        ("contact_edges", offset_of!(CellSnailArena, contact_edges), 32_768),
    ];

    for i in 0..14 {
        assert_eq!(
            fields[i].1 + fields[i].2,
            fields[i + 1].1,
            "gap/overlap between {} and {}",
            fields[i].0,
            fields[i + 1].0
        );
    }
    for i in 0..15 {
        for j in (i + 1)..15 {
            assert!(fields[i].1 + fields[i].2 <= fields[j].1);
        }
    }
    assert_eq!(fields[14].1 + fields[14].2, 1_303_360);

    let mut arena = alloc_arena_boxed();
    arena.spatial_input[0] = 42.0;
    unsafe {
        cellsnail_arena_reset(&mut *arena);
    }
    assert_eq!(arena.spatial_input[0], 0.0);
    assert!(!cellsnail_arena_global().is_null());
}

// ============================================================================
// Exhaustive Defensive FFI Guards (Null, Alignment, Overflow, Overlap, NaN)
// ============================================================================

#[test]
fn ffi_defensive_null_alignment_bounds_overlap_and_nan_guards() {
    #[repr(align(64))]
    struct AlignedScratch([u8; 256]);
    let mut raw = AlignedScratch([0u8; 256]);
    let unaligned_base = unsafe { raw.0.as_mut_ptr().add(1) };
    let unaligned_f32 = unaligned_base as *mut f32;
    let unaligned_u32 = unaligned_base as *mut u32;
    let unaligned_u64 = unaligned_base as *mut u64;
    let unaligned_iv = unaligned_base as *mut GenomicInterval;
    let unaligned_arena = unaligned_base as *mut CellSnailArena;

    // 1. Arena lifecycle guards
    unsafe {
        cellsnail_arena_init(core::ptr::null_mut());
        cellsnail_arena_init(unaligned_arena);
        cellsnail_arena_reset(core::ptr::null_mut());
        cellsnail_arena_reset(unaligned_arena);
    }

    // 2. Genomic validators: null, unaligned, overflow
    unsafe {
        assert_eq!(
            validate_genomic_coordinates_c(unaligned_u32, unaligned_u64, unaligned_u64, 4),
            ERR_GENOMIC_NULL_OR_EMPTY
        );
        assert_eq!(
            validate_genomic_intervals_c(unaligned_iv, 4),
            ERR_GENOMIC_NULL_OR_EMPTY
        );
        assert_eq!(
            validate_genomic_intervals_c(unaligned_iv, usize::MAX),
            ERR_GENOMIC_NULL_OR_EMPTY
        );
    }

    // 3. Morse 1D, genomic, adaptive, plateau: null, unaligned, overlap
    let mut buf = [1.0f32; 16];
    let chrs = [1u32; 16];
    let starts = [0u64; 16];
    let ends = [10u64; 16];
    unsafe {
        let bp = buf.as_mut_ptr();
        morse_gate_1d_f32(core::ptr::null(), bp, core::ptr::null_mut(), 16, 0.5, 0.5);
        morse_gate_1d_f32(unaligned_f32, bp, core::ptr::null_mut(), 16, 0.5, 0.5);
        morse_gate_1d_f32(bp as *const f32, bp, core::ptr::null_mut(), 16, 0.5, 0.5); // overlap rejected
        morse_dropout_filter_adaptive_f32(bp as *const f32, bp as *const f32, bp, core::ptr::null_mut(), 16, 0.5, 0.5, 0.5);
        morse_plateau_filter_f32(bp as *const f32, bp, 16, 5);
        assert_eq!(
            morse_gate_genomic_f32(
                chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(),
                bp as *const f32, bp, core::ptr::null_mut(), 16, 0.5, 0.5
            ),
            ERR_GENOMIC_NULL_OR_EMPTY
        );
        assert_eq!(
            morse_gate_genomic_intervals_f32(
                unaligned_iv, bp as *const f32, bp, core::ptr::null_mut(), 16, 0.5, 0.5
            ),
            ERR_GENOMIC_NULL_OR_EMPTY
        );
    }

    // 4. Continuity clutter filter: null, unaligned, overflow, overlap
    unsafe {
        let bp = buf.as_mut_ptr();
        continuity_clutter_filter_f32(bp as *const f32, bp, core::ptr::null_mut(), 4, 4);
        continuity_clutter_filter_f32(bp as *const f32, unaligned_f32, core::ptr::null_mut(), usize::MAX, 4);
    }

    // 5. Skew triad & cascade: in-place aliasing (out == v) safe via stack buffer, NaN gamma rejected
    let u = [0.2f32; 8];
    let mut v = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let u_seq = [0.1f32; 16 * 8];
    unsafe {
        let vp = v.as_mut_ptr();
        skew_triad_step_f32(u.as_ptr(), vp as *const f32, core::ptr::null(), vp, 8);
        assert!((sqrt_f32(simd_dot_f32(&v, &v)) - 1.0).abs() <= 1.0e-5);
        slow_fast_cascade_k16_f32(vp as *const f32, u_seq.as_ptr(), f32::NAN, vp, 8);
        slow_fast_cascade_k16_f32(vp as *const f32, u_seq.as_ptr(), 0.05, vp, 8);
        assert!((sqrt_f32(simd_dot_f32(&v, &v)) - 1.0).abs() <= 1.0e-4);
    }

    // 6. Contact sheaf SE(2) & Huber: null / unaligned outputs
    let mut ox = 0.0f32;
    let mut oy = 0.0f32;
    let mut hit = 0u8;
    unsafe {
        contact_sheaf_se2_step_f32(1.0, 0.0, 1.0, 0.0, core::ptr::null_mut(), &mut oy, &mut hit);
        contact_sheaf_se2_step_adaptive_f32(1.0, 0.0, 1.0, 0.0, 5.0, 5.0, core::ptr::null_mut(), &mut oy, &mut hit);
        spatial_tissue_sheaf_solver_f32(1.0, 0.0, 1.0, 0.0, unaligned_f32, &mut oy, &mut hit);
        spatial_tissue_sheaf_solver_huber_f32(1.0, 0.0, 1.0, 0.0, 5.0, 5.0, &mut ox, &mut oy, &mut hit);
        assert_eq!(hit, 1);
    }

    // 7. Kelvin-Mandel SO(6): in-place cov6_out == cov6 safe via stack buffer, null/unaligned guarded
    let rot3 = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut cov6 = make_spd_cov6_f32(7, 1.0, 1.0);
    let tr_before: f32 = (0..6).map(|i| cov6[i * 6 + i]).sum();
    unsafe {
        kelvin_mandel_so6_rotor_f32(unaligned_f32, cov6.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut());
        let cp = cov6.as_mut_ptr();
        kelvin_mandel_so6_rotor_f32(rot3.as_ptr(), cp as *const f32, core::ptr::null_mut(), cp);
        let tr_after: f32 = (0..6).map(|i| cov6[i * 6 + i]).sum();
        assert!((tr_after - tr_before).abs() < 1e-5);
    }

    // 8. 3D structural kernels: null, unaligned, overflow, overlap
    unsafe {
        let bp = buf.as_mut_ptr();
        cellsnail_cryoem_morse_3d_f32(bp as *const f32, bp, core::ptr::null_mut(), 2, 2, 2, 0.5, 0.5);
        cryoem_sidechain_morse_filter(bp as *const f32, unaligned_f32, core::ptr::null_mut(), usize::MAX, 2, 2, 0.5, 0.5);
        cellsnail_contact_sheaf_se3_f32(
            core::ptr::null(), chrs.as_ptr(), 2, 1, 0, core::ptr::null(), 5,
            core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(),
        );
        allosteric_pocket_sheaf_solver(
            unaligned_f32, chrs.as_ptr(), 2, 1, 0, core::ptr::null(), 5,
            core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut(),
        );
        cellsnail_cayley_ramachandran_f32(
            bp as *const f32, core::ptr::null(), core::ptr::null(), core::ptr::null(),
            bp, 2, 4, core::ptr::null_mut(),
        );
        ramachandran_cayley_integrator(
            unaligned_f32, core::ptr::null(), core::ptr::null(), core::ptr::null(),
            bp, 2, 4, core::ptr::null_mut(),
        );
    }
}

// ============================================================================
// Deterministic Regressions for Theorem 2.21 Single-ULP Sqrt Buckets
// ============================================================================

#[test]
fn thm2_21_cayley_ramachandran_single_ulp_bucket_regressions() {
    // Exact CI counterexample (Ubuntu run 47437991805) + local stress counterexample,
    // both falling in Case B (R in [sqrt(2)*2^e, 2^{e+1})) where R*R is the unique f32
    // preimage of R under sqrt_f32 and dominant-component ±1 ULP steps jump over it.
    let cases: &[(u64, usize, [f32; 3])] = &[
        (6702930503859356178, 8, [4.4069715, -4.4128757, 1.4102799]),
        (18067794167365397943, 16, [3.7938452, -0.16280106, 4.269078]),
        (5590845879741713223, 16, [1.5006068, 2.8513196, -1.7755193]),
    ];

    for &(seed, k_steps, coords_in) in cases {
        let u_seq = fill_tensor_f32(seed, 1.0, k_steps * 3);
        let alpha_seq = fill_tensor_f32(seed.wrapping_add(1), 0.3, k_steps);
        let mut coords_out = [0.0f32; 3];
        let mut rot_out = [0.0f32; 9];

        unsafe {
            ramachandran_cayley_integrator_f32(
                coords_in.as_ptr(),
                u_seq.as_ptr(),
                core::ptr::null(),
                alpha_seq.as_ptr(),
                coords_out.as_mut_ptr(),
                1,
                k_steps,
                rot_out.as_mut_ptr(),
            );
        }

        let norm_in = sqrt_f32(
            coords_in[0] * coords_in[0]
                + coords_in[1] * coords_in[1]
                + coords_in[2] * coords_in[2],
        );
        let norm_out = sqrt_f32(
            coords_out[0] * coords_out[0]
                + coords_out[1] * coords_out[1]
                + coords_out[2] * coords_out[2],
        );
        assert_eq!(
            norm_out, norm_in,
            "non-zero ULP bond-length drift for seed={seed} k_steps={k_steps}: out={coords_out:?}"
        );

        // Verify directional accuracy against unpolished R * coords_in
        let expected = [
            rot_out[0] * coords_in[0] + rot_out[1] * coords_in[1] + rot_out[2] * coords_in[2],
            rot_out[3] * coords_in[0] + rot_out[4] * coords_in[1] + rot_out[5] * coords_in[2],
            rot_out[6] * coords_in[0] + rot_out[7] * coords_in[1] + rot_out[8] * coords_in[2],
        ];
        let diff_sq = ((coords_out[0] - expected[0]) as f64).powi(2)
            + ((coords_out[1] - expected[1]) as f64).powi(2)
            + ((coords_out[2] - expected[2]) as f64).powi(2);
        assert!(
            diff_sq.sqrt() <= 1.0e-5 * (norm_in as f64),
            "excessive directional perturbation: {}",
            diff_sq.sqrt()
        );
    }

    // Direct adversarial ulp_polish_vec3 cases (dominant + subdominant, near-axis, axis-aligned)
    let polish_cases: &[([f32; 3], f32)] = &[
        ([6.251924, -0.9102635, -0.98418635], 6.3940406),
        ([-0.49511215, 0.30243477, 5.684029], 5.713562),
        ([6.3940406, 1.5e-3, 1.5e-3], 6.3940406),
        ([1.0e-3, 1.0e-3, 5.713562], 5.713562),
        ([6.3940406, 0.0, 0.0], 6.3940406),
        ([0.0, -5.713562, 0.0], 5.713562),
        ([1.0e-6, -2.0e-6, 3.0e-6], 3.7416575e-6),
        ([1.5e4, -2.5e4, 0.1], 2.915476e4),
    ];
    for &(orig, target) in polish_cases {
        let mut v = orig;
        safe_core::ulp_polish_vec3(&mut v, target);
        let got = sqrt_f32(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        assert_eq!(got, target, "ulp_polish_vec3 failed for {orig:?} -> {v:?} (target={target})");
    }
}
