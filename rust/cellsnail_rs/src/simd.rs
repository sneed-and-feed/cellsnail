//! Isolated Quad-SIMD leaf kernels (`AVX2`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`, and scalar fallback).
//!
//! Every entry point exposed by this module accepts safe Rust types (scalars or bounds-validated
//! slices) so that [`crate::safe_core`] (`#![forbid(unsafe_code)]`) can invoke hardware-accelerated
//! leaf loops without containing a single `unsafe` block.

use crate::safe_core::abs_f32;

// ============================================================================
// Hardware Square-Root Leaves
// ============================================================================

/// IEEE-754 `#![no_std]` square root in `f32` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::sqrt_scalar_f32(x)
    }
}

/// IEEE-754 `#![no_std]` square root in `f64` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::sqrt_scalar_f64(x)
    }
}

// ============================================================================
// Multi-Target SIMD Dot Product Leaf
// ============================================================================

/// Multi-target SIMD dot product of slices `a` and `b` (`AVX2` / `SSE2` / `NEON` / `SIMD128` / Scalar).
#[inline]
pub fn simd_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut i = 0usize;
    let mut total = 0.0f32;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `i + 8 <= len <= min(a.len(), b.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = _mm256_setzero_ps();
        while i + 8 <= len {
            let va = _mm256_loadu_ps(a_ptr.add(i));
            let vb = _mm256_loadu_ps(b_ptr.add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
            i += 8;
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(sum128, sum128);
        let sum64 = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_shuffle_ps(sum64, sum64, 1);
        total += _mm_cvtss_f32(_mm_add_ss(sum64, shuf2));
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `i + 4 <= len <= min(a.len(), b.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let mut acc = _mm_setzero_ps();
        while i + 4 <= len {
            let va = _mm_loadu_ps(a_ptr.add(i));
            let vb = _mm_loadu_ps(b_ptr.add(i));
            acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
            i += 4;
        }
        let shuf = _mm_movehl_ps(acc, acc);
        let sum64 = _mm_add_ps(acc, shuf);
        let shuf2 = _mm_shuffle_ps(sum64, sum64, 1);
        total += _mm_cvtss_f32(_mm_add_ss(sum64, shuf2));
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `i + 4 <= len <= min(a.len(), b.len())`.
    unsafe {
        use core::arch::aarch64::*;
        let mut acc = vdupq_n_f32(0.0);
        while i + 4 <= len {
            let va = vld1q_f32(a_ptr.add(i));
            let vb = vld1q_f32(b_ptr.add(i));
            acc = vfmaq_f32(acc, va, vb);
            i += 4;
        }
        total += vaddvq_f32(acc);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `i + 4 <= len <= min(a.len(), b.len())`.
    unsafe {
        use core::arch::wasm32::*;
        let mut acc = f32x4_splat(0.0);
        while i + 4 <= len {
            let va = v128_load(a_ptr.add(i) as *const v128);
            let vb = v128_load(b_ptr.add(i) as *const v128);
            acc = f32x4_add(acc, f32x4_mul(va, vb));
            i += 4;
        }
        total += f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
    }

    let _ = (a_ptr, b_ptr);
    while i < len {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

// ============================================================================
// 1D Discrete Morse Interior Stencil SIMD Leaf
// ============================================================================

/// Evaluates the 3-point discrete Morse strict-peak gate on interior bins `1..(n - 1)`
/// using `AVX2` / `SSE2` / `NEON` / `SIMD128` + safe scalar tail.
#[inline]
pub(crate) fn morse_gate_1d_interior_simd(
    input: &[f32],
    output: &mut [f32],
    mut salience: Option<&mut [f32]>,
    thresh: f32,
) {
    let n = input.len();
    if n < 3 || output.len() < n {
        return;
    }
    if let Some(ref s) = salience {
        if s.len() < n {
            return;
        }
    }

    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr();
    let sal_ptr = salience
        .as_deref_mut()
        .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
    let mut i = 1usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `i >= 1` and `i + 8 < n` implies loads `i-1..i+9`
    // and stores `i..i+8` are strictly within `[0, n)`.
    unsafe {
        use core::arch::x86_64::*;
        let v_zero = _mm256_setzero_ps();
        let v_thresh = _mm256_set1_ps(thresh);
        let mask_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));

        while i + 8 < n {
            let v_prev = _mm256_loadu_ps(in_ptr.add(i - 1));
            let v_curr = _mm256_loadu_ps(in_ptr.add(i));
            let v_next = _mm256_loadu_ps(in_ptr.add(i + 1));

            let d_minus = _mm256_sub_ps(v_curr, v_prev);
            let d_plus = _mm256_sub_ps(v_curr, v_next);
            let morse_prod = _mm256_mul_ps(d_minus, d_plus);

            let mask_prod = _mm256_cmp_ps(morse_prod, v_zero, _CMP_GT_OQ);
            let mask_dm = _mm256_cmp_ps(d_minus, v_zero, _CMP_GT_OQ);
            let mask_dp = _mm256_cmp_ps(d_plus, v_zero, _CMP_GT_OQ);
            let mask_th = _mm256_cmp_ps(v_curr, v_thresh, _CMP_GT_OQ);

            let mask = _mm256_and_ps(
                _mm256_and_ps(mask_prod, mask_dm),
                _mm256_and_ps(mask_dp, mask_th),
            );
            let result = _mm256_and_ps(mask, v_curr);
            _mm256_storeu_ps(out_ptr.add(i), result);

            if !sal_ptr.is_null() {
                let sal = _mm256_and_ps(v_curr, mask_abs);
                _mm256_storeu_ps(sal_ptr.add(i), sal);
            }
            i += 8;
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `i >= 1` and `i + 4 < n` implies loads `i-1..i+5`
    // and stores `i..i+4` are strictly within `[0, n)`.
    unsafe {
        use core::arch::x86_64::*;
        let v_zero = _mm_setzero_ps();
        let v_thresh = _mm_set1_ps(thresh);
        let mask_abs = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));

        while i + 4 < n {
            let v_prev = _mm_loadu_ps(in_ptr.add(i - 1));
            let v_curr = _mm_loadu_ps(in_ptr.add(i));
            let v_next = _mm_loadu_ps(in_ptr.add(i + 1));

            let d_minus = _mm_sub_ps(v_curr, v_prev);
            let d_plus = _mm_sub_ps(v_curr, v_next);
            let morse_prod = _mm_mul_ps(d_minus, d_plus);

            let mask_prod = _mm_cmpgt_ps(morse_prod, v_zero);
            let mask_dm = _mm_cmpgt_ps(d_minus, v_zero);
            let mask_dp = _mm_cmpgt_ps(d_plus, v_zero);
            let mask_th = _mm_cmpgt_ps(v_curr, v_thresh);

            let mask = _mm_and_ps(_mm_and_ps(mask_prod, mask_dm), _mm_and_ps(mask_dp, mask_th));
            let result = _mm_and_ps(mask, v_curr);
            _mm_storeu_ps(out_ptr.add(i), result);

            if !sal_ptr.is_null() {
                let sal = _mm_and_ps(v_curr, mask_abs);
                _mm_storeu_ps(sal_ptr.add(i), sal);
            }
            i += 4;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `i >= 1` and `i + 4 < n` implies all accesses are in-bounds.
    unsafe {
        use core::arch::aarch64::*;
        let v_zero = vdupq_n_f32(0.0);
        let v_thresh = vdupq_n_f32(thresh);

        while i + 4 < n {
            let v_prev = vld1q_f32(in_ptr.add(i - 1));
            let v_curr = vld1q_f32(in_ptr.add(i));
            let v_next = vld1q_f32(in_ptr.add(i + 1));

            let d_minus = vsubq_f32(v_curr, v_prev);
            let d_plus = vsubq_f32(v_curr, v_next);
            let morse_prod = vmulq_f32(d_minus, d_plus);

            let mask_prod = vcgtq_f32(morse_prod, v_zero);
            let mask_dm = vcgtq_f32(d_minus, v_zero);
            let mask_dp = vcgtq_f32(d_plus, v_zero);
            let mask_th = vcgtq_f32(v_curr, v_thresh);

            let mask = vandq_u32(vandq_u32(mask_prod, mask_dm), vandq_u32(mask_dp, mask_th));
            let result = vreinterpretq_f32_u32(vandq_u32(mask, vreinterpretq_u32_f32(v_curr)));
            vst1q_f32(out_ptr.add(i), result);

            if !sal_ptr.is_null() {
                let sal = vabsq_f32(v_curr);
                vst1q_f32(sal_ptr.add(i), sal);
            }
            i += 4;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `i >= 1` and `i + 4 < n` implies all accesses are in-bounds.
    unsafe {
        use core::arch::wasm32::*;
        let v_zero = f32x4_splat(0.0);
        let v_thresh = f32x4_splat(thresh);

        while i + 4 < n {
            let v_prev = v128_load(in_ptr.add(i - 1) as *const v128);
            let v_curr = v128_load(in_ptr.add(i) as *const v128);
            let v_next = v128_load(in_ptr.add(i + 1) as *const v128);

            let d_minus = f32x4_sub(v_curr, v_prev);
            let d_plus = f32x4_sub(v_curr, v_next);
            let morse_prod = f32x4_mul(d_minus, d_plus);

            let mask_prod = f32x4_gt(morse_prod, v_zero);
            let mask_dm = f32x4_gt(d_minus, v_zero);
            let mask_dp = f32x4_gt(d_plus, v_zero);
            let mask_th = f32x4_gt(v_curr, v_thresh);

            let mask = v128_and(v128_and(mask_prod, mask_dm), v128_and(mask_dp, mask_th));
            let result = v128_and(mask, v_curr);
            v128_store(out_ptr.add(i) as *mut v128, result);

            if !sal_ptr.is_null() {
                let sal = f32x4_abs(v_curr);
                v128_store(sal_ptr.add(i) as *mut v128, sal);
            }
            i += 4;
        }
    }

    let _ = (in_ptr, out_ptr, sal_ptr);
    while i < n - 1 {
        let v_curr = input[i];
        let v_prev = input[i - 1];
        let v_next = input[i + 1];

        let d_minus = v_curr - v_prev;
        let d_plus = v_curr - v_next;
        let morse_prod = d_minus * d_plus;

        let is_spike = morse_prod > 0.0 && d_minus > 0.0 && d_plus > 0.0 && v_curr > thresh;
        output[i] = if is_spike { v_curr } else { 0.0 };

        if let Some(ref mut sal_buf) = salience {
            sal_buf[i] = abs_f32(v_curr);
        }
        i += 1;
    }
}

// ============================================================================
// Adaptive Morse Prior Blending SIMD Leaf
// ============================================================================

/// Blends `alpha * prior[i]` into zeroed (non-focal) bins of `output` using SIMD + scalar tail.
#[inline]
pub(crate) fn blend_zero_bins_with_prior_simd(output: &mut [f32], prior: &[f32], alpha: f32) {
    let n = output.len().min(prior.len());
    let out_ptr = output.as_mut_ptr();
    let prior_ptr = prior.as_ptr();
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `i + 8 <= n <= min(output.len(), prior.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let v_zero = _mm256_setzero_ps();
        let v_alpha = _mm256_set1_ps(alpha);

        while i + 8 <= n {
            let v_out = _mm256_loadu_ps(out_ptr.add(i));
            let v_prior = _mm256_loadu_ps(prior_ptr.add(i));

            let mask_zero = _mm256_cmp_ps(v_out, v_zero, _CMP_EQ_OQ);
            let blended_prior = _mm256_mul_ps(v_alpha, v_prior);
            let res = _mm256_blendv_ps(v_out, blended_prior, mask_zero);
            _mm256_storeu_ps(out_ptr.add(i), res);
            i += 8;
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `i + 4 <= n <= min(output.len(), prior.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let v_zero = _mm_setzero_ps();
        let v_alpha = _mm_set1_ps(alpha);

        while i + 4 <= n {
            let v_out = _mm_loadu_ps(out_ptr.add(i));
            let v_prior = _mm_loadu_ps(prior_ptr.add(i));

            let mask_zero = _mm_cmpeq_ps(v_out, v_zero);
            let blended_prior = _mm_mul_ps(v_alpha, v_prior);
            let res = _mm_or_ps(
                _mm_and_ps(mask_zero, blended_prior),
                _mm_andnot_ps(mask_zero, v_out),
            );
            _mm_storeu_ps(out_ptr.add(i), res);
            i += 4;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `i + 4 <= n <= min(output.len(), prior.len())`.
    unsafe {
        use core::arch::aarch64::*;
        let v_zero = vdupq_n_f32(0.0);
        let v_alpha = vdupq_n_f32(alpha);

        while i + 4 <= n {
            let v_out = vld1q_f32(out_ptr.add(i));
            let v_prior = vld1q_f32(prior_ptr.add(i));

            let mask_zero = vceqq_f32(v_out, v_zero);
            let blended_prior = vmulq_f32(v_alpha, v_prior);
            let res = vbslq_f32(mask_zero, blended_prior, v_out);
            vst1q_f32(out_ptr.add(i), res);
            i += 4;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `i + 4 <= n <= min(output.len(), prior.len())`.
    unsafe {
        use core::arch::wasm32::*;
        let v_zero = f32x4_splat(0.0);
        let v_alpha = f32x4_splat(alpha);

        while i + 4 <= n {
            let v_out = v128_load(out_ptr.add(i) as *const v128);
            let v_prior = v128_load(prior_ptr.add(i) as *const v128);

            let mask_zero = f32x4_eq(v_out, v_zero);
            let blended_prior = f32x4_mul(v_alpha, v_prior);
            let res = v128_bitselect(blended_prior, v_out, mask_zero);
            v128_store(out_ptr.add(i) as *mut v128, res);
            i += 4;
        }
    }

    let _ = (out_ptr, prior_ptr);
    while i < n {
        if output[i] == 0.0 {
            output[i] = alpha * prior[i];
        }
        i += 1;
    }
}
