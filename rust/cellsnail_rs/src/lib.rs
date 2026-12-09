//! cellsnail_rs: Allocation-free `#![no_std]` Rust SIMD & C-ABI library
//! for 1D chromosomal copy number variation (CNV), focal amplicon detection,
//! and multi-omic / structural geometric operators.
//!
//! Architecture (Tier 1 Verified — Safe Core / Thin FFI Shell):
//! - [`safe_core`]: `#![forbid(unsafe_code)]` pure computational and state-machine core operating
//!   strictly on bounds-checked slices, fixed-size arrays, and typed references.
//! - `simd`: Isolated Quad-SIMD leaf kernels (`AVX2`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`,
//!   and scalar fallback) exposing safe slice/scalar entry points.
//! - Crate root (`lib.rs`): `#[repr(C, align(64))]` `CellSnailArena` (`1,303,360 B`) and all 34
//!   exported `extern "C"` FFI shims with defensive null, alignment, bounds/overflow, and
//!   aliasing/overlap checks.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Intentional deterministic hardware trap on unrecoverable #![no_std] panic.
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: Intentional deterministic hardware trap on unrecoverable #![no_std] panic.
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn cellsnail_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod safe_core;
mod simd;

// Re-export pure numerical, validation, and SIMD leaf utilities at crate root for API compatibility.
pub use safe_core::{
    abs_f32, abs_f64, exp_decay_20, sqrt_scalar_f32, sqrt_scalar_f64, ulp_polish_vec3,
    validate_genomic_coordinates, validate_genomic_intervals,
};
pub use simd::{simd_dot_f32, sqrt_f32, sqrt_f64};

// ============================================================================
// Constants & Static Arena Geometry (< 2.0 MB SRAM)
// ============================================================================

pub const SPATIAL_SIZE: usize = 16384;
pub const RING_BUFFER_SIZE: usize = 131072;
pub const GENOTYPE_TENSOR_SIZE: usize = 160;
pub const MULTIOMIC_COV_SIZE: usize = 36;
pub const CRYOEM_SLAB_SIZE: usize = 32768;
pub const SE3_TWISTS_SIZE: usize = 6144;
pub const CONTACT_EDGES_SIZE: usize = 8192;

/// Fixed-layout static arena strictly `< 2.0 MB` SRAM with 64-byte alignment.
/// Total size: exactly `1,303,360` bytes (`<= 1,450,000 B < 2,097,152 B`).
#[repr(C, align(64))]
pub struct CellSnailArena {
    pub spatial_input: [f32; SPATIAL_SIZE],           // 65,536 B (offset 0)
    pub spatial_output: [f32; SPATIAL_SIZE],          // 65,536 B (offset 65,536)
    pub salience_map: [f32; SPATIAL_SIZE],            // 65,536 B (offset 131,072)
    pub curl_buffer: [f32; SPATIAL_SIZE],             // 65,536 B (offset 196,608)
    pub ring_buffer: [f32; RING_BUFFER_SIZE],         // 524,288 B (offset 262,144)
    pub cell_cycle_mask: [f32; SPATIAL_SIZE],         // 65,536 B (offset 786,432)
    pub genotype_tensor: [f32; GENOTYPE_TENSOR_SIZE], // 640 B (offset 851,968)
    pub trajectory_buffer: [f32; SPATIAL_SIZE],       // 65,536 B (offset 852,608)
    pub sheaf_coboundary: [f32; SPATIAL_SIZE],        // 65,536 B (offset 918,144)
    pub multiomic_cov: [f32; MULTIOMIC_COV_SIZE],     // 144 B (offset 983,680)
    pub _pad: [u8; 48],                               // 48 B (offset 983,824)
    pub cryoem_slab_in: [f32; CRYOEM_SLAB_SIZE],      // 131,072 B (offset 983,872)
    pub cryoem_slab_out: [f32; CRYOEM_SLAB_SIZE],     // 131,072 B (offset 1,114,944)
    pub se3_twists: [f32; SE3_TWISTS_SIZE],           // 24,576 B (offset 1,246,016)
    pub contact_edges: [u32; CONTACT_EDGES_SIZE],     // 32,768 B (offset 1,270,592)
}

// Compile-time static assertions proving residency and alignment (Theorems 2.11, 2.20–2.22)
const _: () = assert!(core::mem::size_of::<CellSnailArena>() <= 1_450_000);
const _: () = assert!(core::mem::size_of::<CellSnailArena>() <= 2_097_152);
const _: () = assert!(core::mem::size_of::<CellSnailArena>() == 1_303_360);
const _: () = assert!(core::mem::size_of::<CellSnailArena>().is_multiple_of(64));
const _: () = assert!(core::mem::align_of::<CellSnailArena>() == 64);

const _: () = assert!(core::mem::offset_of!(CellSnailArena, spatial_input) == 0);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, spatial_output) == 65_536);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, salience_map) == 131_072);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, curl_buffer) == 196_608);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, ring_buffer) == 262_144);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, cell_cycle_mask) == 786_432);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, genotype_tensor) == 851_968);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, trajectory_buffer) == 852_608);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, sheaf_coboundary) == 918_144);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, multiomic_cov) == 983_680);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, _pad) == 983_824);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, cryoem_slab_in) == 983_872);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, cryoem_slab_out) == 1_114_944);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, se3_twists) == 1_246_016);
const _: () = assert!(core::mem::offset_of!(CellSnailArena, contact_edges) == 1_270_592);

impl CellSnailArena {
    pub const fn new() -> Self {
        Self {
            spatial_input: [0.0; SPATIAL_SIZE],
            spatial_output: [0.0; SPATIAL_SIZE],
            salience_map: [0.0; SPATIAL_SIZE],
            curl_buffer: [0.0; SPATIAL_SIZE],
            ring_buffer: [0.0; RING_BUFFER_SIZE],
            cell_cycle_mask: [0.0; SPATIAL_SIZE],
            genotype_tensor: [0.0; GENOTYPE_TENSOR_SIZE],
            trajectory_buffer: [0.0; SPATIAL_SIZE],
            sheaf_coboundary: [0.0; SPATIAL_SIZE],
            multiomic_cov: [0.0; MULTIOMIC_COV_SIZE],
            _pad: [0; 48],
            cryoem_slab_in: [0.0; CRYOEM_SLAB_SIZE],
            cryoem_slab_out: [0.0; CRYOEM_SLAB_SIZE],
            se3_twists: [0.0; SE3_TWISTS_SIZE],
            contact_edges: [0; CONTACT_EDGES_SIZE],
        }
    }

    pub fn reset(&mut self) {
        self.spatial_input.fill(0.0);
        self.spatial_output.fill(0.0);
        self.salience_map.fill(0.0);
        self.curl_buffer.fill(0.0);
        self.ring_buffer.fill(0.0);
        self.cell_cycle_mask.fill(0.0);
        self.genotype_tensor.fill(0.0);
        self.trajectory_buffer.fill(0.0);
        self.sheaf_coboundary.fill(0.0);
        self.multiomic_cov.fill(0.0);
        self._pad.fill(0);
        self.cryoem_slab_in.fill(0.0);
        self.cryoem_slab_out.fill(0.0);
        self.se3_twists.fill(0.0);
        self.contact_edges.fill(0);
    }
}

impl Default for CellSnailArena {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(C, align(64))]
struct GlobalArenaCell(core::cell::UnsafeCell<CellSnailArena>);

// SAFETY: C-ABI callers manage external synchronization when mutating the global static arena.
unsafe impl Sync for GlobalArenaCell {}

static GLOBAL_CELLSNAIL_ARENA: GlobalArenaCell =
    GlobalArenaCell(core::cell::UnsafeCell::new(CellSnailArena::new()));

// ============================================================================
// Genomic Coordinate Types & Constants
// ============================================================================

/// Represents a 1D genomic locus interval `(chrom_id, start, end)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenomicInterval {
    pub chrom_id: u32,
    pub start: u64,
    pub end: u64,
}

const _: () = assert!(core::mem::size_of::<GenomicInterval>() == 24);

impl GenomicInterval {
    pub const fn new(chrom_id: u32, start: u64, end: u64) -> Self {
        Self {
            chrom_id,
            start,
            end,
        }
    }
}

pub const GENOMIC_VALID: i32 = 0;
pub const ERR_GENOMIC_NULL_OR_EMPTY: i32 = -1;
pub const ERR_GENOMIC_INVERTED_COORDINATES: i32 = -2;
pub const ERR_GENOMIC_UNSORTED_CHROMOSOMES: i32 = -3;
pub const ERR_GENOMIC_UNSORTED_POSITIONS: i32 = -4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenomicValidationError {
    NullOrEmpty,
    InvertedCoordinates {
        index: usize,
        chrom_id: u32,
        start: u64,
        end: u64,
    },
    UnsortedChromosomes {
        index: usize,
        prev_chrom: u32,
        next_chrom: u32,
    },
    UnsortedPositions {
        index: usize,
        chrom_id: u32,
        prev_start: u64,
        next_start: u64,
    },
}

impl GenomicValidationError {
    pub fn error_code(&self) -> i32 {
        match self {
            Self::NullOrEmpty => ERR_GENOMIC_NULL_OR_EMPTY,
            Self::InvertedCoordinates { .. } => ERR_GENOMIC_INVERTED_COORDINATES,
            Self::UnsortedChromosomes { .. } => ERR_GENOMIC_UNSORTED_CHROMOSOMES,
            Self::UnsortedPositions { .. } => ERR_GENOMIC_UNSORTED_POSITIONS,
        }
    }
}

// ============================================================================
// FFI Defensive Boundary Helpers
// ============================================================================

#[inline(always)]
fn is_aligned_64<T>(ptr: *const T) -> bool {
    !ptr.is_null() && ((ptr as usize) & 63) == 0
}

#[inline(always)]
fn ptr_aligned_or_null<T>(ptr: *const T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn ptr_mut_aligned_or_null<T>(ptr: *mut T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn byte_ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes)
}

// ============================================================================
// Genomic Coordinate Validation & 1D Morse Gate FFI Shims
// ============================================================================

/// Validates parallel genomic coordinate arrays `(chrom_ids, starts, ends)` via C-ABI.
///
/// # Safety
/// `chrom_ids`, `starts`, and `ends` must be non-null, aligned pointers to `n` valid elements.
#[no_mangle]
pub unsafe extern "C" fn validate_genomic_coordinates_c(
    chrom_ids: *const u32,
    starts: *const u64,
    ends: *const u64,
    n: usize,
) -> i32 {
    if chrom_ids.is_null()
        || starts.is_null()
        || ends.is_null()
        || !chrom_ids.is_aligned()
        || !starts.is_aligned()
        || !ends.is_aligned()
        || n == 0
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    if safe_core::checked_slice_bytes(n, core::mem::size_of::<u64>()).is_none() {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let c_slice = core::slice::from_raw_parts(chrom_ids, n);
    let s_slice = core::slice::from_raw_parts(starts, n);
    let e_slice = core::slice::from_raw_parts(ends, n);
    safe_core::validate_genomic_coordinates(c_slice, s_slice, e_slice)
}

/// Validates an array of [`GenomicInterval`] structs via C-ABI.
///
/// # Safety
/// `intervals` must be a non-null, aligned pointer to `n` valid `GenomicInterval` elements.
#[no_mangle]
pub unsafe extern "C" fn validate_genomic_intervals_c(
    intervals: *const GenomicInterval,
    n: usize,
) -> i32 {
    if intervals.is_null() || !intervals.is_aligned() || n == 0 {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    if safe_core::checked_slice_bytes(n, core::mem::size_of::<GenomicInterval>()).is_none() {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let slice = core::slice::from_raw_parts(intervals, n);
    match safe_core::validate_genomic_intervals(slice) {
        Ok(()) => GENOMIC_VALID,
        Err(err) => err.error_code(),
    }
}

/// 1D discrete Morse innovation gate for genomic coordinate arrays.
///
/// # Safety
/// `in_ptr` and `out_ptr` (and optional `salience_ptr`) must be aligned, non-overlapping
/// pointers to at least `n` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn morse_gate_1d_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    n: usize,
    mad_floor: f32,
    tau: f32,
) {
    if in_ptr.is_null()
        || out_ptr.is_null()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || !ptr_mut_aligned_or_null(salience_ptr)
        || n == 0
    {
        return;
    }
    let Some(bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes) {
        return;
    }
    if !salience_ptr.is_null()
        && (byte_ranges_overlap(in_ptr as usize, bytes, salience_ptr as usize, bytes)
            || byte_ranges_overlap(out_ptr as usize, bytes, salience_ptr as usize, bytes))
    {
        return;
    }

    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    let sal_slice = if salience_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_ptr, n))
    };
    safe_core::morse_gate_1d_f32(in_slice, out_slice, sal_slice, mad_floor, tau);
}

/// 1D Morse gate dropout filter for single-cell genomic coordinate arrays.
///
/// # Safety
/// Same pointer requirements as [`morse_gate_1d_f32`].
#[no_mangle]
pub unsafe extern "C" fn morse_dropout_filter_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    n: usize,
    mad_floor: f32,
    tau: f32,
) {
    morse_gate_1d_f32(in_ptr, out_ptr, salience_ptr, n, mad_floor, tau);
}

/// 1D discrete Morse innovation gate with genomic coordinate validation and
/// chromosome boundary-aware finite difference stencil resets.
///
/// # Safety
/// All required pointers must be non-null, aligned, and output buffers must not overlap inputs or each other.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn morse_gate_genomic_f32(
    chrom_ids: *const u32,
    starts: *const u64,
    ends: *const u64,
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    n: usize,
    mad_floor: f32,
    tau: f32,
) -> i32 {
    if chrom_ids.is_null()
        || starts.is_null()
        || ends.is_null()
        || in_ptr.is_null()
        || out_ptr.is_null()
        || !chrom_ids.is_aligned()
        || !starts.is_aligned()
        || !ends.is_aligned()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || !ptr_mut_aligned_or_null(salience_ptr)
        || n == 0
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let Some(f32_bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    };
    let Some(u64_bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<u64>()) else {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    };
    let u32_bytes = f32_bytes;

    let overlaps_inputs = |addr: usize, bytes: usize| -> bool {
        byte_ranges_overlap(in_ptr as usize, f32_bytes, addr, bytes)
            || byte_ranges_overlap(chrom_ids as usize, u32_bytes, addr, bytes)
            || byte_ranges_overlap(starts as usize, u64_bytes, addr, bytes)
            || byte_ranges_overlap(ends as usize, u64_bytes, addr, bytes)
    };
    if overlaps_inputs(out_ptr as usize, f32_bytes) {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    if !salience_ptr.is_null()
        && (overlaps_inputs(salience_ptr as usize, f32_bytes)
            || byte_ranges_overlap(out_ptr as usize, f32_bytes, salience_ptr as usize, f32_bytes))
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }

    let c_slice = core::slice::from_raw_parts(chrom_ids, n);
    let s_slice = core::slice::from_raw_parts(starts, n);
    let e_slice = core::slice::from_raw_parts(ends, n);
    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    let sal_slice = if salience_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_ptr, n))
    };

    safe_core::morse_gate_genomic_f32(
        c_slice, s_slice, e_slice, in_slice, out_slice, sal_slice, mad_floor, tau,
    )
}

/// 1D discrete Morse gate with [`GenomicInterval`] structs and boundary resets.
///
/// # Safety
/// All required pointers must be non-null, aligned, and output buffers must not overlap inputs or each other.
#[no_mangle]
pub unsafe extern "C" fn morse_gate_genomic_intervals_f32(
    intervals: *const GenomicInterval,
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    n: usize,
    mad_floor: f32,
    tau: f32,
) -> i32 {
    if intervals.is_null()
        || in_ptr.is_null()
        || out_ptr.is_null()
        || !intervals.is_aligned()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || !ptr_mut_aligned_or_null(salience_ptr)
        || n == 0
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let Some(f32_bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    };
    let Some(iv_bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<GenomicInterval>())
    else {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    };

    if byte_ranges_overlap(in_ptr as usize, f32_bytes, out_ptr as usize, f32_bytes)
        || byte_ranges_overlap(intervals as usize, iv_bytes, out_ptr as usize, f32_bytes)
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    if !salience_ptr.is_null()
        && (byte_ranges_overlap(in_ptr as usize, f32_bytes, salience_ptr as usize, f32_bytes)
            || byte_ranges_overlap(
                intervals as usize,
                iv_bytes,
                salience_ptr as usize,
                f32_bytes,
            )
            || byte_ranges_overlap(out_ptr as usize, f32_bytes, salience_ptr as usize, f32_bytes))
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }

    let iv_slice = core::slice::from_raw_parts(intervals, n);
    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    let sal_slice = if salience_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_ptr, n))
    };

    safe_core::morse_gate_genomic_intervals_f32(
        iv_slice, in_slice, out_slice, sal_slice, mad_floor, tau,
    )
}

/// Adaptive Morse dropout filter with low-rank shrinkage prior blending.
///
/// # Safety
/// Required pointers must be non-null, aligned, and output buffers must not overlap inputs or each other.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn morse_dropout_filter_adaptive_f32(
    in_ptr: *const f32,
    prior_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    n: usize,
    mad_floor: f32,
    tau: f32,
    lambda_blend: f32,
) {
    if in_ptr.is_null()
        || out_ptr.is_null()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || !ptr_aligned_or_null(prior_ptr)
        || !ptr_mut_aligned_or_null(salience_ptr)
        || n == 0
    {
        return;
    }
    let Some(bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes)
        || (!prior_ptr.is_null()
            && byte_ranges_overlap(prior_ptr as usize, bytes, out_ptr as usize, bytes))
    {
        return;
    }
    if !salience_ptr.is_null()
        && (byte_ranges_overlap(in_ptr as usize, bytes, salience_ptr as usize, bytes)
            || byte_ranges_overlap(out_ptr as usize, bytes, salience_ptr as usize, bytes)
            || (!prior_ptr.is_null()
                && byte_ranges_overlap(prior_ptr as usize, bytes, salience_ptr as usize, bytes)))
    {
        return;
    }

    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let prior_slice = if prior_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(prior_ptr, n))
    };
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    let sal_slice = if salience_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_ptr, n))
    };

    safe_core::morse_dropout_filter_adaptive_f32(
        in_slice,
        prior_slice,
        out_slice,
        sal_slice,
        mad_floor,
        tau,
        lambda_blend,
    );
}

/// Multi-scale plateau smoothing with boundary pinning on broad CNVs (Theorem 2.17).
///
/// # Safety
/// `in_ptr` and `out_ptr` must be non-null, aligned, non-overlapping pointers to `n` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn morse_plateau_filter_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    n: usize,
    window_size: usize,
) {
    if in_ptr.is_null()
        || out_ptr.is_null()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || n == 0
    {
        return;
    }
    let Some(bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes) {
        return;
    }
    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    safe_core::morse_plateau_filter_f32(in_slice, out_slice, window_size);
}

/// Chromosome-boundary-aware multi-scale plateau filter (`morse_plateau_filter_genomic_f32`).
///
/// Validates non-decreasing `chrom_ids` and isolates plateau smoothing within each chromosome run.
///
/// # Safety
/// `chrom_ids`, `in_ptr`, and `out_ptr` must be non-null, aligned pointers to `n` elements,
/// and `out_ptr` must not overlap `in_ptr` or `chrom_ids`.
#[no_mangle]
pub unsafe extern "C" fn morse_plateau_filter_genomic_f32(
    chrom_ids: *const u32,
    in_ptr: *const f32,
    out_ptr: *mut f32,
    n: usize,
    window_size: usize,
) -> i32 {
    if chrom_ids.is_null()
        || in_ptr.is_null()
        || out_ptr.is_null()
        || !chrom_ids.is_aligned()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || n == 0
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let Some(bytes) = safe_core::checked_slice_bytes(n, core::mem::size_of::<f32>()) else {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes)
        || byte_ranges_overlap(chrom_ids as usize, bytes, out_ptr as usize, bytes)
    {
        return ERR_GENOMIC_NULL_OR_EMPTY;
    }
    let c_slice = core::slice::from_raw_parts(chrom_ids, n);
    let in_slice = core::slice::from_raw_parts(in_ptr, n);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, n);
    safe_core::morse_plateau_filter_genomic_f32(c_slice, in_slice, out_slice, window_size)
}

// ============================================================================
// Continuity Clutter Filter & Cell-Cycle Deconfounder FFI Shims
// ============================================================================

/// Continuity clutter filter projecting `[t_steps, n]` state observations into `H_clock (+) H_nope`.
///
/// # Safety
/// `in_ptr` and `out_ptr` must be non-null, aligned, non-overlapping pointers to `t_steps * n` `f32` elements.
/// If non-null, `clock_mask` must point to `n` non-overlapping `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn continuity_clutter_filter_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    clock_mask: *mut u8,
    n: usize,
    t_steps: usize,
) {
    if in_ptr.is_null()
        || out_ptr.is_null()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || n == 0
        || t_steps == 0
    {
        return;
    }
    let Some(total) = n.checked_mul(t_steps) else {
        return;
    };
    let Some(bytes) = safe_core::checked_slice_bytes(total, core::mem::size_of::<f32>()) else {
        return;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes) {
        return;
    }
    if !clock_mask.is_null()
        && (byte_ranges_overlap(in_ptr as usize, bytes, clock_mask as usize, n)
            || byte_ranges_overlap(out_ptr as usize, bytes, clock_mask as usize, n))
    {
        return;
    }

    let in_slice = core::slice::from_raw_parts(in_ptr, total);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, total);
    let cm_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(clock_mask, n))
    };
    safe_core::continuity_clutter_filter_f32(in_slice, out_slice, cm_slice, n, t_steps);
}

/// Cell-cycle deconfounder filtering periodic/flicker state observations.
///
/// # Safety
/// Same pointer requirements as [`continuity_clutter_filter_f32`].
#[no_mangle]
pub unsafe extern "C" fn cell_cycle_deconfounder_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    clock_mask: *mut u8,
    n: usize,
    t_steps: usize,
) {
    continuity_clutter_filter_f32(in_ptr, out_ptr, clock_mask, n, t_steps);
}

// ============================================================================
// Skew Triad Step & Slow-Fast Spherical Cascade FFI Shims
// ============================================================================

/// Skew-symmetric bilinear triad step with exact spherical retraction.
///
/// # Safety
/// `u`, `v`, and `out` must be aligned pointers to `dim` `f32` elements. If non-null, `w` must be
/// an aligned pointer to `min(dim, 1024)^3` `f32` elements. In-place aliasing (`out == v` or `u`)
/// is safely handled via stack buffering.
#[no_mangle]
pub unsafe extern "C" fn skew_triad_step_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    out: *mut f32,
    dim: usize,
) {
    if u.is_null()
        || v.is_null()
        || out.is_null()
        || !u.is_aligned()
        || !v.is_aligned()
        || !out.is_aligned()
        || !ptr_aligned_or_null(w)
        || dim == 0
    {
        return;
    }
    let d = dim.min(safe_core::MAX_TRIAD_DIM);
    let w_len = if w.is_null() {
        0
    } else {
        let Some(wl) = d.checked_mul(d).and_then(|dd| dd.checked_mul(d)) else {
            return;
        };
        if safe_core::checked_slice_bytes(wl, core::mem::size_of::<f32>()).is_none() {
            return;
        }
        wl
    };

    let mut u_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    let mut v_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), d);
    core::ptr::copy_nonoverlapping(v, v_buf.as_mut_ptr(), d);

    let mut out_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    {
        let w_opt = if w.is_null() {
            None
        } else {
            Some(core::slice::from_raw_parts(w, w_len))
        };
        safe_core::skew_triad_step_f32(&u_buf[..d], &v_buf[..d], w_opt, &mut out_buf[..d]);
    }
    core::ptr::copy_nonoverlapping(out_buf.as_ptr(), out, d);
}

/// Genotype tiebreaker via skew-symmetric retraction.
///
/// # Safety
/// Same pointer requirements as [`skew_triad_step_f32`].
#[no_mangle]
pub unsafe extern "C" fn genotype_tiebreaker_so10_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    out: *mut f32,
    dim: usize,
) {
    skew_triad_step_f32(u, v, w, out, dim);
}

/// 16-step unrolled spherical velocity integration cascade (`||v_16|| == ||v_0||`).
///
/// # Safety
/// `v0` and `out` must be aligned pointers to `dim` `f32` elements, and `u_seq` must be an aligned
/// pointer to `16 * dim` `f32` elements (`out` must not overlap `u_seq`; `out == v0` is safe).
#[no_mangle]
pub unsafe extern "C" fn slow_fast_cascade_k16_f32(
    v0: *const f32,
    u_seq: *const f32,
    gamma: f32,
    out: *mut f32,
    dim: usize,
) {
    if v0.is_null()
        || u_seq.is_null()
        || out.is_null()
        || !v0.is_aligned()
        || !u_seq.is_aligned()
        || !out.is_aligned()
        || !gamma.is_finite()
        || dim == 0
    {
        return;
    }
    let Some(u_elems) = 16usize.checked_mul(dim) else {
        return;
    };
    let Some(u_bytes) = safe_core::checked_slice_bytes(u_elems, core::mem::size_of::<f32>()) else {
        return;
    };
    let d = dim.min(safe_core::MAX_TRIAD_DIM);
    let d_bytes = d * core::mem::size_of::<f32>();
    if byte_ranges_overlap(u_seq as usize, u_bytes, out as usize, d_bytes) {
        return;
    }

    let mut v0_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    core::ptr::copy_nonoverlapping(v0, v0_buf.as_mut_ptr(), d);
    let u_slice = core::slice::from_raw_parts(u_seq, u_elems);

    let mut out_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    safe_core::slow_fast_cascade_k16_f32(&v0_buf[..d], u_slice, gamma, &mut out_buf[..d], dim);
    core::ptr::copy_nonoverlapping(out_buf.as_ptr(), out, d);
}

/// Pseudotime spherical velocity integration cascade.
///
/// # Safety
/// Same pointer requirements as [`slow_fast_cascade_k16_f32`].
#[no_mangle]
pub unsafe extern "C" fn pseudotime_spherical_cascade_f32(
    v0: *const f32,
    u_seq: *const f32,
    gamma: f32,
    out: *mut f32,
    dim: usize,
) {
    slow_fast_cascade_k16_f32(v0, u_seq, gamma, out, dim);
}

// ============================================================================
// Contact Sheaf SE(2) & Huber Soft-Clamping FFI Shims
// ============================================================================

/// `SE(2)` cellular sheaf coboundary solver enforcing unilateral non-penetration.
///
/// # Safety
/// `out_dx` and `out_dy` must be non-null, aligned writable pointers.
#[no_mangle]
pub unsafe extern "C" fn contact_sheaf_se2_step_f32(
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
    hit_wall: *mut u8,
) {
    if out_dx.is_null() || out_dy.is_null() || !out_dx.is_aligned() || !out_dy.is_aligned() {
        return;
    }
    let (ox, oy, hit) = safe_core::contact_sheaf_se2_step_f32(dx, dy, nx, ny);
    *out_dx = ox;
    *out_dy = oy;
    if !hit_wall.is_null() {
        *hit_wall = hit;
    }
}

/// Spatial tissue sheaf solver.
///
/// # Safety
/// Same pointer requirements as [`contact_sheaf_se2_step_f32`].
#[no_mangle]
pub unsafe extern "C" fn spatial_tissue_sheaf_solver_f32(
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
    hit_wall: *mut u8,
) {
    contact_sheaf_se2_step_f32(dx, dy, nx, ny, out_dx, out_dy, hit_wall);
}

/// `SE(2)` cellular sheaf coboundary solver with Huber soft-clamping.
///
/// # Safety
/// `out_dx` and `out_dy` must be non-null, aligned writable pointers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn contact_sheaf_se2_step_adaptive_f32(
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    delta_jitter: f32,
    huber_delta: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
    hit_wall: *mut u8,
) {
    if out_dx.is_null() || out_dy.is_null() || !out_dx.is_aligned() || !out_dy.is_aligned() {
        return;
    }
    let (ox, oy, hit) =
        safe_core::contact_sheaf_se2_step_adaptive_f32(dx, dy, nx, ny, delta_jitter, huber_delta);
    *out_dx = ox;
    *out_dy = oy;
    if !hit_wall.is_null() {
        *hit_wall = hit;
    }
}

/// Spatial tissue sheaf solver with Huber soft-clamping.
///
/// # Safety
/// Same pointer requirements as [`contact_sheaf_se2_step_adaptive_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn spatial_tissue_sheaf_solver_huber_f32(
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    delta_jitter: f32,
    huber_delta: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
    hit_wall: *mut u8,
) {
    contact_sheaf_se2_step_adaptive_f32(
        dx,
        dy,
        nx,
        ny,
        delta_jitter,
        huber_delta,
        out_dx,
        out_dy,
        hit_wall,
    );
}

// ============================================================================
// Kelvin-Mandel SO(6) Rotor & Shrinkage FFI Shims
// ============================================================================

/// Kelvin-Mandel `SO(6)` rotor lifting `SO(3)` rotation to 6x6 Voigt covariance with exact trace conservation.
///
/// # Safety
/// `rot3` must be an aligned pointer to 9 `f32` elements. Optional `cov6`, `rotor6`, `cov6_out`, if
/// non-null, must be aligned pointers to 36 `f32` elements (aliasing handled safely via stack buffering).
#[no_mangle]
pub unsafe extern "C" fn kelvin_mandel_so6_rotor_f32(
    rot3: *const f32,
    cov6: *const f32,
    rotor6: *mut f32,
    cov6_out: *mut f32,
) {
    if rot3.is_null()
        || !rot3.is_aligned()
        || !ptr_aligned_or_null(cov6)
        || !ptr_mut_aligned_or_null(rotor6)
        || !ptr_mut_aligned_or_null(cov6_out)
    {
        return;
    }
    let mut r3_buf = [0.0f32; 9];
    core::ptr::copy_nonoverlapping(rot3, r3_buf.as_mut_ptr(), 9);

    let mut cov_buf = [0.0f32; 36];
    let cov_opt = if cov6.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(cov6, cov_buf.as_mut_ptr(), 36);
        Some(&cov_buf)
    };

    let mut m_buf = [0.0f32; 36];
    let mut out_buf = [0.0f32; 36];
    safe_core::kelvin_mandel_so6_rotor_f32(
        &r3_buf,
        cov_opt,
        if rotor6.is_null() {
            None
        } else {
            Some(&mut m_buf)
        },
        if cov6_out.is_null() {
            None
        } else {
            Some(&mut out_buf)
        },
    );

    if !rotor6.is_null() {
        core::ptr::copy_nonoverlapping(m_buf.as_ptr(), rotor6, 36);
    }
    if !cov6.is_null() && !cov6_out.is_null() {
        core::ptr::copy_nonoverlapping(out_buf.as_ptr(), cov6_out, 36);
    }
}

/// Multi-omic covariance rotor.
///
/// # Safety
/// Same pointer requirements as [`kelvin_mandel_so6_rotor_f32`].
#[no_mangle]
pub unsafe extern "C" fn multiomic_covariance_rotor_f32(
    rot3: *const f32,
    cov6: *const f32,
    rotor6: *mut f32,
    cov6_out: *mut f32,
) {
    kelvin_mandel_so6_rotor_f32(rot3, cov6, rotor6, cov6_out);
}

/// `SO(6)` Kelvin-Mandel rotor with trace-preserving Ledoit-Wolf shrinkage (Theorem 2.19).
///
/// # Safety
/// Same pointer requirements as [`kelvin_mandel_so6_rotor_f32`].
#[no_mangle]
pub unsafe extern "C" fn multiomic_covariance_rotor_shrinkage_f32(
    rot3: *const f32,
    cov6: *const f32,
    alpha_shrink: f32,
    rotor6: *mut f32,
    cov6_out: *mut f32,
) {
    if rot3.is_null()
        || !rot3.is_aligned()
        || !ptr_aligned_or_null(cov6)
        || !ptr_mut_aligned_or_null(rotor6)
        || !ptr_mut_aligned_or_null(cov6_out)
    {
        return;
    }
    let mut r3_buf = [0.0f32; 9];
    core::ptr::copy_nonoverlapping(rot3, r3_buf.as_mut_ptr(), 9);

    let mut cov_buf = [0.0f32; 36];
    let cov_opt = if cov6.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(cov6, cov_buf.as_mut_ptr(), 36);
        Some(&cov_buf)
    };

    let mut m_buf = [0.0f32; 36];
    let mut out_buf = [0.0f32; 36];
    safe_core::multiomic_covariance_rotor_shrinkage_f32(
        &r3_buf,
        cov_opt,
        alpha_shrink,
        if rotor6.is_null() {
            None
        } else {
            Some(&mut m_buf)
        },
        if cov6_out.is_null() || cov6.is_null() {
            None
        } else {
            Some(&mut out_buf)
        },
    );

    if !rotor6.is_null() {
        core::ptr::copy_nonoverlapping(m_buf.as_ptr(), rotor6, 36);
    }
    if !cov6.is_null() && !cov6_out.is_null() {
        core::ptr::copy_nonoverlapping(out_buf.as_ptr(), cov6_out, 36);
    }
}

// ============================================================================
// Arena Lifecycle FFI Shims
// ============================================================================

#[no_mangle]
pub extern "C" fn cellsnail_arena_size_bytes() -> usize {
    core::mem::size_of::<CellSnailArena>()
}

/// Zero-initializes a caller-owned 64-byte aligned [`CellSnailArena`] in-place without stack spill.
///
/// # Safety
/// If `arena` is non-null and 64-byte aligned, it must point to at least `1,303,360` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn cellsnail_arena_init(arena: *mut CellSnailArena) {
    if is_aligned_64(arena) {
        core::ptr::write_bytes(arena as *mut u8, 0, core::mem::size_of::<CellSnailArena>());
    }
}

/// Resets a 64-byte aligned [`CellSnailArena`] to zeros.
///
/// # Safety
/// If `arena` is non-null and 64-byte aligned, it must point to a valid [`CellSnailArena`].
#[no_mangle]
pub unsafe extern "C" fn cellsnail_arena_reset(arena: *mut CellSnailArena) {
    if is_aligned_64(arena) {
        (*arena).reset();
    }
}

#[no_mangle]
pub extern "C" fn cellsnail_arena_global() -> *mut CellSnailArena {
    GLOBAL_CELLSNAIL_ARENA.0.get()
}

// ============================================================================
// v0.3.0 3D Structural FFI Shims (Theorems 2.20–2.22)
// ============================================================================

/// 3D slab exterior-curl + 3-point discrete Morse gate + strided stack MAD floor (Theorem 2.22).
///
/// # Safety
/// `in_ptr`, `out_ptr`, and optional `salience_ptr` must be aligned, non-overlapping pointers to
/// `nx * ny * nz` `f32` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cellsnail_cryoem_morse_3d_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    nx: usize,
    ny: usize,
    nz: usize,
    mad_floor: f32,
    tau: f32,
) {
    if in_ptr.is_null()
        || out_ptr.is_null()
        || !in_ptr.is_aligned()
        || !out_ptr.is_aligned()
        || !ptr_mut_aligned_or_null(salience_ptr)
        || nx == 0
        || ny == 0
        || nz == 0
    {
        return;
    }
    let Some(total) = nx.checked_mul(ny).and_then(|xy| xy.checked_mul(nz)) else {
        return;
    };
    let Some(bytes) = safe_core::checked_slice_bytes(total, core::mem::size_of::<f32>()) else {
        return;
    };
    if byte_ranges_overlap(in_ptr as usize, bytes, out_ptr as usize, bytes) {
        return;
    }
    if !salience_ptr.is_null()
        && (byte_ranges_overlap(in_ptr as usize, bytes, salience_ptr as usize, bytes)
            || byte_ranges_overlap(out_ptr as usize, bytes, salience_ptr as usize, bytes))
    {
        return;
    }

    let in_slice = core::slice::from_raw_parts(in_ptr, total);
    let out_slice = core::slice::from_raw_parts_mut(out_ptr, total);
    let sal_slice = if salience_ptr.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_ptr, total))
    };
    safe_core::cellsnail_cryoem_morse_3d_f32(
        in_slice, out_slice, sal_slice, nx, ny, nz, mad_floor, tau,
    );
}

/// Cryo-EM sidechain Morse filter.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_cryoem_morse_3d_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cryoem_sidechain_morse_filter(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    nx: usize,
    ny: usize,
    nz: usize,
    mad_floor: f32,
    tau: f32,
) {
    cellsnail_cryoem_morse_3d_f32(in_ptr, out_ptr, salience_ptr, nx, ny, nz, mad_floor, tau);
}

/// Exported alias with `_f32` suffix for C linkage parity.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_cryoem_morse_3d_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cryoem_sidechain_morse_filter_f32(
    in_ptr: *const f32,
    out_ptr: *mut f32,
    salience_ptr: *mut f32,
    nx: usize,
    ny: usize,
    nz: usize,
    mad_floor: f32,
    tau: f32,
) {
    cellsnail_cryoem_morse_3d_f32(in_ptr, out_ptr, salience_ptr, nx, ny, nz, mad_floor, tau);
}

/// Iterative unilateral `SE(3)` contact coboundary relaxation + per-residue leverage score (Theorem 2.20).
///
/// # Safety
/// `coords` (`3 * n_res` `f32`) and `edges` (`2 * n_edg` `u32`) must be aligned and valid.
/// Optional outputs (`twists_out`, `eta_out`, `penetration_res`) must be aligned and non-overlapping
/// with inputs and each other.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cellsnail_contact_sheaf_se3_f32(
    coords: *const f32,
    edges: *const u32,
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: *const f32,
    num_iters: usize,
    twists_out: *mut f32,
    eta_out: *mut f32,
    penetration_res: *mut f32,
) {
    if coords.is_null()
        || edges.is_null()
        || !coords.is_aligned()
        || !edges.is_aligned()
        || !ptr_aligned_or_null(mut_twist)
        || !ptr_mut_aligned_or_null(twists_out)
        || !ptr_mut_aligned_or_null(eta_out)
        || !ptr_mut_aligned_or_null(penetration_res)
        || num_residues == 0
    {
        return;
    }

    let n_res = num_residues.min(safe_core::MAX_SE3_RESIDUES);
    let n_edg = num_edges.min(safe_core::MAX_SE3_EDGES);
    let coords_bytes = n_res * 3 * core::mem::size_of::<f32>();
    let edges_bytes = n_edg * 2 * core::mem::size_of::<u32>();
    let twists_bytes = n_res * 6 * core::mem::size_of::<f32>();
    let eta_bytes = n_res * core::mem::size_of::<f32>();

    if !twists_out.is_null() {
        let tw_addr = twists_out as usize;
        if byte_ranges_overlap(coords as usize, coords_bytes, tw_addr, twists_bytes)
            || byte_ranges_overlap(edges as usize, edges_bytes, tw_addr, twists_bytes)
            || (!eta_out.is_null()
                && byte_ranges_overlap(eta_out as usize, eta_bytes, tw_addr, twists_bytes))
            || (!penetration_res.is_null()
                && byte_ranges_overlap(penetration_res as usize, 4, tw_addr, twists_bytes))
        {
            return;
        }
    }
    if !eta_out.is_null() {
        let eta_addr = eta_out as usize;
        if byte_ranges_overlap(coords as usize, coords_bytes, eta_addr, eta_bytes)
            || byte_ranges_overlap(edges as usize, edges_bytes, eta_addr, eta_bytes)
            || (!penetration_res.is_null()
                && byte_ranges_overlap(penetration_res as usize, 4, eta_addr, eta_bytes))
        {
            return;
        }
    }
    if !penetration_res.is_null()
        && (byte_ranges_overlap(coords as usize, coords_bytes, penetration_res as usize, 4)
            || byte_ranges_overlap(edges as usize, edges_bytes, penetration_res as usize, 4))
    {
        return;
    }

    let coords_slice = core::slice::from_raw_parts(coords, n_res * 3);
    let edges_slice = core::slice::from_raw_parts(edges, n_edg * 2);
    let mut mt_buf = [0.0f32; 6];
    let mt_opt = if mut_twist.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(mut_twist, mt_buf.as_mut_ptr(), 6);
        Some(&mt_buf)
    };
    let twists_slice = if twists_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(twists_out, n_res * 6))
    };
    let eta_slice = if eta_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(eta_out, n_res))
    };
    let pen_opt = if penetration_res.is_null() {
        None
    } else {
        Some(&mut *penetration_res)
    };

    safe_core::cellsnail_contact_sheaf_se3_f32(
        coords_slice,
        edges_slice,
        n_res,
        n_edg,
        mut_residue,
        mt_opt,
        num_iters,
        twists_slice,
        eta_slice,
        pen_opt,
    );
}

/// Caller-owned arena variant of `cellsnail_contact_sheaf_se3_f32` using `arena.se3_twists`
/// scratch storage (eliminates 24 KiB stack allocation and supports multi-threaded isolated arenas).
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to a caller-owned `CellSnailArena` disjoint from
/// inputs and outputs. Other pointer contracts match [`cellsnail_contact_sheaf_se3_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cellsnail_contact_sheaf_se3_arena_f32(
    arena: *mut CellSnailArena,
    coords: *const f32,
    edges: *const u32,
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: *const f32,
    num_iters: usize,
    twists_out: *mut f32,
    eta_out: *mut f32,
    penetration_res: *mut f32,
) {
    if !is_aligned_64(arena)
        || coords.is_null()
        || edges.is_null()
        || !coords.is_aligned()
        || !edges.is_aligned()
        || !ptr_aligned_or_null(mut_twist)
        || !ptr_mut_aligned_or_null(twists_out)
        || !ptr_mut_aligned_or_null(eta_out)
        || !ptr_mut_aligned_or_null(penetration_res)
        || num_residues == 0
    {
        return;
    }

    let n_res = num_residues.min(safe_core::MAX_SE3_RESIDUES);
    let n_edg = num_edges.min(safe_core::MAX_SE3_EDGES);
    let arena_bytes = core::mem::size_of::<CellSnailArena>();
    let coords_bytes = n_res * 3 * core::mem::size_of::<f32>();
    let edges_bytes = n_edg * 2 * core::mem::size_of::<u32>();
    let twists_bytes = n_res * 6 * core::mem::size_of::<f32>();
    let eta_bytes = n_res * core::mem::size_of::<f32>();

    if byte_ranges_overlap(arena as usize, arena_bytes, coords as usize, coords_bytes)
        || byte_ranges_overlap(arena as usize, arena_bytes, edges as usize, edges_bytes)
        || (!twists_out.is_null()
            && byte_ranges_overlap(arena as usize, arena_bytes, twists_out as usize, twists_bytes))
        || (!eta_out.is_null()
            && byte_ranges_overlap(arena as usize, arena_bytes, eta_out as usize, eta_bytes))
        || (!penetration_res.is_null()
            && byte_ranges_overlap(arena as usize, arena_bytes, penetration_res as usize, 4))
    {
        return;
    }
    if !twists_out.is_null() {
        let tw_addr = twists_out as usize;
        if byte_ranges_overlap(coords as usize, coords_bytes, tw_addr, twists_bytes)
            || byte_ranges_overlap(edges as usize, edges_bytes, tw_addr, twists_bytes)
            || (!eta_out.is_null()
                && byte_ranges_overlap(eta_out as usize, eta_bytes, tw_addr, twists_bytes))
            || (!penetration_res.is_null()
                && byte_ranges_overlap(penetration_res as usize, 4, tw_addr, twists_bytes))
        {
            return;
        }
    }
    if !eta_out.is_null() {
        let eta_addr = eta_out as usize;
        if byte_ranges_overlap(coords as usize, coords_bytes, eta_addr, eta_bytes)
            || byte_ranges_overlap(edges as usize, edges_bytes, eta_addr, eta_bytes)
            || (!penetration_res.is_null()
                && byte_ranges_overlap(penetration_res as usize, 4, eta_addr, eta_bytes))
        {
            return;
        }
    }
    if !penetration_res.is_null()
        && (byte_ranges_overlap(coords as usize, coords_bytes, penetration_res as usize, 4)
            || byte_ranges_overlap(edges as usize, edges_bytes, penetration_res as usize, 4))
    {
        return;
    }

    let coords_slice = core::slice::from_raw_parts(coords, n_res * 3);
    let edges_slice = core::slice::from_raw_parts(edges, n_edg * 2);
    let mut mt_buf = [0.0f32; 6];
    let mt_opt = if mut_twist.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(mut_twist, mt_buf.as_mut_ptr(), 6);
        Some(&mt_buf)
    };
    let twists_slice = if twists_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(twists_out, n_res * 6))
    };
    let eta_slice = if eta_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(eta_out, n_res))
    };
    let pen_opt = if penetration_res.is_null() {
        None
    } else {
        Some(&mut *penetration_res)
    };

    safe_core::cellsnail_contact_sheaf_se3_with_scratch_f32(
        coords_slice,
        edges_slice,
        n_res,
        n_edg,
        mut_residue,
        mt_opt,
        num_iters,
        &mut (*arena).se3_twists,
        twists_slice,
        eta_slice,
        pen_opt,
    );
}

/// Allosteric pocket sheaf solver.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_contact_sheaf_se3_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn allosteric_pocket_sheaf_solver(
    coords: *const f32,
    edges: *const u32,
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: *const f32,
    num_iters: usize,
    twists_out: *mut f32,
    eta_out: *mut f32,
    penetration_res: *mut f32,
) {
    cellsnail_contact_sheaf_se3_f32(
        coords,
        edges,
        num_residues,
        num_edges,
        mut_residue,
        mut_twist,
        num_iters,
        twists_out,
        eta_out,
        penetration_res,
    );
}

/// Exported alias with `_f32` suffix for C linkage parity.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_contact_sheaf_se3_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn allosteric_pocket_sheaf_solver_f32(
    coords: *const f32,
    edges: *const u32,
    num_residues: usize,
    num_edges: usize,
    mut_residue: usize,
    mut_twist: *const f32,
    num_iters: usize,
    twists_out: *mut f32,
    eta_out: *mut f32,
    penetration_res: *mut f32,
) {
    cellsnail_contact_sheaf_se3_f32(
        coords,
        edges,
        num_residues,
        num_edges,
        mut_residue,
        mut_twist,
        num_iters,
        twists_out,
        eta_out,
        penetration_res,
    );
}

/// Closed-form Rank-2 `so(3)` Cayley torsion update + Pass-2 Float32 ULP polish (Theorem 2.21).
///
/// # Safety
/// All non-null pointers must be aligned and valid for their documented lengths, and `coords_out`
/// must not overlap `coords_in`, `u_seq`, `v_seq`, `alpha_seq`, or `rot_out`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cellsnail_cayley_ramachandran_f32(
    coords_in: *const f32,
    u_seq: *const f32,
    v_seq: *const f32,
    alpha_seq: *const f32,
    coords_out: *mut f32,
    num_coords: usize,
    k_steps: usize,
    rot_out: *mut f32,
) {
    if !ptr_aligned_or_null(coords_in)
        || !ptr_aligned_or_null(u_seq)
        || !ptr_aligned_or_null(v_seq)
        || !ptr_aligned_or_null(alpha_seq)
        || !ptr_mut_aligned_or_null(coords_out)
        || !ptr_mut_aligned_or_null(rot_out)
    {
        return;
    }

    let coord_elems = if !coords_in.is_null() && !coords_out.is_null() && num_coords > 0 {
        let Some(e) = num_coords.checked_mul(3) else {
            return;
        };
        if safe_core::checked_slice_bytes(e, core::mem::size_of::<f32>()).is_none() {
            return;
        }
        e
    } else {
        0
    };
    let coord_bytes = coord_elems * core::mem::size_of::<f32>();

    let seq3_elems = if k_steps > 0 && (!u_seq.is_null() || !v_seq.is_null()) {
        let Some(e) = k_steps.checked_mul(3) else {
            return;
        };
        if safe_core::checked_slice_bytes(e, core::mem::size_of::<f32>()).is_none() {
            return;
        }
        e
    } else {
        0
    };
    let seq3_bytes = seq3_elems * core::mem::size_of::<f32>();
    let alpha_bytes = if k_steps > 0 && !alpha_seq.is_null() {
        let Some(b) = safe_core::checked_slice_bytes(k_steps, core::mem::size_of::<f32>()) else {
            return;
        };
        b
    } else {
        0
    };

    if coord_bytes > 0 {
        let co_addr = coords_out as usize;
        if byte_ranges_overlap(coords_in as usize, coord_bytes, co_addr, coord_bytes)
            || (!u_seq.is_null()
                && byte_ranges_overlap(u_seq as usize, seq3_bytes, co_addr, coord_bytes))
            || (!v_seq.is_null()
                && byte_ranges_overlap(v_seq as usize, seq3_bytes, co_addr, coord_bytes))
            || (!alpha_seq.is_null()
                && byte_ranges_overlap(alpha_seq as usize, alpha_bytes, co_addr, coord_bytes))
            || (!rot_out.is_null() && byte_ranges_overlap(rot_out as usize, 36, co_addr, coord_bytes))
        {
            return;
        }
    }

    let cin_opt = if coord_elems == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts(coords_in, coord_elems))
    };
    let u_opt = if u_seq.is_null() || seq3_elems == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts(u_seq, seq3_elems))
    };
    let v_opt = if v_seq.is_null() || seq3_elems == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts(v_seq, seq3_elems))
    };
    let a_opt = if alpha_seq.is_null() || k_steps == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts(alpha_seq, k_steps))
    };
    let cout_opt = if coord_elems == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(coords_out, coord_elems))
    };

    let mut rot_buf = [0.0f32; 9];
    safe_core::cellsnail_cayley_ramachandran_f32(
        cin_opt,
        u_opt,
        v_opt,
        a_opt,
        cout_opt,
        num_coords,
        k_steps,
        if rot_out.is_null() {
            None
        } else {
            Some(&mut rot_buf)
        },
    );
    if !rot_out.is_null() {
        core::ptr::copy_nonoverlapping(rot_buf.as_ptr(), rot_out, 9);
    }
}

/// Ramachandran Cayley integrator.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_cayley_ramachandran_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ramachandran_cayley_integrator(
    coords_in: *const f32,
    u_seq: *const f32,
    v_seq: *const f32,
    alpha_seq: *const f32,
    coords_out: *mut f32,
    num_coords: usize,
    k_steps: usize,
    rot_out: *mut f32,
) {
    cellsnail_cayley_ramachandran_f32(
        coords_in, u_seq, v_seq, alpha_seq, coords_out, num_coords, k_steps, rot_out,
    );
}

/// Exported alias with `_f32` suffix for C linkage parity.
///
/// # Safety
/// Same pointer requirements as [`cellsnail_cayley_ramachandran_f32`].
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ramachandran_cayley_integrator_f32(
    coords_in: *const f32,
    u_seq: *const f32,
    v_seq: *const f32,
    alpha_seq: *const f32,
    coords_out: *mut f32,
    num_coords: usize,
    k_steps: usize,
    rot_out: *mut f32,
) {
    cellsnail_cayley_ramachandran_f32(
        coords_in, u_seq, v_seq, alpha_seq, coords_out, num_coords, k_steps, rot_out,
    );
}

// ============================================================================
// Synchronous Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_geometry_and_alignment() {
        let sz = core::mem::size_of::<CellSnailArena>();
        assert_eq!(sz, 1_303_360);
        assert!(sz <= 1_450_000, "Arena size exceeds 1.45 MB ceiling");
        assert!(sz <= 2_097_152, "Arena size exceeds 2.0 MB budget");
        assert_eq!(sz % 64, 0, "Arena size must be a multiple of 64 bytes");
        assert_eq!(core::mem::align_of::<CellSnailArena>(), 64);
        assert_eq!(cellsnail_arena_size_bytes(), sz);
    }

    #[test]
    fn test_morse_dropout_monotone_rejection_and_spike_shielding() {
        let mono = [1.0f32, 2.0, 3.0];
        let mut mono_out = [0.0f32; 3];
        unsafe {
            morse_gate_1d_f32(
                mono.as_ptr(),
                mono_out.as_mut_ptr(),
                core::ptr::null_mut(),
                3,
                0.5,
                0.5,
            );
        }
        assert_eq!(
            mono_out[1], 0.0,
            "Monotone slope must produce 0.0 (rejected)"
        );

        let spike = [0.1f32, 5.0, 0.1];
        let mut spike_out = [0.0f32; 3];
        unsafe {
            morse_dropout_filter_f32(
                spike.as_ptr(),
                spike_out.as_mut_ptr(),
                core::ptr::null_mut(),
                3,
                1.0,
                1.0,
            );
        }
        assert_eq!(
            spike_out[1], 5.0,
            "Isolated spike must be preserved at 100% amplitude"
        );
    }

    #[test]
    fn test_continuity_clutter_filter_orthogonality() {
        let mut in_mat = [0.0f32; 20];
        for t in 0..10 {
            in_mat[t * 2] = if t % 2 == 0 { 1.0 } else { -1.0 };
            in_mat[t * 2 + 1] = 2.5;
        }
        let mut out_mat = [0.0f32; 20];
        let mut mask = [0u8; 2];

        unsafe {
            continuity_clutter_filter_f32(
                in_mat.as_ptr(),
                out_mat.as_mut_ptr(),
                mask.as_mut_ptr(),
                2,
                10,
            );
        }

        assert_eq!(mask[0], 1, "Flicker channel must be classified as clock");
        assert_eq!(mask[1], 0, "Stationary channel must be classified as nope");
        for t in 0..10 {
            assert_eq!(out_mat[t * 2], 1.0);
            assert_eq!(out_mat[t * 2 + 1], 2.5);
        }
    }

    #[test]
    fn test_skew_triad_zero_radial_norm_drift() {
        let u = [0.5f32; 10];
        let mut v = [0.0f32; 10];
        v[0] = 1.0;
        let mut out = [0.0f32; 10];

        unsafe {
            genotype_tiebreaker_so10_f32(
                u.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                out.as_mut_ptr(),
                10,
            );
        }

        let norm_in = sqrt_f32(simd_dot_f32(&v, &v));
        let norm_out = sqrt_f32(simd_dot_f32(&out, &out));
        let drift = abs_f32(norm_out - norm_in);
        assert!(
            drift < 1e-6,
            "Radial norm drift {} exceeds tolerance",
            drift
        );
    }

    #[test]
    fn test_slow_fast_cascade_norm_conservation() {
        let mut v0 = [0.0f32; 8];
        v0[0] = 3.0;
        v0[1] = 4.0;
        let u_seq = [0.1f32; 16 * 8];
        let mut out = [0.0f32; 8];

        unsafe {
            pseudotime_spherical_cascade_f32(v0.as_ptr(), u_seq.as_ptr(), 0.1, out.as_mut_ptr(), 8);
        }

        let norm_in = sqrt_f32(simd_dot_f32(&v0, &v0));
        let norm_out = sqrt_f32(simd_dot_f32(&out, &out));
        let drift = abs_f32(norm_out - norm_in);
        assert!(drift < 1e-5, "Cascade norm drift {} exceeds tolerance", drift);
    }

    #[test]
    fn test_contact_sheaf_coboundary() {
        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;
        let mut hit = 0u8;

        unsafe {
            spatial_tissue_sheaf_solver_f32(1.0, 0.0, 1.0, 0.0, &mut out_dx, &mut out_dy, &mut hit);
        }
        assert_eq!(hit, 1);
        assert_eq!(out_dx, 0.0);

        unsafe {
            contact_sheaf_se2_step_f32(0.0, 1.0, 1.0, 0.0, &mut out_dx, &mut out_dy, &mut hit);
        }
        assert_eq!(hit, 0);
        assert_eq!(out_dy, 1.0);
    }

    #[test]
    fn test_kelvin_mandel_trace_conservation() {
        let rot3 = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut cov6 = [0.0f32; 36];
        for i in 0..6 {
            cov6[i * 6 + i] = (i + 1) as f32;
        }
        let mut rotor6 = [0.0f32; 36];
        let mut cov6_out = [0.0f32; 36];

        unsafe {
            multiomic_covariance_rotor_f32(
                rot3.as_ptr(),
                cov6.as_ptr(),
                rotor6.as_mut_ptr(),
                cov6_out.as_mut_ptr(),
            );
        }

        let mut tr_orig = 0.0f32;
        let mut tr_out = 0.0f32;
        for i in 0..6 {
            tr_orig += cov6[i * 6 + i];
            tr_out += cov6_out[i * 6 + i];
        }
        let diff = abs_f32(tr_out - tr_orig);
        assert!(diff < 1e-6, "Trace difference {} exceeds tolerance", diff);
    }

    #[test]
    fn test_morse_dropout_filter_adaptive_blending() {
        let spike = [0.1f32, 5.0, 0.1];
        let prior = [2.0f32, 2.0, 2.0];
        let mut out = [0.0f32; 3];

        unsafe {
            morse_dropout_filter_adaptive_f32(
                spike.as_ptr(),
                prior.as_ptr(),
                out.as_mut_ptr(),
                core::ptr::null_mut(),
                3,
                1.0,
                1.0,
                0.5,
            );
        }

        assert_eq!(out[1], 5.0, "Focal spike must be preserved at 100%");
        assert_eq!(out[0], 1.0, "Non-focal bin 0 must blend prior");
        assert_eq!(out[2], 1.0, "Non-focal bin 2 must blend prior");
    }

    #[test]
    fn test_morse_plateau_smoothing_variance_reduction() {
        let mut profile = [2.0f32; 12];
        profile[2] = 8.4;
        profile[3] = 7.6;
        profile[4] = 8.3;
        profile[5] = 7.7;
        profile[6] = 8.2;
        profile[7] = 7.8;
        profile[8] = 8.1;
        profile[9] = 7.9;
        let mut out = [0.0f32; 12];

        unsafe {
            morse_plateau_filter_f32(profile.as_ptr(), out.as_mut_ptr(), 12, 5);
        }

        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], 2.0);
        let interior_err_in = abs_f32(profile[5] - 8.0);
        let interior_err_out = abs_f32(out[5] - 8.0);
        assert!(
            interior_err_out <= interior_err_in,
            "Interior plateau error must be reduced"
        );
    }

    #[test]
    fn test_contact_sheaf_huber_soft_clamping_energy() {
        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;
        let mut hit = 0u8;

        unsafe {
            contact_sheaf_se2_step_adaptive_f32(
                10.0,
                0.0,
                1.0,
                0.0,
                0.0,
                10.0,
                &mut out_dx,
                &mut out_dy,
                &mut hit,
            );
        }
        assert_eq!(hit, 1);
        assert_eq!(out_dx, 0.0);

        unsafe {
            contact_sheaf_se2_step_adaptive_f32(
                10.0,
                0.0,
                1.0,
                0.0,
                30.0,
                5.0,
                &mut out_dx,
                &mut out_dy,
                &mut hit,
            );
        }
        assert_eq!(hit, 1);
        assert!(out_dx > 0.0, "High jitter must allow soft leakage");
        assert!(out_dx <= 10.0, "Energy cannot exceed initial displacement");
    }

    #[test]
    fn test_multiomic_covariance_rotor_shrinkage_trace() {
        let rot3 = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut cov6 = [0.0f32; 36];
        for i in 0..6 {
            cov6[i * 6 + i] = (i + 1) as f32;
        }
        let mut rotor6 = [0.0f32; 36];
        let mut cov6_out = [0.0f32; 36];

        unsafe {
            multiomic_covariance_rotor_shrinkage_f32(
                rot3.as_ptr(),
                cov6.as_ptr(),
                0.6,
                rotor6.as_mut_ptr(),
                cov6_out.as_mut_ptr(),
            );
        }

        let mut tr_orig = 0.0f32;
        let mut tr_out = 0.0f32;
        for i in 0..6 {
            tr_orig += cov6[i * 6 + i];
            tr_out += cov6_out[i * 6 + i];
        }
        let diff = abs_f32(tr_out - tr_orig);
        assert!(
            diff < 1e-5,
            "Shrinkage must conserve exact trace: diff={}",
            diff
        );
    }

    #[test]
    fn test_cryoem_morse_3d_spike_rejection_and_ridge_preservation() {
        let mut vol = [0.0f32; 125];
        vol[25 + 5 + 1] = 10.0;
        vol[3 * 25 + 3 * 5 + 1] = 5.0;
        vol[3 * 25 + 3 * 5 + 2] = 5.0;
        vol[3 * 25 + 3 * 5 + 3] = 5.0;

        let mut out = [0.0f32; 125];
        unsafe {
            cryoem_sidechain_morse_filter(
                vol.as_ptr(),
                out.as_mut_ptr(),
                core::ptr::null_mut(),
                5,
                5,
                5,
                1.0,
                1.0,
            );
        }

        assert_eq!(out[25 + 5 + 1], 0.0);
        assert_eq!(out[3 * 25 + 3 * 5 + 2], 5.0);
        assert_eq!(out[3 * 25 + 3 * 5 + 1], 5.0);
        assert_eq!(out[3 * 25 + 3 * 5 + 3], 5.0);
    }

    #[test]
    fn test_contact_sheaf_se3_unilateral_non_penetration() {
        let coords = [0.0f32, 0.0, 0.0, 3.8, 0.0, 0.0];
        let edges = [0u32, 1u32];
        let mut_twist = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut twists_out = [0.0f32; 12];
        let mut eta_out = [0.0f32; 2];
        let mut pen_res = 1.0f32;

        unsafe {
            allosteric_pocket_sheaf_solver(
                coords.as_ptr(),
                edges.as_ptr(),
                2,
                1,
                0,
                mut_twist.as_ptr(),
                25,
                twists_out.as_mut_ptr(),
                eta_out.as_mut_ptr(),
                &mut pen_res,
            );
        }

        assert_eq!(pen_res, 0.0);
        let dv_n = twists_out[9] - twists_out[3];
        assert!(dv_n >= -1e-6);
        assert_eq!(eta_out[0], 1.0);
        assert!(eta_out[1] > 0.0);
    }

    #[test]
    fn test_contact_sheaf_se3_reports_real_nonzero_penetration_residual_when_unconverged() {
        // 3-node chain with only 1 iteration leaves a true residual penetration of 0.0625
        let coords = [0.0f32, 0.0, 0.0, 3.8, 0.0, 0.0, 7.6, 0.0, 0.0];
        let edges = [0u32, 1u32, 1u32, 2u32];
        let mut_twist = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut twists_out = [0.0f32; 18];
        let mut eta_out = [0.0f32; 3];
        let mut pen_res = 0.0f32;

        unsafe {
            cellsnail_contact_sheaf_se3_f32(
                coords.as_ptr(),
                edges.as_ptr(),
                3,
                2,
                0,
                mut_twist.as_ptr(),
                1,
                twists_out.as_mut_ptr(),
                eta_out.as_mut_ptr(),
                &mut pen_res,
            );
        }
        assert!(
            (pen_res - 0.0625).abs() < 1e-6,
            "Expected exact post-relaxation residual 0.0625, got {pen_res}"
        );

        // Caller-owned arena variant must produce identical twists, eta, and residual
        let layout = core::alloc::Layout::new::<CellSnailArena>();
        let arena_ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut CellSnailArena };
        assert!(!arena_ptr.is_null());
        let mut twists_arena = [0.0f32; 18];
        let mut eta_arena = [0.0f32; 3];
        let mut pen_arena = 0.0f32;
        unsafe {
            cellsnail_arena_init(arena_ptr);
            cellsnail_contact_sheaf_se3_arena_f32(
                arena_ptr,
                coords.as_ptr(),
                edges.as_ptr(),
                3,
                2,
                0,
                mut_twist.as_ptr(),
                1,
                twists_arena.as_mut_ptr(),
                eta_arena.as_mut_ptr(),
                &mut pen_arena,
            );
            std::alloc::dealloc(arena_ptr as *mut u8, layout);
        }
        assert_eq!(twists_arena, twists_out);
        assert_eq!(eta_arena, eta_out);
        assert_eq!(pen_arena, pen_res);
    }

    #[test]
    fn test_morse_plateau_filter_genomic_prevents_cross_chromosome_bleed() {
        // Two chromosomes with a small jump (<= tau_step=1.5) that raw morse_plateau_filter_f32
        // would bleed across, while morse_plateau_filter_genomic_f32 isolates strictly per chrom!
        let mut chroms = [1u32; 24];
        for c in &mut chroms[12..] {
            *c = 2;
        }
        let mut input = [2.0f32; 24];
        for v in &mut input[12..] {
            *v = 3.0f32; // diff = 1.0 <= 1.5!
        }

        let mut out_raw = [0.0f32; 24];
        let mut out_genomic = [0.0f32; 24];
        unsafe {
            morse_plateau_filter_f32(input.as_ptr(), out_raw.as_mut_ptr(), 24, 5);
            let rc = morse_plateau_filter_genomic_f32(
                chroms.as_ptr(),
                input.as_ptr(),
                out_genomic.as_mut_ptr(),
                24,
                5,
            );
            assert_eq!(rc, GENOMIC_VALID);
        }
        // Raw filter bleeds across index 11/12 because |3.0 - 2.0| = 1.0 <= 1.5:
        assert!(out_raw[11] > 2.01 && out_raw[12] < 2.99);
        // Genomic-aware filter keeps chr1 == 2.0 and chr2 == 3.0 with ZERO bleed:
        for &v in &out_genomic[..12] {
            assert!((v - 2.0).abs() < 1e-6);
        }
        for &v in &out_genomic[12..] {
            assert!((v - 3.0).abs() < 1e-6);
        }

        // Unsorted chrom_ids rejected with ERR_GENOMIC_UNSORTED_CHROMOSOMES
        let bad_chroms = [2u32, 2, 1, 1];
        let small_in = [1.0f32; 4];
        let mut small_out = [0.0f32; 4];
        let rc_bad = unsafe {
            morse_plateau_filter_genomic_f32(
                bad_chroms.as_ptr(),
                small_in.as_ptr(),
                small_out.as_mut_ptr(),
                4,
                3,
            )
        };
        assert_eq!(rc_bad, ERR_GENOMIC_UNSORTED_CHROMOSOMES);
    }

    #[test]
    fn test_cayley_ramachandran_zero_norm_drift() {
        let coords_in = [1.54f32, 0.0, 0.0];
        let mut coords_out = [0.0f32; 3];
        let mut rot_out = [0.0f32; 9];
        let u_seq = [0.0f32; 16 * 3];
        let alpha_seq = [0.05f32; 16];

        unsafe {
            ramachandran_cayley_integrator(
                coords_in.as_ptr(),
                u_seq.as_ptr(),
                core::ptr::null(),
                alpha_seq.as_ptr(),
                coords_out.as_mut_ptr(),
                1,
                16,
                rot_out.as_mut_ptr(),
            );
        }

        let norm_in = sqrt_f32(
            coords_in[0] * coords_in[0] + coords_in[1] * coords_in[1] + coords_in[2] * coords_in[2],
        );
        let norm_out = sqrt_f32(
            coords_out[0] * coords_out[0]
                + coords_out[1] * coords_out[1]
                + coords_out[2] * coords_out[2],
        );
        assert_eq!(abs_f32(norm_out - norm_in), 0.0);
        assert_eq!(norm_out, norm_in);
    }

    #[test]
    fn test_genomic_intervals_valid_ordering() {
        let intervals = [
            GenomicInterval::new(1, 1000, 2000),
            GenomicInterval::new(1, 2000, 3000),
            GenomicInterval::new(1, 5000, 8000),
            GenomicInterval::new(2, 500, 1000),
            GenomicInterval::new(2, 1000, 1500),
            GenomicInterval::new(22, 100, 200),
        ];

        assert_eq!(validate_genomic_intervals(&intervals), Ok(()));

        unsafe {
            assert_eq!(
                validate_genomic_intervals_c(intervals.as_ptr(), intervals.len()),
                GENOMIC_VALID
            );
        }

        let chrs = [1u32, 1, 1, 2, 2, 22];
        let starts = [1000u64, 2000, 5000, 500, 1000, 100];
        let ends = [2000u64, 3000, 8000, 1000, 1500, 200];
        unsafe {
            assert_eq!(
                validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), 6),
                GENOMIC_VALID
            );
        }
    }

    #[test]
    fn test_genomic_intervals_empty_or_null() {
        let empty: [GenomicInterval; 0] = [];
        assert_eq!(
            validate_genomic_intervals(&empty),
            Err(GenomicValidationError::NullOrEmpty)
        );
        unsafe {
            assert_eq!(
                validate_genomic_intervals_c(core::ptr::null(), 5),
                ERR_GENOMIC_NULL_OR_EMPTY
            );
            assert_eq!(
                validate_genomic_intervals_c(empty.as_ptr(), 0),
                ERR_GENOMIC_NULL_OR_EMPTY
            );
            assert_eq!(
                validate_genomic_coordinates_c(
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0
                ),
                ERR_GENOMIC_NULL_OR_EMPTY
            );
        }
    }

    #[test]
    fn test_genomic_intervals_inverted_coordinates_fail() {
        let intervals = [
            GenomicInterval::new(1, 1000, 2000),
            GenomicInterval::new(1, 5000, 3000),
            GenomicInterval::new(1, 6000, 7000),
        ];
        assert_eq!(
            validate_genomic_intervals(&intervals),
            Err(GenomicValidationError::InvertedCoordinates {
                index: 1,
                chrom_id: 1,
                start: 5000,
                end: 3000
            })
        );
        unsafe {
            assert_eq!(
                validate_genomic_intervals_c(intervals.as_ptr(), intervals.len()),
                ERR_GENOMIC_INVERTED_COORDINATES
            );
            let chrs = [1u32, 1, 1];
            let starts = [1000u64, 5000, 6000];
            let ends = [2000u64, 3000, 7000];
            assert_eq!(
                validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), 3),
                ERR_GENOMIC_INVERTED_COORDINATES
            );
        }
    }

    #[test]
    fn test_genomic_intervals_unsorted_chromosomes_fail() {
        let intervals = [
            GenomicInterval::new(2, 1000, 2000),
            GenomicInterval::new(1, 1000, 2000),
        ];
        assert_eq!(
            validate_genomic_intervals(&intervals),
            Err(GenomicValidationError::UnsortedChromosomes {
                index: 1,
                prev_chrom: 2,
                next_chrom: 1
            })
        );
        unsafe {
            assert_eq!(
                validate_genomic_intervals_c(intervals.as_ptr(), intervals.len()),
                ERR_GENOMIC_UNSORTED_CHROMOSOMES
            );
            let chrs = [2u32, 1];
            let starts = [1000u64, 1000];
            let ends = [2000u64, 2000];
            assert_eq!(
                validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), 2),
                ERR_GENOMIC_UNSORTED_CHROMOSOMES
            );
        }
    }

    #[test]
    fn test_genomic_intervals_unsorted_positions_within_chromosome_fail() {
        let intervals = [
            GenomicInterval::new(1, 2000, 3000),
            GenomicInterval::new(1, 5000, 6000),
            GenomicInterval::new(1, 4000, 5500),
        ];
        assert_eq!(
            validate_genomic_intervals(&intervals),
            Err(GenomicValidationError::UnsortedPositions {
                index: 2,
                chrom_id: 1,
                prev_start: 5000,
                next_start: 4000
            })
        );
        unsafe {
            assert_eq!(
                validate_genomic_intervals_c(intervals.as_ptr(), intervals.len()),
                ERR_GENOMIC_UNSORTED_POSITIONS
            );
            let chrs = [1u32, 1, 1];
            let starts = [2000u64, 5000, 4000];
            let ends = [3000u64, 6000, 5500];
            assert_eq!(
                validate_genomic_coordinates_c(chrs.as_ptr(), starts.as_ptr(), ends.as_ptr(), 3),
                ERR_GENOMIC_UNSORTED_POSITIONS
            );
        }
    }

    #[test]
    fn test_morse_genomic_boundary_reset_across_chromosomes() {
        let chrs = [1u32, 1, 1, 1, 2, 2, 2];
        let starts = [1000u64, 2000, 3000, 4000, 1000, 2000, 3000];
        let ends = [2000u64, 3000, 4000, 5000, 2000, 3000, 4000];
        let signal = [0.2f32, 5.0, 0.2, 4.0, 1.0, 6.0, 0.5];

        let mut out = [0.0f32; 7];
        let mut salience = [0.0f32; 7];

        unsafe {
            assert_eq!(
                morse_gate_genomic_f32(
                    chrs.as_ptr(),
                    starts.as_ptr(),
                    ends.as_ptr(),
                    signal.as_ptr(),
                    out.as_mut_ptr(),
                    salience.as_mut_ptr(),
                    7,
                    1.0,
                    1.0,
                ),
                GENOMIC_VALID
            );
        }

        assert_eq!(out[1], 5.0);
        assert_eq!(out[5], 6.0);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[4], 0.0);
        assert_eq!(out[6], 0.0);
        assert_eq!(out[3], 4.0);
        assert_eq!(salience, signal);
    }

    #[test]
    fn test_morse_genomic_intervals_struct_api() {
        let intervals = [
            GenomicInterval::new(1, 100, 200),
            GenomicInterval::new(1, 200, 300),
            GenomicInterval::new(1, 300, 400),
            GenomicInterval::new(2, 100, 200),
            GenomicInterval::new(2, 200, 300),
        ];
        let signal = [0.1f32, 7.5, 0.1, 0.2, 8.0];
        let mut out = [0.0f32; 5];

        unsafe {
            assert_eq!(
                morse_gate_genomic_intervals_f32(
                    intervals.as_ptr(),
                    signal.as_ptr(),
                    out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    5,
                    1.0,
                    1.0,
                ),
                GENOMIC_VALID
            );
        }

        assert_eq!(out[1], 7.5);
        assert_eq!(out[4], 8.0);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[3], 0.0);
    }

    #[test]
    fn test_morse_genomic_rejects_unsorted_input() {
        let chrs = [2u32, 1];
        let starts = [1000u64, 1000];
        let ends = [2000u64, 2000];
        let signal = [5.0f32, 5.0];
        let mut out = [0.0f32; 2];

        unsafe {
            assert_eq!(
                morse_gate_genomic_f32(
                    chrs.as_ptr(),
                    starts.as_ptr(),
                    ends.as_ptr(),
                    signal.as_ptr(),
                    out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    2,
                    1.0,
                    1.0,
                ),
                ERR_GENOMIC_UNSORTED_CHROMOSOMES
            );
        }
    }
}
