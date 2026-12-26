//! Low-level CSR SpMV row dot-product and x86-64 AVX2+FMA kernels.

/// Computes one CSR row dot product for `f64` using 4-way unrolled accumulators.
#[inline(always)]
pub(super) fn csr_row_dot_f64_scalar(cols: &[usize], vals: &[f64], x: &[f64]) -> f64 {
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut sum3 = 0.0f64;
    let (col_chunks, col_rem) = cols.as_chunks::<4>();
    let (val_chunks, val_rem) = vals.as_chunks::<4>();
    for (cc, vc) in col_chunks.iter().zip(val_chunks.iter()) {
        sum0 += vc[0] * x[cc[0]];
        sum1 += vc[1] * x[cc[1]];
        sum2 += vc[2] * x[cc[2]];
        sum3 += vc[3] * x[cc[3]];
    }
    for (&col, &val) in col_rem.iter().zip(val_rem.iter()) {
        sum0 += val * x[col];
    }
    (sum0 + sum1) + (sum2 + sum3)
}

/// Computes one CSR row dot product for `f32` using 4-way unrolled accumulators.
#[inline(always)]
pub(super) fn csr_row_dot_f32_scalar(cols: &[usize], vals: &[f32], x: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let (col_chunks, col_rem) = cols.as_chunks::<4>();
    let (val_chunks, val_rem) = vals.as_chunks::<4>();
    for (cc, vc) in col_chunks.iter().zip(val_chunks.iter()) {
        sum0 += vc[0] * x[cc[0]];
        sum1 += vc[1] * x[cc[1]];
        sum2 += vc[2] * x[cc[2]];
        sum3 += vc[3] * x[cc[3]];
    }
    for (&col, &val) in col_rem.iter().zip(val_rem.iter()) {
        sum0 += val * x[col];
    }
    (sum0 + sum1) + (sum2 + sum3)
}

/// Computes `y = alpha * A * x + beta * y` for `f64` CSR matrices using AVX2 + FMA.
///
/// All row-pointer, value, and vector accesses are bounds-checked; this kernel
/// does not rely on CSR index invariants for memory safety.
///
/// # Safety
/// Requires x86-64 `avx2` and `fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn spmv_f64_avx2_fma(
    alpha: f64,
    row_ptrs: &[usize],
    col_indices: &[usize],
    values: &[f64],
    x: &[f64],
    beta: f64,
    y: &mut [f64],
    is_beta_zero: bool,
) {
    use core::arch::x86_64::{
        _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_unpackhi_pd, _mm256_add_pd,
        _mm256_castpd256_pd128, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_loadu_pd,
        _mm256_set_pd, _mm256_setzero_pd,
    };
    for (row_bounds, yi) in row_ptrs.windows(2).zip(y.iter_mut()) {
        let cols = &col_indices[row_bounds[0]..row_bounds[1]];
        let vals = &values[row_bounds[0]..row_bounds[1]];
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let (col_chunks, rem_cols) = cols.as_chunks::<8>();
        let (val_chunks, rem_vals) = vals.as_chunks::<8>();
        for (cc, vc) in col_chunks.iter().zip(val_chunks.iter()) {
            let x0 = _mm256_set_pd(x[cc[3]], x[cc[2]], x[cc[1]], x[cc[0]]);
            // SAFETY: `vc` has length 8, so `[0..4]` and `[4..8]` are valid 4-f64 reads.
            let v0 = unsafe { _mm256_loadu_pd(vc.as_ptr()) };
            acc0 = _mm256_fmadd_pd(v0, x0, acc0);

            let x1 = _mm256_set_pd(x[cc[7]], x[cc[6]], x[cc[5]], x[cc[4]]);
            // SAFETY: `vc` has length 8, so `vc.as_ptr().add(4)` points to 4 valid `f64`s.
            let v1 = unsafe { _mm256_loadu_pd(vc.as_ptr().add(4)) };
            acc1 = _mm256_fmadd_pd(v1, x1, acc1);
        }
        let mut acc = _mm256_add_pd(acc0, acc1);
        let (col4, tail_cols) = rem_cols.as_chunks::<4>();
        let (val4, tail_vals) = rem_vals.as_chunks::<4>();
        for (cc, vc) in col4.iter().zip(val4.iter()) {
            let xv = _mm256_set_pd(x[cc[3]], x[cc[2]], x[cc[1]], x[cc[0]]);
            // SAFETY: `vc` has length 4, so `vc.as_ptr()` points to 4 valid `f64`s.
            let v = unsafe { _mm256_loadu_pd(vc.as_ptr()) };
            acc = _mm256_fmadd_pd(v, xv, acc);
        }
        let sum2 = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
        let mut sum = _mm_cvtsd_f64(_mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2)));
        for (&col, &val) in tail_cols.iter().zip(tail_vals.iter()) {
            sum = val.mul_add(x[col], sum);
        }
        if is_beta_zero {
            *yi = alpha * sum;
        } else {
            *yi = alpha.mul_add(sum, beta * *yi);
        }
    }
}

/// Computes `y = alpha * A * x + beta * y` for `f32` CSR matrices using AVX2 + FMA.
///
/// All row-pointer, value, and vector accesses are bounds-checked; this kernel
/// does not rely on CSR index invariants for memory safety.
///
/// # Safety
/// Requires x86-64 `avx2` and `fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn spmv_f32_avx2_fma(
    alpha: f32,
    row_ptrs: &[usize],
    col_indices: &[usize],
    values: &[f32],
    x: &[f32],
    beta: f32,
    y: &mut [f32],
    is_beta_zero: bool,
) {
    use core::arch::x86_64::{
        _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps,
        _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_set_ps, _mm256_setzero_ps,
    };
    for (row_bounds, yi) in row_ptrs.windows(2).zip(y.iter_mut()) {
        let cols = &col_indices[row_bounds[0]..row_bounds[1]];
        let vals = &values[row_bounds[0]..row_bounds[1]];
        let mut acc = _mm256_setzero_ps();
        let (col_chunks, col_rem) = cols.as_chunks::<8>();
        let (val_chunks, val_rem) = vals.as_chunks::<8>();
        for (cc, vc) in col_chunks.iter().zip(val_chunks.iter()) {
            let xv = _mm256_set_ps(
                x[cc[7]], x[cc[6]], x[cc[5]], x[cc[4]], x[cc[3]], x[cc[2]], x[cc[1]], x[cc[0]],
            );
            // SAFETY: `vc` has length 8, so `vc.as_ptr()` points to 8 valid `f32`s.
            let v = unsafe { _mm256_loadu_ps(vc.as_ptr()) };
            acc = _mm256_fmadd_ps(v, xv, acc);
        }
        let halves = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
        let mut sum = _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
        for (&col, &val) in col_rem.iter().zip(val_rem.iter()) {
            sum = val.mul_add(x[col], sum);
        }
        if is_beta_zero {
            *yi = alpha * sum;
        } else {
            *yi = alpha.mul_add(sum, beta * *yi);
        }
    }
}
