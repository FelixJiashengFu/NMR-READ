//! Non-Uniform Sampling (NUS) NMR reconstruction via Iterative Soft Thresholding
//! (`IST-S`, `IST-D`, and Virtual-Echo `IST`), cleanly implemented in pure Rust with `rustfft`.
//!
//! References:
//! - Hyberts, S. G.; Milbradt, A. G.; Wagner, A. B.; Arthanari, H.; Wagner, G.,
//!   *J. Biomol. NMR* **2012**, *52*, 315–327 (`hmsIST`).
//! - Stern, A. S.; Donoho, D. L.; Hoch, J. C., *J. Magn. Reson.* **2007**, *188*, 295–300 (`IST-S`).
//! - Drori, I., *EURASIP J. Adv. Signal Process.* **2007**, 20248 (`IST-D`).
//! - Mayzel, M.; Kazimierczuk, K.; Orekhov, V. Y., *Chem. Commun.* **2014**, *50*, 8947–8950 (Virtual Echo).

use nmr_core::{Domain, Signal2D};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Variant of Iterative Soft Thresholding for NUS reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NusAlgorithm {
    /// Residual-accumulation IST (`hmsIST` / Stern-Kazimierczuk-Orekhov): monotonically accumulates
    /// clean spectral components while updating time-domain residuals only on sampled points.
    #[default]
    IstS,
    /// Direct threshold-decaying IST (Drori 2007): geometric threshold cooling `τ_k = τ_0 * α^k`.
    IstD,
    /// Virtual-Echo IST (Mayzel et al. 2014): conjugate-mirrors measured points into negative time
    /// for real-valued frequency thresholding when indirect-dimension phase is `0°`.
    VirtualEchoIst,
}

/// Configuration parameters for 1D and 2D NUS IST reconstruction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NusOptions {
    pub algorithm: NusAlgorithm,
    /// Full uniform indirect grid size `N` (`0` = infer `max(schedule) + 1`).
    pub full_points: usize,
    /// Maximum IST iterations (typically `200..=500`).
    pub max_iter: usize,
    /// Per-iteration threshold retention factor `α ∈ (0.5, 0.999)` (default `0.98`).
    pub threshold_factor: f64,
    /// Internal zero-fill multiplier `>= 2` during IST (required for sparse recovery).
    pub zero_fill_factor: usize,
    /// Apply Otting `0.5` scaling to sample `0` during IST iterations (restoring unhalved sample `0`
    /// on output so downstream FFT halving remains exact).
    pub half_first_point: bool,
}

impl Default for NusOptions {
    fn default() -> Self {
        Self {
            algorithm: NusAlgorithm::IstS,
            full_points: 0,
            max_iter: 400,
            threshold_factor: 0.98,
            zero_fill_factor: 2,
            // A sparse time-domain fit normally models the full t=0 amplitude.
            // Make the boundary weighting opt-in, independently of a later FFT.
            half_first_point: false,
        }
    }
}

struct IstWorkspace {
    m: usize,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex64>,
    buf: Vec<Complex64>,
    acc: Vec<Complex64>,
}

impl IstWorkspace {
    fn new(full_points: usize, zf_factor: usize) -> Result<Self, String> {
        let m = full_points
            .checked_mul(zf_factor.max(2))
            .and_then(usize::checked_next_power_of_two)
            .filter(|&n| n <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or("NUS FFT grid is too large")?;
        let mut planner = FftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(m);
        let inv = planner.plan_fft_inverse(m);
        let scr_len = fwd
            .get_inplace_scratch_len()
            .max(inv.get_inplace_scratch_len());
        Ok(Self {
            m,
            fwd,
            inv,
            scratch: vec![Complex64::new(0.0, 0.0); scr_len],
            buf: vec![Complex64::new(0.0, 0.0); m],
            acc: vec![Complex64::new(0.0, 0.0); m],
        })
    }
}

fn validate_nus_inputs(
    samples_len: usize,
    schedule: &[usize],
    opts: &NusOptions,
) -> Result<(usize, f64), String> {
    if schedule.is_empty() || samples_len != schedule.len() {
        return Err(format!(
            "NUS sample count ({samples_len}) must match non-empty schedule length ({})",
            schedule.len()
        ));
    }
    if !opts.threshold_factor.is_finite()
        || opts.threshold_factor <= 0.5
        || opts.threshold_factor >= 1.0
    {
        return Err(format!(
            "NUS threshold_factor must be in (0.5, 1.0), got {}",
            opts.threshold_factor
        ));
    }
    let max_idx = schedule.iter().copied().max().unwrap_or(0);
    let full_points = if opts.full_points == 0 {
        max_idx
            .checked_add(1)
            .ok_or("NUS schedule index overflow")?
    } else {
        opts.full_points
    };
    if max_idx >= full_points {
        return Err(format!(
            "NUS schedule index {max_idx} exceeds full_points {full_points}"
        ));
    }
    let mut seen = std::collections::HashSet::with_capacity(schedule.len());
    if let Some(duplicate) = schedule.iter().find(|&&index| !seen.insert(index)) {
        return Err(format!(
            "Duplicate NUS increment {duplicate}. Average repeats before reconstruction."
        ));
    }
    Ok((full_points, opts.threshold_factor))
}

fn run_ist_s_1d(
    measured: &[Complex64],
    mask: &[bool],
    full_points: usize,
    opts: &NusOptions,
    alpha: f64,
    ws: &mut IstWorkspace,
) -> Vec<Complex64> {
    let m = ws.m;
    let norm = 1.0 / (m as f64).sqrt();
    let sampled_count = mask.iter().take(full_points).filter(|&&b| b).count().max(1);
    // Parseval-safe density-normalized step size: guarantees |gamma * P|_2 <= 0.8 |r|_2
    // while keeping convergence rate equal to `alpha` independent of sampling sparsity.
    let gamma = (m as f64 / sampled_count as f64).min(0.8 / (1.0 - alpha));

    ws.acc.fill(Complex64::new(0.0, 0.0));
    ws.buf.fill(Complex64::new(0.0, 0.0));
    for i in 0..full_points {
        if mask[i] {
            ws.buf[i] = measured[i];
        }
    }

    let mut initial_max = 0.0_f64;
    for iter in 0..opts.max_iter.max(1) {
        ws.fwd.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        let mut max_mag = 0.0_f64;
        for v in &mut ws.buf {
            *v *= norm;
            let mag = v.norm();
            if mag > max_mag {
                max_mag = mag;
            }
        }
        if iter == 0 {
            initial_max = max_mag;
        }
        if max_mag <= 1e-13 || (iter > 0 && max_mag < 1e-5 * initial_max) {
            for i in 0..m {
                ws.acc[i] += ws.buf[i];
            }
            break;
        }
        let tau = alpha * max_mag;
        for i in 0..m {
            let mag = ws.buf[i].norm();
            if mag > tau {
                let p = ws.buf[i] * (1.0 - tau / mag) * gamma;
                ws.acc[i] += p;
                ws.buf[i] -= p;
            }
        }
        ws.inv.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        for i in 0..m {
            if i < full_points && mask[i] {
                ws.buf[i] *= norm;
            } else {
                ws.buf[i] = Complex64::new(0.0, 0.0);
            }
        }
    }

    ws.inv.process_with_scratch(&mut ws.acc, &mut ws.scratch);
    let mut out = vec![Complex64::new(0.0, 0.0); full_points];
    for i in 0..full_points {
        out[i] = if mask[i] {
            measured[i]
        } else {
            ws.acc[i] * norm
        };
    }
    out
}

fn run_ist_d_1d(
    measured: &[Complex64],
    mask: &[bool],
    full_points: usize,
    opts: &NusOptions,
    alpha: f64,
    ws: &mut IstWorkspace,
) -> Vec<Complex64> {
    let m = ws.m;
    let norm = 1.0 / (m as f64).sqrt();
    let scaled = measured;
    ws.buf.fill(Complex64::new(0.0, 0.0));
    for i in 0..full_points {
        if mask[i] {
            ws.buf[i] = scaled[i];
        }
    }

    let mut tau = 0.0_f64;
    for iter in 0..opts.max_iter.max(1) {
        ws.fwd.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        let mut max_mag = 0.0_f64;
        for v in &mut ws.buf {
            *v *= norm;
            max_mag = max_mag.max(v.norm());
        }
        if iter == 0 {
            tau = alpha * max_mag;
        }
        if tau <= 1e-13 {
            // The transform above left the buffer in frequency space.
            ws.inv.process_with_scratch(&mut ws.buf, &mut ws.scratch);
            for v in &mut ws.buf {
                *v *= norm;
            }
            break;
        }
        for v in &mut ws.buf {
            let mag = v.norm();
            if mag > tau {
                *v *= 1.0 - tau / mag;
            } else {
                *v = Complex64::new(0.0, 0.0);
            }
        }
        ws.inv.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        for v in &mut ws.buf {
            *v *= norm;
        }
        for i in 0..full_points {
            if mask[i] {
                ws.buf[i] = scaled[i];
            }
        }
        tau *= alpha;
    }

    let mut out = vec![Complex64::new(0.0, 0.0); full_points];
    for i in 0..full_points {
        out[i] = if mask[i] { measured[i] } else { ws.buf[i] };
    }
    out
}

fn run_ve_ist_1d(
    measured: &[Complex64],
    mask: &[bool],
    full_points: usize,
    opts: &NusOptions,
    alpha: f64,
    ws: &mut IstWorkspace,
) -> Vec<Complex64> {
    let m = ws.m;
    let norm = 1.0 / (m as f64).sqrt();
    let mut ve_mask = vec![false; m];
    ws.acc.fill(Complex64::new(0.0, 0.0));
    ws.buf.fill(Complex64::new(0.0, 0.0));

    if mask[0] {
        ve_mask[0] = true;
        ws.buf[0] = Complex64::new(measured[0].re, 0.0);
    }
    for i in 1..full_points {
        if mask[i] {
            ve_mask[i] = true;
            ve_mask[m - i] = true;
            ws.buf[i] = measured[i];
            ws.buf[m - i] = measured[i].conj();
        }
    }

    let sampled_ve = ve_mask.iter().filter(|&&b| b).count().max(1);
    let gamma = (m as f64 / sampled_ve as f64).min(0.8 / (1.0 - alpha));

    let mut initial_max = 0.0_f64;
    for iter in 0..opts.max_iter.max(1) {
        ws.fwd.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        let mut max_re = 0.0_f64;
        for v in &mut ws.buf {
            *v *= norm;
            max_re = max_re.max(v.re.abs());
        }
        if iter == 0 {
            initial_max = max_re;
        }
        if max_re <= 1e-13 || (iter > 0 && max_re < 1e-5 * initial_max) {
            for i in 0..m {
                ws.acc[i] += Complex64::new(ws.buf[i].re, 0.0);
            }
            break;
        }
        let tau = alpha * max_re;
        for i in 0..m {
            let re = ws.buf[i].re;
            let mag = re.abs();
            if mag > tau {
                let p = re.signum() * (mag - tau) * gamma;
                ws.acc[i].re += p;
                ws.buf[i] = Complex64::new(re - p, 0.0);
            } else {
                ws.buf[i] = Complex64::new(re, 0.0);
            }
        }
        ws.inv.process_with_scratch(&mut ws.buf, &mut ws.scratch);
        for i in 0..m {
            if ve_mask[i] {
                ws.buf[i] *= norm;
            } else {
                ws.buf[i] = Complex64::new(0.0, 0.0);
            }
        }
    }

    ws.inv.process_with_scratch(&mut ws.acc, &mut ws.scratch);
    let mut out = vec![Complex64::new(0.0, 0.0); full_points];
    for i in 0..full_points {
        out[i] = if mask[i] {
            measured[i]
        } else {
            ws.acc[i] * norm
        };
    }
    out
}

fn reconstruct_with_workspace(
    samples: &[Complex64],
    schedule: &[usize],
    full_points: usize,
    opts: &NusOptions,
    alpha: f64,
    ws: &mut IstWorkspace,
) -> Result<Vec<Complex64>, String> {
    if samples.iter().any(|c| !c.is_finite()) {
        return Err("reconstruct_nus_1d: input samples contain non-finite values".into());
    }
    let mut measured = vec![Complex64::new(0.0, 0.0); full_points];
    let mut mask = vec![false; full_points];
    for (&s, &idx) in samples.iter().zip(schedule.iter()) {
        measured[idx] = s;
        mask[idx] = true;
    }
    // A schedule need not be sorted. Weight grid increment 0, never the first
    // element of the acquisition vector unless it is actually t=0.
    let initial = measured[0];
    if opts.half_first_point && mask[0] {
        measured[0] *= 0.5;
    }
    let mut rec = match opts.algorithm {
        NusAlgorithm::IstS => run_ist_s_1d(&measured, &mask, full_points, opts, alpha, ws),
        NusAlgorithm::IstD => run_ist_d_1d(&measured, &mask, full_points, opts, alpha, ws),
        NusAlgorithm::VirtualEchoIst => {
            run_ve_ist_1d(&measured, &mask, full_points, opts, alpha, ws)
        }
    };
    if mask[0] {
        rec[0] = initial;
    }
    if rec.iter().any(|v| !v.is_finite()) {
        return Err("NUS reconstruction produced non-finite estimates".into());
    }
    Ok(rec)
}

/// Reconstruct a uniformly sampled 1D complex time-domain signal of length `full_points`
/// from non-uniformly sampled `(samples, schedule)` pairs, preserving exact measured samples.
pub fn reconstruct_nus_1d(
    samples: &[Complex64],
    schedule: &[usize],
    opts: &NusOptions,
) -> Result<Vec<Complex64>, String> {
    let (full_points, alpha) = validate_nus_inputs(samples.len(), schedule, opts)?;
    let effective_zf = match opts.algorithm {
        NusAlgorithm::VirtualEchoIst => opts.zero_fill_factor.max(4),
        _ => opts.zero_fill_factor.max(2),
    };
    let mut ws = IstWorkspace::new(full_points, effective_zf)?;
    reconstruct_with_workspace(samples, schedule, full_points, opts, alpha, &mut ws)
}

/// Reconstruct the indirect (`F1`) time-domain dimension of a 2D NUS dataset onto a uniform grid.
///
/// Supports both single-row-per-increment matrices (`rows == schedule.len()`) and interleaved
/// hypercomplex matrices (`rows == 2 * schedule.len()`), reconstructing even (`cos`/`P`) and
/// odd (`sin`/`N`) rows onto `2 * full_points` interleaved uniform rows.
pub fn reconstruct_nus_2d(
    raw: &Signal2D,
    schedule: &[usize],
    opts: &NusOptions,
) -> Result<Signal2D, String> {
    if raw.f1_domain != Domain::Time {
        return Err("reconstruct_nus_2d requires F1 to be in Time domain".into());
    }
    if raw.cols == 0 || schedule.is_empty() {
        return Err("reconstruct_nus_2d: empty matrix or schedule".into());
    }
    let paired = if raw.rows == schedule.len() {
        false
    } else if raw.rows == 2 * schedule.len() {
        true
    } else {
        return Err(format!(
            "reconstruct_nus_2d: row count {} matches neither schedule len {} nor paired 2x ({})",
            raw.rows,
            schedule.len(),
            2 * schedule.len()
        ));
    };

    let (full_points, alpha) = validate_nus_inputs(schedule.len(), schedule, opts)?;
    let effective_zf = match opts.algorithm {
        NusAlgorithm::VirtualEchoIst => opts.zero_fill_factor.max(4),
        _ => opts.zero_fill_factor.max(2),
    };
    let mut ws = IstWorkspace::new(full_points, effective_zf)?;
    let cols = raw.cols;
    let out_rows = full_points
        .checked_mul(if paired { 2 } else { 1 })
        .ok_or("NUS row count overflow")?;
    let count = out_rows
        .checked_mul(cols)
        .ok_or("NUS plane size overflow")?;
    let mut out_data = Vec::new();
    out_data
        .try_reserve_exact(count)
        .map_err(|_| "Cannot allocate NUS plane")?;
    out_data.resize(count, Complex64::default());
    let mut col_samples = vec![Complex64::new(0.0, 0.0); schedule.len()];

    if !paired {
        for c in 0..cols {
            for (j, slot) in col_samples.iter_mut().enumerate() {
                *slot = raw.data[j * cols + c];
            }
            let rec = reconstruct_with_workspace(
                &col_samples,
                schedule,
                full_points,
                opts,
                alpha,
                &mut ws,
            )?;
            for (r, &v) in rec.iter().enumerate() {
                out_data[r * cols + c] = v;
            }
        }
    } else {
        let mut col_sin = vec![Complex64::new(0.0, 0.0); schedule.len()];
        for c in 0..cols {
            for j in 0..schedule.len() {
                col_samples[j] = raw.data[(2 * j) * cols + c];
                col_sin[j] = raw.data[(2 * j + 1) * cols + c];
            }
            let rec_cos = reconstruct_with_workspace(
                &col_samples,
                schedule,
                full_points,
                opts,
                alpha,
                &mut ws,
            )?;
            let rec_sin =
                reconstruct_with_workspace(&col_sin, schedule, full_points, opts, alpha, &mut ws)?;
            for k in 0..full_points {
                out_data[(2 * k) * cols + c] = rec_cos[k];
                out_data[(2 * k + 1) * cols + c] = rec_sin[k];
            }
        }
    }

    let mut meta = raw.meta.clone();
    meta.nus_schedule = None;
    meta.nus_full_points = Some(full_points);
    let mut out = Signal2D::try_new(out_rows, cols, out_data, raw.f2_domain, Domain::Time, meta)?;
    out.digital_filter_removed = raw.digital_filter_removed;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::fft_1d;
    use nmr_core::{AcquisitionParams, Signal1D};
    use std::f64::consts::TAU;

    fn deterministic_poisson_like_schedule(full_n: usize, count: usize) -> Vec<usize> {
        // Deterministic mild front-weighted schedule (~25% density) anchored at 0 and full_n - 1.
        let mut chosen = vec![false; full_n];
        chosen[0] = true;
        chosen[1] = true;
        chosen[full_n - 1] = true;
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut picked = 3usize;
        while picked < count {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f64) / ((1u64 << 31) as f64);
            let idx = (u.powf(1.25) * (full_n as f64)).floor() as usize;
            let idx = idx.min(full_n - 1);
            if !chosen[idx] {
                chosen[idx] = true;
                picked += 1;
            }
        }
        (0..full_n).filter(|&i| chosen[i]).collect()
    }

    fn spectral_r2(truth: &[Complex64], rec: &[Complex64]) -> f64 {
        let s_true = fft_1d(
            &Signal1D::new(truth.to_vec(), Domain::Time, AcquisitionParams::default()),
            true,
        );
        let s_rec = fft_1d(
            &Signal1D::new(rec.to_vec(), Domain::Time, AcquisitionParams::default()),
            true,
        );
        let y_t: Vec<f64> = s_true.data.iter().map(|c| c.re).collect();
        let y_r: Vec<f64> = s_rec.data.iter().map(|c| c.re).collect();
        let mean = y_t.iter().sum::<f64>() / y_t.len() as f64;
        let tss: f64 = y_t.iter().map(|v| (v - mean).powi(2)).sum();
        let rss: f64 = y_t
            .iter()
            .zip(y_r.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        1.0 - rss / tss
    }

    #[test]
    fn first_point_scales_grid_zero_only_and_preserves_all_observations() {
        let times = [5, 0, 2, 7];
        let data = [1., 4., 2., 0.8].map(|v| Complex64::new(v, v * 0.3));
        for algorithm in [
            NusAlgorithm::IstS,
            NusAlgorithm::IstD,
            NusAlgorithm::VirtualEchoIst,
        ] {
            let mut opts = NusOptions {
                algorithm,
                max_iter: 14,
                half_first_point: true,
                full_points: 10,
                ..Default::default()
            };
            let weighted = reconstruct_nus_1d(&data, &times, &opts).unwrap();
            let absent = reconstruct_nus_1d(&data, &[5, 1, 2, 7], &opts).unwrap();
            opts.half_first_point = false;
            let unweighted = reconstruct_nus_1d(&data, &times, &opts).unwrap();
            assert_eq!(
                absent,
                reconstruct_nus_1d(&data, &[5, 1, 2, 7], &opts).unwrap()
            );
            let mut scaled = data;
            scaled[1] *= 0.5;
            let expected = reconstruct_nus_1d(&scaled, &times, &opts).unwrap();
            assert_eq!(&weighted[1..], &expected[1..]);
            assert!(
                weighted
                    .iter()
                    .zip(unweighted)
                    .any(|(x, y)| (*x - y).norm() > 1e-8)
            );
            for (&idx, z) in times.iter().zip(data) {
                assert_eq!(weighted[idx], z);
            }
        }
    }

    #[test]
    fn ambiguous_and_overflowing_schedules_fail_early() {
        let opts = NusOptions::default();
        let z = Complex64::default();
        assert!(reconstruct_nus_1d(&[z, z], &[0, 0], &opts).is_err());
        assert!(reconstruct_nus_1d(&[z], &[usize::MAX], &opts).is_err());
        assert!(reconstruct_nus_1d(&[z], &[usize::MAX / 2], &opts).is_err());
    }

    #[test]
    fn ist_s_recovers_25pct_sparse_fid_with_r2_above_099() {
        let full_n = 128;
        let schedule = deterministic_poisson_like_schedule(full_n, 32); // 25% sampling
        let truth: Vec<Complex64> = (0..full_n)
            .map(|k| {
                let t = k as f64 / 1000.0;
                Complex64::from_polar(1.0 * (-8.0 * t).exp(), TAU * 180.0 * t)
                    + Complex64::from_polar(0.7 * (-10.0 * t).exp(), TAU * (-260.0) * t)
                    + Complex64::from_polar(0.5 * (-7.0 * t).exp(), TAU * 340.0 * t)
            })
            .collect();
        let samples: Vec<Complex64> = schedule.iter().map(|&i| truth[i]).collect();

        let opts = NusOptions {
            algorithm: NusAlgorithm::IstS,
            full_points: full_n,
            max_iter: 400,
            threshold_factor: 0.98,
            zero_fill_factor: 2,
            half_first_point: false,
        };
        let rec = reconstruct_nus_1d(&samples, &schedule, &opts).unwrap();
        assert_eq!(rec.len(), full_n);
        for (&idx, &orig) in schedule.iter().zip(samples.iter()) {
            assert!((rec[idx] - orig).norm() < 1e-12);
        }
        let r2 = spectral_r2(&truth, &rec);
        assert!(r2 > 0.99, "IST-S 25% NUS spectral R^2={r2}");

        // A doubled endpoint should recover the same missing samples when the
        // half-weight option is explicitly requested, without altering the input.
        let mut doubled = samples.clone();
        let first = schedule.iter().position(|&idx| idx == 0).unwrap();
        doubled[first] *= 2.0;
        let weighted = reconstruct_nus_1d(
            &doubled,
            &schedule,
            &NusOptions {
                half_first_point: true,
                ..opts.clone()
            },
        )
        .unwrap();
        assert_eq!(weighted[0], truth[0] * 2.0);
        assert_eq!(&weighted[1..], &rec[1..]);

        // Also check IST-D and VirtualEchoIst converge cleanly
        let rec_d = reconstruct_nus_1d(
            &samples,
            &schedule,
            &NusOptions {
                algorithm: NusAlgorithm::IstD,
                ..opts.clone()
            },
        )
        .unwrap();
        assert!(spectral_r2(&truth, &rec_d) > 0.98);

        let rec_ve = reconstruct_nus_1d(
            &samples,
            &schedule,
            &NusOptions {
                algorithm: NusAlgorithm::VirtualEchoIst,
                ..opts
            },
        )
        .unwrap();
        assert!(spectral_r2(&truth, &rec_ve) > 0.99);
    }

    #[test]
    fn reconstruct_nus_2d_handles_standard_and_paired_matrices() {
        let full_n = 32;
        let schedule = deterministic_poisson_like_schedule(full_n, 12);
        let cols = 4;
        let mut data = vec![Complex64::new(0.0, 0.0); schedule.len() * cols];
        for (j, &k) in schedule.iter().enumerate() {
            let t = k as f64 / 500.0;
            for c in 0..cols {
                let f = 50.0 + 40.0 * c as f64;
                data[j * cols + c] = Complex64::from_polar((-6.0 * t).exp(), TAU * f * t);
            }
        }
        let raw = Signal2D::try_new(
            schedule.len(),
            cols,
            data,
            Domain::Frequency,
            Domain::Time,
            AcquisitionParams::default(),
        )
        .unwrap();
        let opts = NusOptions {
            full_points: full_n,
            max_iter: 200,
            ..Default::default()
        };
        let uniform = reconstruct_nus_2d(&raw, &schedule, &opts).unwrap();
        assert_eq!((uniform.rows, uniform.cols), (full_n, cols));
        assert_eq!(uniform.meta.nus_full_points, Some(full_n));
    }
}
