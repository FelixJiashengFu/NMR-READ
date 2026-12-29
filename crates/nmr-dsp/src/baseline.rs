use faer::linalg::solvers::SolveLstsq;
use nmr_core::{Domain, Signal1D};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BaselineMethod {
    /// Asymmetrically Reweighted Penalized Least Squares (Baek et al., Analyst 2015).
    ArPls,
    /// Weighted low-degree polynomial fit rejecting upward peak outliers.
    Polynomial,
    /// Adaptive Iteratively Reweighted Penalized Least Squares (Zhang et al., Analyst 2010).
    AirPls,
    /// Iterative sigma-clipped Bernstein polynomial baseline (Brown, JMR 1995).
    Bernstein,
}

/// Estimate smooth NMR baseline via **arPLS** in $O(N)$ per iteration using an exact
/// symmetric pentadiagonal solver (no dense $N \times N$ matrices).
///
/// Typical `lambda`: `1e5`..`1e8` (larger = stiffer/smoother baseline).
pub fn arpls_baseline(y: &[f64], lambda: f64, max_iter: usize) -> Vec<f64> {
    let n = y.len();
    let finite: Vec<bool> = y.iter().map(|v| v.is_finite()).collect();
    if !lambda.is_finite() || finite.iter().filter(|&&f| f).count() < 5 {
        return vec![0.0; n];
    }
    let lam = lambda.clamp(1.0, 1e15);
    let y_clean: Vec<f64> = y
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let mut w: Vec<f64> = finite.iter().map(|&f| if f { 1.0 } else { 0.0 }).collect();
    let mut z = vec![0.0_f64; n];

    for _ in 0..max_iter.max(1) {
        z = solve_whittaker_d2(&w, &y_clean, lam);
        if !z.iter().all(|v| v.is_finite()) {
            return vec![0.0; n];
        }

        let mut neg_diffs = Vec::new();
        for i in 0..n {
            if !finite[i] {
                continue;
            }
            let d = y_clean[i] - z[i];
            if d < 0.0 {
                neg_diffs.push(d);
            }
        }
        if neg_diffs.is_empty() {
            break;
        }
        let mean_d = neg_diffs.iter().sum::<f64>() / neg_diffs.len() as f64;
        let var_d =
            neg_diffs.iter().map(|&d| (d - mean_d).powi(2)).sum::<f64>() / neg_diffs.len() as f64;
        let std_d = var_d.sqrt().max(1e-12);
        if !mean_d.is_finite() || !std_d.is_finite() {
            break;
        }

        let mut weight_diff = 0.0_f64;
        let mut weight_norm = 0.0_f64;
        for i in 0..n {
            if !finite[i] {
                w[i] = 0.0;
                continue;
            }
            let d = y_clean[i] - z[i];
            let arg = (2.0 * (d - (-mean_d + 2.0 * std_d)) / std_d).clamp(-60.0, 60.0);
            let w_new = 1.0 / (1.0 + arg.exp());
            weight_diff += (w[i] - w_new).powi(2);
            weight_norm += w[i].powi(2);
            w[i] = w_new.max(1e-8);
        }
        if weight_norm > 0.0 && (weight_diff / weight_norm).sqrt() < 1e-4 {
            break;
        }
    }
    z
}

/// Solve `(diag(w) + lambda * D_2^T D_2) z = diag(w) y` in $O(N)$ using banded Cholesky $L D L^T$
/// for a symmetric positive-definite pentadiagonal matrix.
fn solve_whittaker_d2(w: &[f64], y: &[f64], lam: f64) -> Vec<f64> {
    let n = y.len();
    // D2 rows are [1, -2, 1] for r = 0..n-2.
    // Build main diagonal (d0), first super/sub diagonal (d1), second diagonal (d2).
    let mut a0 = vec![0.0_f64; n];
    let mut a1 = vec![0.0_f64; n]; // a1[i] = A[i, i+1]
    let mut a2 = vec![0.0_f64; n]; // a2[i] = A[i, i+2]
    let mut rhs = vec![0.0_f64; n];

    for i in 0..n {
        a0[i] = w[i];
        rhs[i] = w[i] * y[i];
    }
    for r in 0..(n - 2) {
        a0[r] += lam;
        a0[r + 1] += 4.0 * lam;
        a0[r + 2] += lam;
        a1[r] += -2.0 * lam;
        a1[r + 1] += -2.0 * lam;
        a2[r] += lam;
    }

    // Banded LDL^T factorization (bandwidth 2):
    // L is unit lower triangular with l1[i] = L[i+1, i], l2[i] = L[i+2, i]
    let mut d = vec![0.0_f64; n];
    let mut l1 = vec![0.0_f64; n];
    let mut l2 = vec![0.0_f64; n];

    for i in 0..n {
        let mut diag = a0[i];
        if i >= 1 {
            diag -= l1[i - 1] * l1[i - 1] * d[i - 1];
        }
        if i >= 2 {
            diag -= l2[i - 2] * l2[i - 2] * d[i - 2];
        }
        d[i] = diag.max(1e-18);

        if i + 1 < n {
            let mut v1 = a1[i];
            if i >= 1 {
                v1 -= l2[i - 1] * l1[i - 1] * d[i - 1];
            }
            l1[i] = v1 / d[i];
        }
        if i + 2 < n {
            l2[i] = a2[i] / d[i];
        }
    }

    // Forward solve L u = rhs
    let mut u = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = rhs[i];
        if i >= 1 {
            s -= l1[i - 1] * u[i - 1];
        }
        if i >= 2 {
            s -= l2[i - 2] * u[i - 2];
        }
        u[i] = s;
    }

    // Diagonal scale u <- u / d
    for i in 0..n {
        u[i] /= d[i];
    }

    // Backward solve L^T z = u
    let mut z = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = u[i];
        if i + 1 < n {
            s -= l1[i] * z[i + 1];
        }
        if i + 2 < n {
            s -= l2[i] * z[i + 2];
        }
        z[i] = s;
    }
    z
}

/// Iteratively reweighted polynomial baseline fit (rejecting positive peaks).
pub fn polynomial_baseline(y: &[f64], degree: usize, iters: usize) -> Vec<f64> {
    let n = y.len();
    let deg = degree.min(8);
    let cols = deg + 1;
    let finite: Vec<bool> = y.iter().map(|v| v.is_finite()).collect();
    if n < 4 || finite.iter().filter(|&&f| f).count() <= cols {
        return vec![0.0; n];
    }
    let mut mask = finite.clone();
    let mut baseline = vec![0.0; n];

    for _ in 0..iters.max(1) {
        let active: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        if active.len() <= cols {
            break;
        }
        let mut a = faer::Mat::<f64>::zeros(active.len(), cols);
        let mut b = faer::Mat::<f64>::zeros(active.len(), 1);
        for (row, &idx) in active.iter().enumerate() {
            let x = (idx as f64 / (n - 1).max(1) as f64) * 2.0 - 1.0;
            let mut xp = 1.0;
            for c in 0..cols {
                a[(row, c)] = xp;
                xp *= x;
            }
            b[(row, 0)] = y[idx];
        }
        let sol = a.qr().solve_lstsq(&b);
        let mut next_baseline = vec![0.0; n];
        for (i, slot) in next_baseline.iter_mut().enumerate() {
            let x = (i as f64 / (n - 1).max(1) as f64) * 2.0 - 1.0;
            let mut xp = 1.0;
            let mut val = 0.0;
            for c in 0..cols {
                val += sol[(c, 0)] * xp;
                xp *= x;
            }
            *slot = val;
        }
        if !next_baseline.iter().all(|v| v.is_finite()) {
            break;
        }
        baseline = next_baseline;

        let mut res: Vec<f64> = (0..n)
            .filter(|&i| finite[i])
            .map(|i| y[i] - baseline[i])
            .collect();
        res.sort_by(|a, b| a.total_cmp(b));
        let med = res[res.len() / 2];
        let mut abs_dev: Vec<f64> = res.iter().map(|&r| (r - med).abs()).collect();
        abs_dev.sort_by(|a, b| a.total_cmp(b));
        let sigma = (abs_dev[abs_dev.len() / 2] / 0.6745).max(1e-12);

        for i in 0..n {
            mask[i] = finite[i] && (y[i] - baseline[i]) < 2.5 * sigma;
        }
    }
    baseline
}

/// Subtract estimated baseline from the real part of a frequency-domain
/// [`Signal1D`] and attach the baseline curve. Time-domain input is returned
/// unchanged: a spectral baseline model (and subtracting from the real
/// channel only) has no meaning for an FID.
pub fn subtract_baseline(sig: &Signal1D, method: BaselineMethod, param: f64) -> Signal1D {
    if sig.is_empty() || sig.domain != Domain::Frequency || !param.is_finite() {
        return sig.clone();
    }
    let y = sig.real();
    let bl = match method {
        BaselineMethod::ArPls => arpls_baseline(&y, param.max(10.0), 25),
        BaselineMethod::Polynomial => {
            polynomial_baseline(&y, param.round().clamp(1.0, 8.0) as usize, 10)
        }
        BaselineMethod::AirPls => crate::advanced_filters::airpls_baseline(&y, param.max(10.0), 25)
            .unwrap_or_else(|_| vec![0.0; y.len()]),
        BaselineMethod::Bernstein => crate::advanced_filters::bernstein_baseline(
            &y,
            param.round().clamp(1.0, 12.0) as usize,
            15,
            2.5,
        )
        .unwrap_or_else(|_| vec![0.0; y.len()]),
    };
    if !bl.iter().all(|v| v.is_finite()) {
        return sig.clone();
    }
    let mut out = sig.clone();
    for (c, &b) in out.data.iter_mut().zip(bl.iter()) {
        c.re -= b;
    }
    out.baseline = Some(bl);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arpls_recovers_curved_baseline_under_sharp_peak() {
        let n = 256;
        let true_bl: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64 / n as f64;
                0.5 * x * x - 0.3 * x + 1.2
            })
            .collect();
        let mut y = true_bl.clone();
        // Add sharp Lorentzian peak around index 120
        for (i, slot) in y.iter_mut().enumerate() {
            let d = (i as f64 - 120.0) / 3.0;
            *slot += 15.0 / (1.0 + d * d);
        }
        let est = arpls_baseline(&y, 1e5, 30);
        // Baseline error away from peak should be very small
        let err_edge = (est[20] - true_bl[20]).abs();
        let err_under_peak = (est[120] - true_bl[120]).abs();
        assert!(err_edge < 0.05, "edge err={err_edge}");
        assert!(err_under_peak < 0.25, "under-peak err={err_under_peak}");
    }

    #[test]
    fn subtract_baseline_is_noop_in_time_domain_and_attaches_in_frequency() {
        use nmr_core::AcquisitionParams;
        use num_complex::Complex64;
        let data: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(1.0 + (i as f64 * 0.1).sin(), 0.25))
            .collect();
        let fid = Signal1D::new(data.clone(), Domain::Time, AcquisitionParams::default());
        let out_time = subtract_baseline(&fid, BaselineMethod::ArPls, 1e5);
        assert_eq!(out_time.data, fid.data);
        assert_eq!(out_time.baseline, None);

        let spec = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
        let out_freq = subtract_baseline(&spec, BaselineMethod::Polynomial, 2.0);
        let bl = out_freq.baseline.expect("baseline must be attached");
        assert_eq!(bl.len(), spec.len());
        assert_eq!(out_freq.domain, Domain::Frequency);
    }

    fn spectrum_with_curved_baseline_and_peak(
        n: usize,
        corrupt_idx: Option<(usize, f64)>,
    ) -> Signal1D {
        use nmr_core::AcquisitionParams;
        use num_complex::Complex64;
        let mut data: Vec<Complex64> = (0..n)
            .map(|i| {
                let x = i as f64 / n as f64;
                let bl = 0.6 * x * x - 0.3 * x + 1.0;
                let d = (i as f64 - (n as f64 * 0.6)) / 2.5;
                let peak = 20.0 / (1.0 + d * d);
                // Small deterministic baseline ripple so MAD noise estimate is non-zero
                let ripple = 0.02 * ((i as f64 * 1.7).sin());
                Complex64::new(bl + peak + ripple, 0.0)
            })
            .collect();
        if let Some((idx, val)) = corrupt_idx {
            data[idx].re = val;
        }
        Signal1D::new(data, Domain::Frequency, AcquisitionParams::default())
    }

    #[test]
    fn baseline_solvers_isolate_single_non_finite_sample_and_preserve_peaks() {
        use crate::peaks::pick_peaks;

        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (method, param) in [
                (BaselineMethod::ArPls, 1e5),
                (BaselineMethod::Polynomial, 2.0),
            ] {
                let spec = spectrum_with_curved_baseline_and_peak(64, Some((10, bad_val)));
                let corrected = subtract_baseline(&spec, method, param);
                let bl = corrected
                    .baseline
                    .as_ref()
                    .expect("finite baseline should be attached");
                assert!(
                    bl.iter().all(|v| v.is_finite()),
                    "{method:?} baseline must be finite for bad_val={bad_val}"
                );
                let finite_count = corrected.data.iter().filter(|c| c.re.is_finite()).count();
                assert_eq!(
                    finite_count, 63,
                    "{method:?} must keep all 63 valid samples finite for bad_val={bad_val}"
                );
                let peaks = pick_peaks(&corrected, 5.0, 4, false);
                assert!(
                    !peaks.peaks.is_empty(),
                    "{method:?} must preserve detectable peak with bad_val={bad_val}"
                );
            }
        }
    }

    #[test]
    fn arpls_and_polynomial_handle_infinite_overflowing_lambda_and_all_nan() {
        let spec = spectrum_with_curved_baseline_and_peak(64, None);
        let y = spec.real();

        // Infinite or NaN lambda -> all-zero finite baseline
        for bad_lam in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let bl = arpls_baseline(&y, bad_lam, 25);
            assert_eq!(bl, vec![0.0; y.len()]);
            let out = subtract_baseline(&spec, BaselineMethod::ArPls, bad_lam);
            assert_eq!(out.data, spec.data);
            assert_eq!(out.baseline, None);
        }

        // Overflowing finite lambda (4.0 * 1e308 would overflow without clamping)
        let bl_huge = arpls_baseline(&y, 1e308, 25);
        assert!(bl_huge.iter().all(|v| v.is_finite()));
        assert_eq!(bl_huge.len(), y.len());

        // All-NaN inputs -> all-zero finite baseline
        let all_nan = vec![f64::NAN; 64];
        assert_eq!(arpls_baseline(&all_nan, 1e5, 25), vec![0.0; 64]);
        assert_eq!(polynomial_baseline(&all_nan, 2, 10), vec![0.0; 64]);

        // Too few finite samples (< 5 for arPLS, <= degree + 1 for polynomial)
        let mut sparse = vec![f64::NAN; 16];
        for (i, slot) in sparse.iter_mut().take(4).enumerate() {
            *slot = i as f64;
        }
        assert_eq!(arpls_baseline(&sparse, 1e5, 25), vec![0.0; 16]);
        assert_eq!(polynomial_baseline(&sparse, 3, 10), vec![0.0; 16]);
    }
}
