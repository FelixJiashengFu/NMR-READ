//! Advanced 1D NMR apodization windows, edge-exact Savitzky-Golay derivatives,
//! penalized-least-squares baselines (`airPLS`), Bernstein polynomial baseline correction,
//! and Whittaker smoothing.
//!
//! References:
//! - Traficante, D. D.; Nemeth, G. A., *J. Magn. Reson.* **1987**, *71*, 237–245.
//! - Eilers, P. H. C., *Anal. Chem.* **2003**, *75*, 3631–3636 (Whittaker smoother).
//! - Zhang, Z.-M.; Chen, S.; Liang, Y.-Z., *Analyst* **2010**, *135*, 1138–1146 (`airPLS`).
//! - Brown, D. E., *J. Magn. Reson. A* **1995**, *114*, 268–270 (Bernstein polynomials).

use faer::linalg::solvers::{Solve, SolveLstsq};
use nmr_core::{Domain, Signal1D};
use std::f64::consts::PI;

/// Solve `(diag(w) + lambda * D_2^T D_2) z = diag(w) y` in `O(N)` via banded symmetric `LDL^T`
/// factorization for a pentadiagonal matrix (`bandwidth = 2`).
pub(crate) fn solve_whittaker_d2(w: &[f64], y: &[f64], lam: f64) -> Vec<f64> {
    let n = y.len();
    if n < 3 {
        return y.to_vec();
    }
    let mut a0 = vec![0.0_f64; n];
    let mut a1 = vec![0.0_f64; n];
    let mut a2 = vec![0.0_f64; n];
    let mut rhs = vec![0.0_f64; n];

    for i in 0..n {
        let wi = w[i].max(0.0);
        a0[i] = wi;
        rhs[i] = wi * y[i];
    }
    for r in 0..(n - 2) {
        a0[r] += lam;
        a0[r + 1] += 4.0 * lam;
        a0[r + 2] += lam;
        a1[r] += -2.0 * lam;
        a1[r + 1] += -2.0 * lam;
        a2[r] += lam;
    }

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
    for i in 0..n {
        u[i] /= d[i];
    }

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

/// Apply Bruker TopSpin shifted sine-bell apodization (`SINE` for `power = 1.0`,
/// `QSINE` for `power = 2.0`), mapping `SSB >= 2` to `off = 1 / SSB` and `SSB < 2` to `off = 0`.
///
/// Frequency-domain signals are returned unchanged.
pub fn topspin_sine_bell(sig: &Signal1D, ssb: f64, power: f64) -> Signal1D {
    let n = sig.len();
    if n == 0 || sig.domain != Domain::Time {
        return sig.clone();
    }
    let off = if ssb.is_finite() && ssb >= 2.0 {
        (1.0 / ssb).clamp(0.0, 0.99)
    } else {
        0.0
    };
    let pow = if power.is_finite() {
        power.clamp(0.5, 4.0)
    } else {
        1.0
    };
    let denom = (n - 1).max(1) as f64;
    let mut out = sig.clone();
    for (i, c) in out.data.iter_mut().enumerate() {
        let frac = if n > 1 { i as f64 / denom } else { 0.0 };
        let w = (PI * (off + (1.0 - off) * frac)).sin().max(0.0).powf(pow);
        *c *= w;
    }
    out
}

/// Apply Traficante resolution-enhancement (`TRAF`, `snr_enhanced = false`) or
/// matched-filter SNR-enhanced (`TRAFS`, `snr_enhanced = true`) apodization
/// (Traficante & Nemeth, *J. Magn. Reson.* 1987).
///
/// `TRAF`: `w(t) = E(t) / (E(t)^2 + F(t)^2)` normalized so `w(0) = 1`, with overflow guard.
/// `TRAFS`: `w(t) = E(t)^2 / (E(t)^2 + F(t)^2) = 1 / (1 + exp(2 a (2t - T)))`.
pub fn apodize_traficante(sig: &Signal1D, lb_hz: f64, snr_enhanced: bool) -> Signal1D {
    let n = sig.len();
    if n < 2 || sig.domain != Domain::Time || !lb_hz.is_finite() || lb_hz.abs() <= 0.0 {
        return sig.clone();
    }
    let dt = sig.meta.axis.dwell_time_s();
    let t_max = ((n - 1) as f64 * dt).max(1e-12);
    let a = (PI * lb_hz.abs()).min(60.0 / t_max);
    let w0 = 1.0 / (1.0 + (-2.0 * a * t_max).exp());

    let mut out = sig.clone();
    for (i, c) in out.data.iter_mut().enumerate() {
        let t = i as f64 * dt;
        let w = if snr_enhanced {
            let arg = (2.0 * a * (2.0 * t - t_max)).clamp(-60.0, 60.0);
            1.0 / (1.0 + arg.exp())
        } else {
            let e = (-a * t).exp();
            let f = (-a * (t_max - t)).exp();
            let denom = (e * e + f * f).max(1e-300);
            (e / denom) / w0
        };
        *c *= w;
    }
    out
}

fn falling_factorial(c: usize, d: usize) -> f64 {
    let mut acc = 1.0_f64;
    for k in 0..d {
        acc *= (c - k) as f64;
    }
    acc
}

fn compute_sg_deriv_coeffs(hw: usize, order: usize, deriv: usize, eval_offset: usize) -> Vec<f64> {
    let m = 2 * hw + 1;
    let cols = order + 1;
    let mut a = faer::Mat::<f64>::zeros(m, cols);
    for r in 0..m {
        let x = (r as isize - hw as isize) as f64;
        let mut p = 1.0;
        for c in 0..cols {
            a[(r, c)] = p;
            p *= x;
        }
    }
    let x_e = (eval_offset as isize - hw as isize) as f64;
    let ata = a.transpose() * &a;
    let qr = ata.qr();
    let mut v = faer::Mat::<f64>::zeros(cols, 1);
    for c in deriv..cols {
        v[(c, 0)] = falling_factorial(c, deriv) * x_e.powi((c - deriv) as i32);
    }
    let sol = qr.solve(&v);
    (0..m)
        .map(|r| (0..cols).map(|k| a[(r, k)] * sol[(k, 0)]).sum())
        .collect()
}

/// Edge-exact Savitzky-Golay smoothing (`deriv = 0`), 1st derivative (`deriv = 1`),
/// or 2nd derivative (`deriv = 2`) using shifted local polynomial fits via `faer` QR.
pub fn savitzky_golay_derivative(
    data: &[f64],
    half_width: usize,
    poly_order: usize,
    deriv: usize,
    dx: f64,
) -> Result<Vec<f64>, String> {
    if deriv > 2 {
        return Err(format!(
            "savitzky_golay_derivative supports deriv in 0..=2, got {deriv}"
        ));
    }
    if !dx.is_finite() || dx == 0.0 {
        return Err("savitzky_golay_derivative requires finite non-zero dx".into());
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err("savitzky_golay_derivative: input contains non-finite values".into());
    }
    let n = data.len();
    if n < 3 || half_width == 0 {
        return Err("savitzky_golay_derivative requires len >= 3 and half_width >= 1".into());
    }
    let hw = half_width.min((n - 1) / 2);
    let win = 2 * hw + 1;
    let order = poly_order.clamp(deriv, (win - 1).min(6));
    let scale = 1.0 / dx.powi(deriv as i32);

    let mut cache: Vec<Option<Vec<f64>>> = vec![None; win];
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let start = i.saturating_sub(hw).min(n - win);
        let eval_offset = i - start;
        let coeffs = cache[eval_offset]
            .get_or_insert_with(|| compute_sg_deriv_coeffs(hw, order, deriv, eval_offset));
        let acc: f64 = coeffs
            .iter()
            .enumerate()
            .map(|(k, &c)| data[start + k] * c)
            .sum();
        *slot = acc * scale;
    }
    Ok(out)
}

/// Adaptive Iteratively Reweighted Penalized Least Squares baseline (`airPLS`,
/// Zhang, Chen & Liang, *Analyst* 2010, 135, 1138–1146) in `O(N)` per iteration.
pub fn airpls_baseline(y: &[f64], lambda: f64, max_iter: usize) -> Result<Vec<f64>, String> {
    if y.iter().any(|v| !v.is_finite()) {
        return Err("airpls_baseline: input contains non-finite samples".into());
    }
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err("airpls_baseline: lambda must be finite and positive".into());
    }
    let n = y.len();
    if n < 5 {
        return Ok(y.to_vec());
    }
    let lam = lambda.clamp(1.0, 1e12);
    let sum_abs_y: f64 = y.iter().map(|v| v.abs()).sum();
    let mut w = vec![1.0_f64; n];
    let mut z = vec![0.0_f64; n];

    for t in 1..=max_iter.max(1) {
        z = solve_whittaker_d2(&w, y, lam);
        let mut dssn = 0.0_f64;
        let mut max_abs_neg = 0.0_f64;
        for i in 0..n {
            let d = y[i] - z[i];
            if d < 0.0 {
                let ad = -d;
                dssn += ad;
                if ad > max_abs_neg {
                    max_abs_neg = ad;
                }
            }
        }
        if dssn <= 1e-18 || (sum_abs_y > 0.0 && dssn < 0.001 * sum_abs_y) {
            break;
        }
        let tf = t as f64;
        for i in 0..n {
            let d = y[i] - z[i];
            if d >= 0.0 {
                w[i] = 0.0;
            } else {
                w[i] = (tf * (-d) / dssn).min(60.0).exp();
            }
        }
        let end_w = (tf * max_abs_neg / dssn).min(60.0).exp();
        w[0] = end_w;
        w[n - 1] = end_w;
    }
    Ok(z)
}

/// Evaluate all degree-`deg` Bernstein basis polynomials `B_{0..=deg, deg}(x)` at `x ∈ [0, 1]`
/// via the overflow-free de Casteljau recurrence.
fn bernstein_basis_row(x: f64, deg: usize, out: &mut [f64]) {
    let omx = 1.0 - x;
    out[0] = 1.0;
    for r in 1..=deg {
        out[r] = 0.0;
        for j in (1..=r).rev() {
            out[j] = omx * out[j] + x * out[j - 1];
        }
        out[0] *= omx;
    }
}

/// Automated Bernstein polynomial baseline correction (Brown, *J. Magn. Reson. A* 1995)
/// using recurrence-evaluated basis functions (`degree ∈ 1..=20`), `faer` QR least squares,
/// and iterative asymmetric sigma clipping of positive peaks.
pub fn bernstein_baseline(
    y: &[f64],
    degree: usize,
    max_iter: usize,
    sigma_clip: f64,
) -> Result<Vec<f64>, String> {
    if y.iter().any(|v| !v.is_finite()) {
        return Err("bernstein_baseline: input contains non-finite samples".into());
    }
    if !sigma_clip.is_finite() || sigma_clip <= 0.0 {
        return Err("bernstein_baseline: sigma_clip must be finite and positive".into());
    }
    let n = y.len();
    let deg = degree.clamp(1, 20);
    let cols = deg + 1;
    if n <= cols {
        return Ok(y.to_vec());
    }

    let denom = (n - 1) as f64;
    let mut basis = vec![vec![0.0_f64; cols]; n];
    for (i, row) in basis.iter_mut().enumerate() {
        bernstein_basis_row(i as f64 / denom, deg, row);
    }

    let mut mask = vec![true; n];
    let mut baseline = vec![0.0_f64; n];
    for _ in 0..max_iter.max(1) {
        let active: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        if active.len() <= cols {
            break;
        }
        let mut a = faer::Mat::<f64>::zeros(active.len(), cols);
        let mut b = faer::Mat::<f64>::zeros(active.len(), 1);
        for (row, &idx) in active.iter().enumerate() {
            for c in 0..cols {
                a[(row, c)] = basis[idx][c];
            }
            b[(row, 0)] = y[idx];
        }
        let sol = a.qr().solve_lstsq(&b);
        for i in 0..n {
            baseline[i] = (0..cols).map(|c| basis[i][c] * sol[(c, 0)]).sum();
        }

        let mut res: Vec<f64> = active.iter().map(|&i| y[i] - baseline[i]).collect();
        res.sort_by(|u, v| u.total_cmp(v));
        let med = res[res.len() / 2];
        let mut abs_dev: Vec<f64> = active
            .iter()
            .map(|&i| (y[i] - baseline[i] - med).abs())
            .collect();
        abs_dev.sort_by(|u, v| u.total_cmp(v));
        let sigma = (abs_dev[abs_dev.len() / 2] / 0.674_489_75).max(1e-12);

        let mut next_mask = vec![false; n];
        let mut kept = 0usize;
        for i in 0..n {
            if (y[i] - baseline[i]) < sigma_clip * sigma {
                next_mask[i] = true;
                kept += 1;
            }
        }
        if kept <= cols || next_mask == mask {
            break;
        }
        mask = next_mask;
    }
    Ok(baseline)
}

/// Whittaker penalized least-squares smoother (Eilers, *Anal. Chem.* 2003) in `O(N)`.
///
/// Optional `mask`: `true` keeps the sample (`w = 1`), `false` smoothly interpolates across
/// the missing/masked gap (`w = 0`).
pub fn whittaker_smooth(y: &[f64], lambda: f64, mask: Option<&[bool]>) -> Result<Vec<f64>, String> {
    if y.iter().any(|v| !v.is_finite()) {
        return Err("whittaker_smooth: input contains non-finite samples".into());
    }
    if !lambda.is_finite() || lambda < 0.0 {
        return Err("whittaker_smooth: lambda must be finite and non-negative".into());
    }
    if let Some(m) = mask
        && m.len() != y.len()
    {
        return Err(format!(
            "whittaker_smooth: mask length {} != signal length {}",
            m.len(),
            y.len()
        ));
    }
    if y.len() < 3 || lambda == 0.0 {
        return Ok(y.to_vec());
    }
    let w: Vec<f64> = match mask {
        Some(m) => m.iter().map(|&keep| if keep { 1.0 } else { 0.0 }).collect(),
        None => vec![1.0; y.len()],
    };
    if w.iter().all(|&v| v == 0.0) {
        return Err("whittaker_smooth: mask excludes every sample".into());
    }
    Ok(solve_whittaker_d2(&w, y, lambda.min(1e12)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    #[test]
    fn topspin_sine_bell_matches_ssb_definitions() {
        let fid = Signal1D::new(
            vec![Complex64::new(1.0, 0.0); 17],
            Domain::Time,
            AcquisitionParams::default(),
        );
        // SSB = 2 -> cosine bell starting at 1.0, ending at 0.0
        let qsine2 = topspin_sine_bell(&fid, 2.0, 2.0);
        assert!((qsine2.data[0].re - 1.0).abs() < 1e-12);
        assert!(qsine2.data[16].re.abs() < 1e-12);
        assert!((qsine2.data[8].re - 0.5).abs() < 1e-12); // cos^2(pi/4) = 0.5

        // SSB = 1 -> unshifted sine starting and ending at 0.0, peaking at midpoint = 1.0
        let sine1 = topspin_sine_bell(&fid, 1.0, 1.0);
        assert!(sine1.data[0].re.abs() < 1e-12);
        assert!((sine1.data[8].re - 1.0).abs() < 1e-12);
        assert!(sine1.data[16].re.abs() < 1e-12);
    }

    #[test]
    fn traficante_traf_and_trafs_are_finite_and_shaped_correctly() {
        let mut meta = AcquisitionParams::default();
        meta.axis.spectral_width_hz = 1000.0;
        let fid = Signal1D::new(vec![Complex64::new(1.0, 0.0); 256], Domain::Time, meta);

        let traf = apodize_traficante(&fid, 5.0, false);
        assert!(traf.data.iter().all(|c| c.is_finite()));
        assert!((traf.data[0].re - 1.0).abs() < 1e-12);
        // Resolution enhancement peaks near midpoint T/2 above 1.0, then decays toward T
        assert!(traf.data[128].re > 1.5);
        assert!(traf.data[255].re < traf.data[128].re);

        let trafs = apodize_traficante(&fid, 5.0, true);
        assert!(trafs.data[0].re > 0.99);
        assert!((trafs.data[128].re - 0.5).abs() < 0.05);
        assert!(trafs.data[255].re < 0.01);

        // Extreme LB must not overflow
        let huge = apodize_traficante(&fid, 1e6, false);
        assert!(huge.data.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn savitzky_golay_derivatives_exact_on_cubic_polynomial() {
        let dx = 0.25;
        let y: Vec<f64> = (0..40)
            .map(|i| {
                let x = i as f64 * dx;
                0.5 * x * x * x - 2.0 * x * x + 3.0 * x - 1.0
            })
            .collect();
        let d0 = savitzky_golay_derivative(&y, 4, 3, 0, dx).unwrap();
        let d1 = savitzky_golay_derivative(&y, 4, 3, 1, dx).unwrap();
        let d2 = savitzky_golay_derivative(&y, 4, 3, 2, dx).unwrap();
        for i in 0..40 {
            let x = i as f64 * dx;
            assert!((d0[i] - y[i]).abs() < 1e-9, "d0[{i}]");
            assert!(
                (d1[i] - (1.5 * x * x - 4.0 * x + 3.0)).abs() < 1e-8,
                "d1[{i}]"
            );
            assert!((d2[i] - (3.0 * x - 4.0)).abs() < 1e-7, "d2[{i}]");
        }
    }

    #[test]
    fn airpls_and_bernstein_recover_baseline_under_sharp_peaks_and_reject_nan() {
        let n = 256;
        let true_bl: Vec<f64> = (0..n)
            .map(|i| {
                let x = i as f64 / (n - 1) as f64;
                1.5 + 0.8 * x - 0.6 * x * x + 0.2 * (3.0 * x).sin()
            })
            .collect();
        let mut y = true_bl.clone();
        for (i, slot) in y.iter_mut().enumerate() {
            let d1 = (i as f64 - 80.0) / 1.5;
            let d2 = (i as f64 - 175.0) / 1.5;
            *slot += 18.0 / (1.0 + d1 * d1) + 12.0 / (1.0 + d2 * d2);
        }

        let bl_air = airpls_baseline(&y, 1e4, 50).unwrap();
        let bl_bern = bernstein_baseline(&y, 6, 15, 2.5).unwrap();
        for &idx in &[20usize, 130, 230] {
            assert!(
                (bl_air[idx] - true_bl[idx]).abs() < 0.08,
                "air[{idx}]={} vs {}",
                bl_air[idx],
                true_bl[idx]
            );
            assert!(
                (bl_bern[idx] - true_bl[idx]).abs() < 0.05,
                "bern[{idx}]={} vs {}",
                bl_bern[idx],
                true_bl[idx]
            );
        }
        assert!((bl_air[80] - true_bl[80]).abs() < 0.25);
        assert!((bl_bern[80] - true_bl[80]).abs() < 0.1);

        let mut bad = y.clone();
        bad[10] = f64::NAN;
        assert!(airpls_baseline(&bad, 1e5, 20).is_err());
        assert!(bernstein_baseline(&bad, 5, 10, 2.5).is_err());
        assert!(whittaker_smooth(&bad, 100.0, None).is_err());
    }

    #[test]
    fn whittaker_smooth_interpolates_masked_gap() {
        let n = 64;
        let y: Vec<f64> = (0..n).map(|i| 2.0 + 0.05 * i as f64).collect();
        let mut corrupt = y.clone();
        let mut mask = vec![true; n];
        for i in 28..36 {
            corrupt[i] = 100.0;
            mask[i] = false;
        }
        let smoothed = whittaker_smooth(&corrupt, 1e3, Some(&mask)).unwrap();
        for i in 0..n {
            assert!((smoothed[i] - y[i]).abs() < 1e-4, "i={i}");
        }
    }
}
