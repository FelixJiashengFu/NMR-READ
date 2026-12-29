//! Pseudo-2D NMR relaxation (`T1` inversion/saturation recovery, `T2` CPMG) and
//! pulsed-field-gradient diffusion (`DOSY` Stejskal-Tanner) curve fitting via `faer`
//! Levenberg-Marquardt optimization with exact 1σ covariance parameter errors,
//! HR-DOSY 2D pseudo-spectrum reconstruction, and synthetic pseudo-2D generators.

use crate::multiscan::SplitMix64;
use crate::peaks::pick_peaks;
use faer::Side;
use faer::linalg::solvers::Solve;
use nmr_core::{
    AcquisitionParams, AxisMeta, DecayFitCurve, Domain, DosySequence, DosySpectrum2D,
    DynamicsFitResult, DynamicsModel, NmrFormat, Pseudo2DAxis, Pseudo2DAxisKind, Signal1D,
    Signal2D,
};
use num_complex::Complex64;
use std::f64::consts::LN_10;

const H1_GAMMA_RAD_S_T: f64 = 2.675_221_874_4e8;

fn solve_linear(a: &faer::Mat<f64>, b: &faer::Mat<f64>) -> Option<faer::Mat<f64>> {
    let sol = match a.llt(Side::Lower) {
        Ok(llt) => llt.solve(b),
        Err(_) => a.qr().solve(b),
    };
    for r in 0..sol.nrows() {
        for c in 0..sol.ncols() {
            if !sol[(r, c)].is_finite() {
                return None;
            }
        }
    }
    Some(sol)
}

/// Output bundle from the shared 1D Levenberg-Marquardt solver.
struct LmFitOutput {
    theta: Vec<f64>,
    errors: Vec<f64>,
    y_fitted: Vec<f64>,
    r_squared: f64,
    rmse: f64,
}

/// Shared Levenberg-Marquardt nonlinear least-squares solver returning optimal parameters,
/// exact 1σ covariance standard errors, fitted curve, `R²`, and `RMSE`.
fn run_lm_1d<F>(
    xs: &[f64],
    ys: &[f64],
    init: Vec<f64>,
    bounds: &[(f64, f64)],
    max_iter: usize,
    eval_point: F,
) -> Result<LmFitOutput, String>
where
    F: Fn(f64, &[f64], &mut [f64]) -> f64,
{
    let n = xs.len();
    let p = init.len();
    if n < p || p == 0 {
        return Err(format!(
            "Need at least {p} points to fit {p} parameters (got {n})."
        ));
    }

    let mut theta: Vec<f64> = init
        .into_iter()
        .zip(bounds.iter())
        .map(|(v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    let mut jac_row = vec![0.0_f64; p];
    let mut y_hat: Vec<f64> = xs
        .iter()
        .map(|&x| eval_point(x, &theta, &mut jac_row))
        .collect();
    let mut rss: f64 = ys
        .iter()
        .zip(y_hat.iter())
        .map(|(y, yh)| (y - yh).powi(2))
        .sum();
    let mut lambda = 1e-2_f64;

    for _ in 0..max_iter.max(1) {
        let (jtj, jtr) = build_normal_eqs(xs, ys, &y_hat, &theta, p, &eval_point);
        let mut accepted = false;
        for _ in 0..10 {
            let mut a = jtj.clone();
            for j in 0..p {
                a[(j, j)] += lambda * a[(j, j)].abs().max(1e-8);
            }
            let Some(step) = solve_linear(&a, &jtr) else {
                lambda = (lambda * 10.0).min(1e12);
                continue;
            };
            let trial: Vec<f64> = (0..p)
                .map(|j| (theta[j] + step[(j, 0)]).clamp(bounds[j].0, bounds[j].1))
                .collect();
            let trial_hat: Vec<f64> = xs
                .iter()
                .map(|&x| eval_point(x, &trial, &mut jac_row))
                .collect();
            let trial_rss: f64 = ys
                .iter()
                .zip(trial_hat.iter())
                .map(|(y, yh)| (y - yh).powi(2))
                .sum();

            if trial_rss.is_finite() && trial_rss < rss {
                let rel = (rss - trial_rss) / rss.max(1e-30);
                theta = trial;
                y_hat = trial_hat;
                rss = trial_rss;
                lambda = (lambda / 3.0).max(1e-12);
                accepted = true;
                if rel < 1e-12 {
                    break;
                }
                break;
            }
            lambda = (lambda * 5.0).min(1e12);
        }
        if !accepted {
            break;
        }
    }

    // 1-sigma parameter standard errors: sqrt((RSS / (N - P)) * (J^T J)^{-1}_{jj})
    let errors = if n > p {
        let (mut h, _) = build_normal_eqs(xs, ys, &y_hat, &theta, p, &eval_point);
        let mut eye = faer::Mat::<f64>::zeros(p, p);
        for j in 0..p {
            eye[(j, j)] = 1.0;
        }
        let inv = solve_linear(&h, &eye).or_else(|| {
            for j in 0..p {
                h[(j, j)] += 1e-12 * h[(j, j)].abs().max(1.0);
            }
            solve_linear(&h, &eye)
        });
        let s2 = rss / (n - p) as f64;
        match inv {
            Some(cov) => (0..p)
                .map(|j| {
                    let v = (s2 * cov[(j, j)].max(0.0)).sqrt();
                    if v.is_finite() { v } else { 0.0 }
                })
                .collect(),
            None => vec![0.0; p],
        }
    } else {
        vec![0.0; p]
    };

    let mean_y = ys.iter().sum::<f64>() / n as f64;
    let tss: f64 = ys.iter().map(|y| (y - mean_y).powi(2)).sum();
    let r_squared = if tss > 1e-30 { 1.0 - rss / tss } else { 1.0 };
    let rmse = (rss / n as f64).sqrt();
    Ok(LmFitOutput {
        theta,
        errors,
        y_fitted: y_hat,
        r_squared,
        rmse,
    })
}

fn build_normal_eqs<F>(
    xs: &[f64],
    ys: &[f64],
    y_hat: &[f64],
    theta: &[f64],
    p: usize,
    eval_point: &F,
) -> (faer::Mat<f64>, faer::Mat<f64>)
where
    F: Fn(f64, &[f64], &mut [f64]) -> f64,
{
    let mut jtj = faer::Mat::<f64>::zeros(p, p);
    let mut jtr = faer::Mat::<f64>::zeros(p, 1);
    let mut row = vec![0.0_f64; p];
    for ((&x, &y), &yh) in xs.iter().zip(ys.iter()).zip(y_hat.iter()) {
        let _ = eval_point(x, theta, &mut row);
        let res = y - yh;
        for a in 0..p {
            jtr[(a, 0)] += row[a] * res;
            for b in a..p {
                jtj[(a, b)] += row[a] * row[b];
            }
        }
    }
    for a in 0..p {
        for b in 0..a {
            jtj[(a, b)] = jtj[(b, a)];
        }
    }
    (jtj, jtr)
}

fn validate_series(xs: &[f64], ys: &[f64], min_pts: usize) -> Result<(), String> {
    if xs.len() != ys.len() || xs.len() < min_pts {
        return Err(format!(
            "Relaxation/diffusion fit requires matching slices of at least {min_pts} points."
        ));
    }
    if xs.iter().any(|v| !v.is_finite() || *v < 0.0) || ys.iter().any(|v| !v.is_finite()) {
        return Err("Series contains negative delays/gradients or non-finite values.".into());
    }
    let min_x = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_x - min_x <= 0.0 {
        return Err("Independent variable values must not be constant.".into());
    }
    Ok(())
}

fn label_opt(label: &str) -> Option<String> {
    let t = label.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

/// Fit `T1` inversion-recovery `M(t) = M0 * (1 - 2 * a * exp(-t / T1))`.
pub fn fit_t1_inversion_recovery(
    delays_s: &[f64],
    intensities: &[f64],
    ppm: f64,
    label: &str,
) -> Result<DecayFitCurve, String> {
    validate_series(delays_s, intensities, 3)?;
    let mut order: Vec<usize> = (0..delays_s.len()).collect();
    order.sort_by(|&a, &b| delays_s[a].total_cmp(&delays_s[b]));

    let t_scale = delays_s[*order.last().unwrap()].max(1e-6);
    let y_scale = intensities
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let ts: Vec<f64> = delays_s.iter().map(|&t| t / t_scale).collect();
    let ys: Vec<f64> = intensities.iter().map(|&y| y / y_scale).collect();

    let y_first = ys[order[0]];
    let y_last = ys[*order.last().unwrap()];
    let m0_init = if y_last.abs() > 0.1 { y_last } else { 1.0 };
    let a_init = ((m0_init - y_first) / (2.0 * m0_init)).clamp(0.5, 1.2);
    let mut t1_init = 0.25;
    for w in order.windows(2) {
        let (y0, y1) = (ys[w[0]], ys[w[1]]);
        if (y0 <= 0.0 && y1 >= 0.0) || (y0 >= 0.0 && y1 <= 0.0) {
            let frac = if (y1 - y0).abs() > 1e-12 {
                (-y0 / (y1 - y0)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let t_zero = ts[w[0]] + frac * (ts[w[1]] - ts[w[0]]);
            let ln2a = (2.0 * a_init).ln().max(0.1);
            t1_init = (t_zero / ln2a).clamp(1e-3, 10.0);
            break;
        }
    }

    let bounds = [(-10.0, 10.0), (0.2, 1.5), (1e-4, 1e3)];
    let fit = run_lm_1d(
        &ts,
        &ys,
        vec![m0_init, a_init, t1_init],
        &bounds,
        120,
        |t, th, j| {
            let (m0, a, t1) = (th[0], th[1], th[2]);
            let e = (-t / t1).exp();
            j[0] = 1.0 - 2.0 * a * e;
            j[1] = -2.0 * m0 * e;
            j[2] = -2.0 * m0 * a * (t / (t1 * t1)) * e;
            m0 * (1.0 - 2.0 * a * e)
        },
    )?;

    Ok(DecayFitCurve {
        ppm,
        label: label_opt(label),
        x_values: delays_s.to_vec(),
        y_observed: intensities.to_vec(),
        y_fitted: fit.y_fitted.into_iter().map(|v| v * y_scale).collect(),
        amplitude: fit.theta[0] * y_scale,
        primary_value: fit.theta[2] * t_scale,
        primary_error: fit.errors[2] * t_scale,
        secondary_param: Some(fit.theta[1]),
        r_squared: fit.r_squared,
        rmse: fit.rmse * y_scale,
    })
}

/// Fit `T1` saturation-recovery `M(t) = M0 * (1 - exp(-t / T1)) + c`.
pub fn fit_t1_saturation_recovery(
    delays_s: &[f64],
    intensities: &[f64],
    ppm: f64,
    label: &str,
) -> Result<DecayFitCurve, String> {
    validate_series(delays_s, intensities, 3)?;
    let mut order: Vec<usize> = (0..delays_s.len()).collect();
    order.sort_by(|&a, &b| delays_s[a].total_cmp(&delays_s[b]));

    let t_scale = delays_s[*order.last().unwrap()].max(1e-6);
    let y_scale = intensities
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let ts: Vec<f64> = delays_s.iter().map(|&t| t / t_scale).collect();
    let ys: Vec<f64> = intensities.iter().map(|&y| y / y_scale).collect();

    let c_init = ys[order[0]].clamp(-1.0, 0.5);
    let m0_init = (ys[*order.last().unwrap()] - c_init).clamp(-10.0, 10.0);
    let half_target = c_init + 0.5 * m0_init;
    let mut t1_init = 0.25;
    for w in order.windows(2) {
        let (y0, y1) = (ys[w[0]] - half_target, ys[w[1]] - half_target);
        if y0 * y1 <= 0.0 {
            let frac = if (y1 - y0).abs() > 1e-12 {
                (-y0 / (y1 - y0)).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let t_half = ts[w[0]] + frac * (ts[w[1]] - ts[w[0]]);
            t1_init = (t_half / std::f64::consts::LN_2).clamp(1e-3, 10.0);
            break;
        }
    }

    let bounds = [(-10.0, 10.0), (1e-4, 1e3), (-5.0, 5.0)];
    let fit = run_lm_1d(
        &ts,
        &ys,
        vec![m0_init, t1_init, c_init],
        &bounds,
        120,
        |t, th, j| {
            let (m0, t1, c) = (th[0], th[1], th[2]);
            let e = (-t / t1).exp();
            j[0] = 1.0 - e;
            j[1] = -m0 * (t / (t1 * t1)) * e;
            j[2] = 1.0;
            m0 * (1.0 - e) + c
        },
    )?;

    Ok(DecayFitCurve {
        ppm,
        label: label_opt(label),
        x_values: delays_s.to_vec(),
        y_observed: intensities.to_vec(),
        y_fitted: fit.y_fitted.into_iter().map(|v| v * y_scale).collect(),
        amplitude: fit.theta[0] * y_scale,
        primary_value: fit.theta[1] * t_scale,
        primary_error: fit.errors[1] * t_scale,
        secondary_param: Some(fit.theta[2] * y_scale),
        r_squared: fit.r_squared,
        rmse: fit.rmse * y_scale,
    })
}

fn log_linear_decay_rate(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let max_y = ys.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    let pts: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys.iter())
        .filter(|(_, y)| **y > 0.05 * max_y)
        .map(|(&x, &y)| (x, y.ln()))
        .collect();
    if pts.len() < 2 {
        return (max_y, 1.0);
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let my = pts.iter().map(|(_, ly)| *ly).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, ly) in &pts {
        num += (x - mx) * (ly - my);
        den += (x - mx).powi(2);
    }
    if den > 1e-15 {
        let slope = num / den;
        let intercept = my - slope * mx;
        (
            intercept.exp().clamp(0.1 * max_y, 5.0 * max_y),
            (-slope).max(1e-3),
        )
    } else {
        (max_y, 1.0)
    }
}

/// Fit `T2` CPMG transverse relaxation `M(t) = M0 * exp(-t / T2) [+ c]`.
pub fn fit_t2_cpmg(
    delays_s: &[f64],
    intensities: &[f64],
    ppm: f64,
    label: &str,
    fit_offset: bool,
) -> Result<DecayFitCurve, String> {
    let min_pts = if fit_offset { 3 } else { 2 };
    validate_series(delays_s, intensities, min_pts)?;
    let t_scale = delays_s.iter().copied().fold(0.0_f64, f64::max).max(1e-6);
    let y_scale = intensities
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let ts: Vec<f64> = delays_s.iter().map(|&t| t / t_scale).collect();
    let ys: Vec<f64> = intensities.iter().map(|&y| y / y_scale).collect();

    let (m0_init, rate_init) = log_linear_decay_rate(&ts, &ys);
    let t2_init = (1.0 / rate_init).clamp(1e-3, 1e2);

    let fit = if fit_offset {
        let c_init = ys
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .clamp(-0.5, 0.3);
        let bounds = [(1e-6, 10.0), (1e-4, 1e3), (-5.0, 5.0)];
        run_lm_1d(
            &ts,
            &ys,
            vec![m0_init, t2_init, c_init],
            &bounds,
            120,
            |t, th, j| {
                let (m0, t2, c) = (th[0], th[1], th[2]);
                let e = (-t / t2).exp();
                j[0] = e;
                j[1] = m0 * (t / (t2 * t2)) * e;
                j[2] = 1.0;
                m0 * e + c
            },
        )?
    } else {
        let bounds = [(1e-6, 10.0), (1e-4, 1e3)];
        run_lm_1d(
            &ts,
            &ys,
            vec![m0_init, t2_init],
            &bounds,
            120,
            |t, th, j| {
                let (m0, t2) = (th[0], th[1]);
                let e = (-t / t2).exp();
                j[0] = e;
                j[1] = m0 * (t / (t2 * t2)) * e;
                m0 * e
            },
        )?
    };

    Ok(DecayFitCurve {
        ppm,
        label: label_opt(label),
        x_values: delays_s.to_vec(),
        y_observed: intensities.to_vec(),
        y_fitted: fit.y_fitted.into_iter().map(|v| v * y_scale).collect(),
        amplitude: fit.theta[0] * y_scale,
        primary_value: fit.theta[1] * t_scale,
        primary_error: fit.errors[1] * t_scale,
        secondary_param: if fit_offset {
            Some(fit.theta[2] * y_scale)
        } else {
            None
        },
        r_squared: fit.r_squared,
        rmse: fit.rmse * y_scale,
    })
}

/// Compute Stejskal-Tanner `b`-factors (`s / m²`) from a DOSY [`Pseudo2DAxis`].
fn compute_dosy_b_factors(axis: &Pseudo2DAxis) -> Result<Vec<f64>, String> {
    if axis.kind != Pseudo2DAxisKind::GradientTm {
        return Err("DOSY requires a gradient schedule calibrated in T/m.".into());
    }
    let little_delta = axis
        .little_delta_s
        .ok_or("DOSY fitting requires little_delta_s (δ in seconds).")?;
    let big_delta = axis
        .big_delta_s
        .ok_or("DOSY fitting requires big_delta_s (Δ in seconds).")?;
    let gamma = axis.gamma_rad_s_t.unwrap_or(H1_GAMMA_RAD_S_T);
    let sigma = axis.gradient_shape_factor;
    let tau = axis.tau_s.unwrap_or(0.0);

    if !little_delta.is_finite()
        || little_delta <= 0.0
        || !big_delta.is_finite()
        || big_delta <= 0.0
        || !gamma.is_finite()
        || gamma == 0.0
        || !sigma.is_finite()
        || sigma <= 0.0
        || !tau.is_finite()
        || tau < 0.0
    {
        return Err("Invalid DOSY timing, gyromagnetic ratio, or gradient shape factor.".into());
    }

    let seq = axis.dosy_sequence.unwrap_or(DosySequence::Monopolar);
    let delta_eff = match seq {
        DosySequence::Monopolar => big_delta - little_delta / 3.0,
        DosySequence::BipolarLed => big_delta - little_delta / 3.0 - 0.5 * tau,
        DosySequence::Dstebpgp3s => big_delta - (5.0 / 3.0) * little_delta - 3.0 * tau,
    };
    if !delta_eff.is_finite() || delta_eff <= 0.0 {
        return Err("Effective diffusion time (Δ_eff) must be positive.".into());
    }

    let mut bs = Vec::with_capacity(axis.values.len());
    for &g in &axis.values {
        if !g.is_finite() || g < 0.0 {
            return Err("DOSY gradient amplitudes must be finite and non-negative (T/m).".into());
        }
        let q = gamma * sigma * g * little_delta;
        bs.push(q * q * delta_eff);
    }
    Ok(bs)
}

/// Fit Stejskal-Tanner DOSY attenuation `I(b) = I0 * exp(-D * b)` for `Monopolar`,
/// `BipolarLed`, or `Dstebpgp3s` sequences, rescaling `b` (`* 1e-10` or adaptive) for conditioning.
pub fn fit_dosy_stejskal_tanner(
    pseudo_axis: &Pseudo2DAxis,
    intensities: &[f64],
    ppm: f64,
    label: &str,
) -> Result<DecayFitCurve, String> {
    let b_vals = compute_dosy_b_factors(pseudo_axis)?;
    validate_series(&b_vals, intensities, 2)?;

    let b_max = b_vals.iter().copied().fold(0.0_f64, f64::max);
    // Rescale b by 1e-10 (or adaptively if outside [1e-2, 1e2]) so LM Jacobian is O(1).
    let b_scale = if (1e8..=1e12).contains(&b_max) {
        1e-10
    } else {
        1.0 / b_max.max(1.0)
    };
    let y_scale = intensities
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);

    let bs: Vec<f64> = b_vals.iter().map(|&b| b * b_scale).collect();
    let ys: Vec<f64> = intensities.iter().map(|&y| y / y_scale).collect();
    let (i0_init, d_init) = log_linear_decay_rate(&bs, &ys);

    let bounds = [(1e-6, 10.0), (1e-6, 1e4)];
    let fit = run_lm_1d(&bs, &ys, vec![i0_init, d_init], &bounds, 120, |b, th, j| {
        let (i0, d_s) = (th[0], th[1]);
        let e = (-d_s * b).exp();
        j[0] = e;
        j[1] = -i0 * b * e;
        i0 * e
    })?;

    Ok(DecayFitCurve {
        ppm,
        label: label_opt(label),
        x_values: b_vals,
        y_observed: intensities.to_vec(),
        y_fitted: fit.y_fitted.into_iter().map(|v| v * y_scale).collect(),
        amplitude: fit.theta[0] * y_scale,
        primary_value: fit.theta[1] * b_scale,
        primary_error: fit.errors[1] * b_scale,
        secondary_param: None,
        r_squared: fit.r_squared,
        rmse: fit.rmse * y_scale,
    })
}

fn strongest_positive_row(sig: &Signal2D) -> usize {
    let mut best_row = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for r in 0..sig.rows {
        let row_max = sig
            .row(r)
            .iter()
            .map(|c| c.re)
            .fold(f64::NEG_INFINITY, f64::max);
        if row_max > best_val {
            best_val = row_max;
            best_row = r;
        }
    }
    best_row
}

fn relaxation_delays(axis: &Pseudo2DAxis, model: DynamicsModel) -> Result<Vec<f64>, String> {
    if matches!(
        model,
        DynamicsModel::DosyMonopolar
            | DynamicsModel::DosyBipolarLed
            | DynamicsModel::DosyDstebpgp3s
    ) {
        if axis.kind != Pseudo2DAxisKind::GradientTm {
            return Err("DOSY requires a gradient schedule calibrated in T/m.".into());
        }
        return Ok(Vec::new());
    }
    match axis.kind {
        Pseudo2DAxisKind::DelayS => Ok(axis.values.clone()),
        Pseudo2DAxisKind::LoopCount => {
            let duration = axis.tau_s.filter(|s| s.is_finite() && *s > 0.0)
                .ok_or("Loop counts are not seconds. Supply the calibrated duration per loop (tau_s) before fitting.")?;
            if axis
                .values
                .iter()
                .any(|n| !n.is_finite() || *n < 0.0 || n.fract() != 0.0)
            {
                return Err("Relaxation loop counts must be non-negative integers.".into());
            }
            Ok(axis.values.iter().map(|n| n * duration).collect())
        }
        _ => Err("T1/T2 fitting requires a calibrated delay schedule in seconds.".into()),
    }
}

/// Analyze a pseudo-2D relaxation (`T1`, `T2`) or diffusion (`DOSY`) [`Signal2D`] series.
///
/// When `peak_ppms` is empty, automatically picks up to 24 resonances from the strongest row.
pub fn analyze_pseudo_2d(
    sig: &Signal2D,
    model: DynamicsModel,
    peak_ppms: &[f64],
    half_window_bins: usize,
) -> Result<DynamicsFitResult, String> {
    if sig.rows < 3 || sig.cols < 2 || sig.rows.checked_mul(sig.cols) != Some(sig.data.len()) {
        return Err("Pseudo-2D dynamics analysis requires at least 3 rows and 2 columns.".into());
    }
    if sig.f2_domain != Domain::Frequency {
        return Err("Pseudo-2D dynamics analysis requires frequency-domain F2 rows.".into());
    }
    let pseudo = sig
        .meta
        .pseudo_2d
        .as_ref()
        .ok_or("Missing `meta.pseudo_2d` schedule on Signal2D.")?;
    if pseudo.values.len() != sig.rows {
        return Err(format!(
            "Pseudo-2D schedule length ({}) does not match row count ({}).",
            pseudo.values.len(),
            sig.rows
        ));
    }

    let delays_s = relaxation_delays(pseudo, model)?;
    let targets: Vec<f64> = if peak_ppms.is_empty() {
        let ref_row = strongest_positive_row(sig);
        let mut meta = sig.meta.clone();
        meta.indirect_axis = None;
        let row_sig = Signal1D::new(sig.row(ref_row).to_vec(), Domain::Frequency, meta);
        let picked_list = pick_peaks(&row_sig, 8.0, 6, false);
        let max_int = picked_list
            .peaks
            .iter()
            .map(|p| p.intensity)
            .fold(0.0_f64, f64::max);
        let row_re = row_sig.real();
        let min_prom = 6.0 * picked_list.noise_sigma;
        let mut picked: Vec<_> = picked_list
            .peaks
            .into_iter()
            .filter(|p| {
                if p.intensity < 0.05 * max_int {
                    return false;
                }
                let lo = p.index.saturating_sub(8);
                let hi = (p.index + 8).min(row_re.len() - 1);
                let left_min = row_re[lo..=p.index]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let right_min = row_re[p.index..=hi]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                (p.intensity - left_min).min(p.intensity - right_min) >= min_prom
            })
            .collect();
        picked.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
        picked.truncate(24);
        picked.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
        picked.into_iter().map(|p| p.ppm).collect()
    } else {
        peak_ppms.to_vec()
    };
    if targets.is_empty() {
        return Err("No peaks found to fit across pseudo-2D series.".into());
    }

    let axis = &sig.meta.axis;
    let first_ppm = axis.index_to_ppm(0, sig.cols);
    let step = axis.bin_width_ppm(sig.cols);
    let mut curves = Vec::with_capacity(targets.len());

    let last_ppm = axis.index_to_ppm(sig.cols - 1, sig.cols);
    if !step.is_finite() || step <= 0.0 || !first_ppm.is_finite() || !last_ppm.is_finite() {
        return Err("Dynamics fitting requires a finite, calibrated F2 axis.".into());
    }
    for (idx, &ppm) in targets.iter().enumerate() {
        if !ppm.is_finite() || !(last_ppm..=first_ppm).contains(&ppm) {
            return Err(format!(
                "Peak at {ppm} ppm is outside the sampled F2 axis ({first_ppm:.5} to {last_ppm:.5} ppm)."
            ));
        }
        let col = (((first_ppm - ppm) / step).round() as isize).clamp(0, (sig.cols - 1) as isize)
            as usize;
        let lo = col.saturating_sub(half_window_bins);
        let hi = col.saturating_add(half_window_bins).min(sig.cols - 1);
        let ys: Vec<f64> = (0..sig.rows)
            .map(|r| sig.row(r)[lo..=hi].iter().map(|c| c.re).sum())
            .collect();
        let label = format!("P{}", idx + 1);

        let curve = match model {
            DynamicsModel::T1InversionRecovery => {
                fit_t1_inversion_recovery(&delays_s, &ys, ppm, &label)?
            }
            DynamicsModel::T1SaturationRecovery => {
                fit_t1_saturation_recovery(&delays_s, &ys, ppm, &label)?
            }
            DynamicsModel::T2Cpmg => fit_t2_cpmg(&delays_s, &ys, ppm, &label, false)?,
            DynamicsModel::DosyMonopolar
            | DynamicsModel::DosyBipolarLed
            | DynamicsModel::DosyDstebpgp3s => {
                let mut axis_copy = pseudo.clone();
                axis_copy.dosy_sequence = Some(match model {
                    DynamicsModel::DosyMonopolar => DosySequence::Monopolar,
                    DynamicsModel::DosyBipolarLed => DosySequence::BipolarLed,
                    DynamicsModel::DosyDstebpgp3s => DosySequence::Dstebpgp3s,
                    _ => unreachable!(),
                });
                fit_dosy_stejskal_tanner(&axis_copy, &ys, ppm, &label)?
            }
        };
        curves.push(curve);
    }

    let primary_unit = match model {
        DynamicsModel::T1InversionRecovery
        | DynamicsModel::T1SaturationRecovery
        | DynamicsModel::T2Cpmg => "s".to_string(),
        DynamicsModel::DosyMonopolar
        | DynamicsModel::DosyBipolarLed
        | DynamicsModel::DosyDstebpgp3s => "m^2/s".to_string(),
    };

    Ok(DynamicsFitResult {
        model,
        primary_unit,
        curves,
    })
}

/// Reconstruct a non-negative 2D HR-DOSY pseudo-spectrum (`n_log_d × cols`) by depositing
/// Gaussian profiles along `log10(D)` weighted by each fitted peak's F2 lineshape in row 0.
pub fn build_dosy_2d_pseudo_spectrum(
    sig: &Signal2D,
    fit: &DynamicsFitResult,
    log_d_min: f64,
    log_d_max: f64,
    n_log_d: usize,
) -> Result<DosySpectrum2D, String> {
    if n_log_d < 2 || !log_d_min.is_finite() || !log_d_max.is_finite() || log_d_max <= log_d_min {
        return Err(
            "DOSY 2D projection requires n_log_d >= 2 and finite log_d_min < log_d_max.".into(),
        );
    }
    if sig.rows == 0 || sig.cols < 2 || sig.rows.checked_mul(sig.cols) != Some(sig.data.len()) {
        return Err("Invalid 2D signal for DOSY projection.".into());
    }

    let cols = sig.cols;
    let f2_ppm = sig.meta.axis.ppm_axis(cols);
    let d_step = (log_d_max - log_d_min) / (n_log_d - 1) as f64;
    let log10_d_axis: Vec<f64> = (0..n_log_d)
        .map(|r| log_d_min + r as f64 * d_step)
        .collect();
    let ref_row: Vec<f64> = sig.row(0).iter().map(|c| c.re.max(0.0)).collect();

    let first_ppm = sig.meta.axis.index_to_ppm(0, cols);
    let ppm_step = sig.meta.axis.bin_width_ppm(cols);
    let mut matrix = vec![0.0_f64; n_log_d * cols];

    for curve in &fit.curves {
        if !curve.primary_value.is_finite() || curve.primary_value <= 0.0 {
            continue;
        }
        let log_d0 = curve.primary_value.log10();
        let sigma_log_d = (curve.primary_error / (curve.primary_value * LN_10)).max(1.5 * d_step);
        let col = (((first_ppm - curve.ppm) / ppm_step).round() as isize)
            .clamp(0, (cols - 1) as isize) as usize;
        let peak_h = ref_row[col];
        let max_hw = (0.08 / ppm_step.max(1e-6)).ceil().clamp(2.0, 24.0) as usize;

        let mut c_lo = col;
        while c_lo > col.saturating_sub(max_hw) && peak_h > 0.0 && ref_row[c_lo - 1] > 0.02 * peak_h
        {
            c_lo -= 1;
        }
        let mut c_hi = col;
        while c_hi < (col + max_hw).min(cols - 1)
            && peak_h > 0.0
            && ref_row[c_hi + 1] > 0.02 * peak_h
        {
            c_hi += 1;
        }

        for (r, &ld) in log10_d_axis.iter().enumerate() {
            let z = (ld - log_d0) / sigma_log_d;
            if z.abs() > 6.0 {
                continue;
            }
            let g_d = (-0.5 * z * z).exp();
            let row_off = r * cols;
            if peak_h > 0.0 {
                for c in c_lo..=c_hi {
                    matrix[row_off + c] += ref_row[c] * g_d;
                }
            } else {
                for c in col.saturating_sub(2)..=(col + 2).min(cols - 1) {
                    let df = (c as f64 - col as f64) / 1.5;
                    matrix[row_off + c] += curve.amplitude.abs() * (-0.5 * df * df).exp() * g_d;
                }
            }
        }
    }

    Ok(DosySpectrum2D {
        rows: n_log_d,
        cols,
        matrix,
        f2_ppm,
        log10_d_axis,
    })
}

fn synthetic_pseudo_2d_base(
    title: &str,
    rows: usize,
    cols: usize,
    pseudo: Pseudo2DAxis,
    row_amps: &[Vec<(f64, f64, f64)>], // per row: (ppm, amp, hwhm_ppm)
    noise_sigma: f64,
    seed: u64,
) -> Signal2D {
    let axis = AxisMeta {
        nucleus: "1H".into(),
        spectrometer_freq_mhz: 500.0,
        spectral_width_hz: 5000.0, // 10 ppm
        offset_ppm: None,
        carrier_ppm: 5.0,
    };
    let x = axis.ppm_axis(cols);
    let mut rng = SplitMix64::new(seed);
    let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];

    for (r, peaks) in row_amps.iter().enumerate() {
        for (c, &ppm) in x.iter().enumerate() {
            let mut val = 0.0;
            for &(p0, amp, hwhm) in peaks {
                let d = (ppm - p0) / hwhm;
                val += amp / (1.0 + d * d);
            }
            if noise_sigma > 0.0 {
                let (nr, ni) = rng.next_gaussian_pair();
                val += nr * noise_sigma;
                data[r * cols + c] = Complex64::new(val, ni * noise_sigma);
            } else {
                data[r * cols + c] = Complex64::new(val, 0.0);
            }
        }
    }

    let meta = AcquisitionParams {
        title: title.into(),
        format: NmrFormat::Synthetic,
        axis,
        indirect_axis: None,
        group_delay: None,
        num_scans: 1,
        vendor_params: Default::default(),
        pseudo_2d: Some(pseudo),
        ..Default::default()
    };
    Signal2D::new(rows, cols, data, Domain::Frequency, Domain::Time, meta)
}

/// Generate a synthetic pseudo-2D `T1` inversion-recovery dataset with 3 peaks
/// (`7.26 ppm` T1=1.20 s, `3.72 ppm` T1=0.65 s, `1.25 ppm` T1=2.10 s).
pub fn generate_synthetic_t1_array() -> Signal2D {
    let delays: Vec<f64> = vec![
        0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 3.5, 5.0, 7.5, 10.0,
    ];
    let specs: [(f64, f64, f64, f64); 3] = [
        (7.26, 12.0, 1.20, 0.98),
        (3.72, 10.0, 0.65, 0.98),
        (1.25, 15.0, 2.10, 0.98),
    ];
    let row_amps: Vec<Vec<(f64, f64, f64)>> = delays
        .iter()
        .map(|&t| {
            specs
                .iter()
                .map(|&(ppm, m0, t1, a)| (ppm, m0 * (1.0 - 2.0 * a * (-t / t1).exp()), 0.015))
                .collect()
        })
        .collect();
    let pseudo = Pseudo2DAxis::new(Pseudo2DAxisKind::DelayS, delays);
    synthetic_pseudo_2d_base(
        "Synthetic T1 Inversion Recovery",
        row_amps.len(),
        1024,
        pseudo,
        &row_amps,
        0.02,
        101,
    )
}

/// Generate a synthetic pseudo-2D `T2` CPMG dataset with 3 peaks
/// (`7.26 ppm` T2=0.15 s, `3.72 ppm` T2=0.08 s, `1.25 ppm` T2=0.25 s).
pub fn generate_synthetic_t2_array() -> Signal2D {
    let delays: Vec<f64> = vec![
        0.005, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50, 0.65,
    ];
    let specs: [(f64, f64, f64); 3] = [(7.26, 12.0, 0.15), (3.72, 10.0, 0.08), (1.25, 15.0, 0.25)];
    let row_amps: Vec<Vec<(f64, f64, f64)>> = delays
        .iter()
        .map(|&t| {
            specs
                .iter()
                .map(|&(ppm, m0, t2)| (ppm, m0 * (-t / t2).exp(), 0.015))
                .collect()
        })
        .collect();
    let pseudo = Pseudo2DAxis::new(Pseudo2DAxisKind::DelayS, delays);
    synthetic_pseudo_2d_base(
        "Synthetic T2 CPMG",
        row_amps.len(),
        1024,
        pseudo,
        &row_amps,
        0.02,
        202,
    )
}

/// Generate a synthetic pseudo-2D `DOSY` Bipolar-LED dataset (2-component mixture:
/// fast small molecule `D = 1.15e-9 m²/s` at 3.72 & 1.25 ppm; slow solute `D = 3.20e-10 m²/s` at 7.10 ppm).
pub fn generate_synthetic_dosy_array() -> Signal2D {
    let n_grad = 16usize;
    let grads: Vec<f64> = (0..n_grad)
        .map(|i| 0.02 + (0.50 - 0.02) * (i as f64) / (n_grad - 1) as f64)
        .collect();
    let mut pseudo = Pseudo2DAxis::new(Pseudo2DAxisKind::GradientTm, grads);
    pseudo.little_delta_s = Some(0.002);
    pseudo.big_delta_s = Some(0.050);
    pseudo.tau_s = Some(0.0002);
    pseudo.gradient_shape_factor = 0.9;
    pseudo.gamma_rad_s_t = Some(H1_GAMMA_RAD_S_T);
    pseudo.dosy_sequence = Some(DosySequence::BipolarLed);

    let b_vals = compute_dosy_b_factors(&pseudo).expect("valid synthetic DOSY timing");
    let specs = [
        (7.10, 12.0, 3.20e-10),
        (3.72, 10.0, 1.15e-9),
        (1.25, 15.0, 1.15e-9),
    ];
    let row_amps: Vec<Vec<(f64, f64, f64)>> = b_vals
        .iter()
        .map(|&b| {
            specs
                .iter()
                .map(|&(ppm, i0, d)| (ppm, i0 * (-d * b).exp(), 0.015))
                .collect()
        })
        .collect();

    synthetic_pseudo_2d_base(
        "Synthetic Bipolar-LED DOSY",
        n_grad,
        1024,
        pseudo,
        &row_amps,
        0.02,
        303,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t1_inversion_and_saturation_recovery_recover_true_t1_within_1_percent() {
        let sig = generate_synthetic_t1_array();
        let res = analyze_pseudo_2d(&sig, DynamicsModel::T1InversionRecovery, &[], 2).unwrap();
        assert_eq!(res.primary_unit, "s");
        assert_eq!(res.curves.len(), 3);

        let expected = [(7.26, 1.20), (3.72, 0.65), (1.25, 2.10)];
        for &(ppm, true_t1) in &expected {
            let curve = res
                .curves
                .iter()
                .find(|c| (c.ppm - ppm).abs() < 0.05)
                .unwrap_or_else(|| panic!("missing T1 curve at {ppm}"));
            let rel_err = (curve.primary_value - true_t1).abs() / true_t1;
            assert!(
                rel_err < 0.01,
                "ppm={ppm} fitted T1={} vs true={true_t1} (err={rel_err:.4})",
                curve.primary_value
            );
            assert!(curve.primary_error.is_finite() && curve.primary_error >= 0.0);
            assert!(curve.r_squared > 0.999);
        }

        // Saturation recovery direct test
        let delays: [f64; 8] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let ys: Vec<f64> = delays
            .iter()
            .map(|&t| 12.0 * (1.0 - (-t / 0.85).exp()) + 0.3)
            .collect();
        let sat = fit_t1_saturation_recovery(&delays, &ys, 3.72, "Sat").unwrap();
        assert!((sat.primary_value - 0.85).abs() / 0.85 < 1e-4);
        assert!(sat.primary_error.is_finite());
    }

    #[test]
    fn pseudo_2d_requires_the_model_units_and_measured_peak_range() {
        let mut sig = generate_synthetic_t2_array();
        for ppm in [f64::NAN, -100.0, 500.0] {
            assert!(analyze_pseudo_2d(&sig, DynamicsModel::T2Cpmg, &[ppm], 2).is_err());
        }
        assert!(analyze_pseudo_2d(&sig, DynamicsModel::DosyMonopolar, &[1.25], 2).is_err());
        let mut axis = sig.meta.pseudo_2d.take().unwrap();
        axis.kind = Pseudo2DAxisKind::LoopCount;
        axis.values
            .iter_mut()
            .for_each(|t| *t = (*t / 0.005).round());
        for duration in [
            None,
            Some(f64::NAN),
            Some(0.0),
            Some(-0.1),
            Some(f64::INFINITY),
        ] {
            axis.tau_s = duration;
            sig.meta.pseudo_2d = Some(axis.clone());
            assert!(
                analyze_pseudo_2d(&sig, DynamicsModel::T2Cpmg, &[1.25], 2)
                    .unwrap_err()
                    .contains("tau_s")
            );
        }
        axis.tau_s = Some(0.005);
        sig.meta.pseudo_2d = Some(axis);
        let fit = analyze_pseudo_2d(&sig, DynamicsModel::T2Cpmg, &[1.25], 2).unwrap();
        assert!((fit.curves[0].primary_value - 0.25).abs() < 0.0025);
        assert_eq!(fit.curves[0].x_values[0], 0.005);
        let diffusion = generate_synthetic_dosy_array();
        assert!(analyze_pseudo_2d(&diffusion, DynamicsModel::T1InversionRecovery, &[], 2).is_err());
    }

    #[test]
    fn t2_cpmg_recovers_true_t2_within_1_percent() {
        let sig = generate_synthetic_t2_array();
        let res = analyze_pseudo_2d(&sig, DynamicsModel::T2Cpmg, &[], 2).unwrap();
        assert_eq!(res.primary_unit, "s");
        assert_eq!(res.curves.len(), 3);

        let expected = [(7.26, 0.15), (3.72, 0.08), (1.25, 0.25)];
        for &(ppm, true_t2) in &expected {
            let curve = res
                .curves
                .iter()
                .find(|c| (c.ppm - ppm).abs() < 0.05)
                .unwrap();
            let rel_err = (curve.primary_value - true_t2).abs() / true_t2;
            assert!(
                rel_err < 0.01,
                "ppm={ppm} fitted T2={} vs true={true_t2}",
                curve.primary_value
            );
            assert!(curve.primary_error.is_finite() && curve.primary_error >= 0.0);
            assert!(curve.r_squared > 0.999);
        }

        // Offset-enabled CPMG test
        let delays: [f64; 7] = [0.01, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0];
        let ys: Vec<f64> = delays
            .iter()
            .map(|&t| 8.0 * (-t / 0.18).exp() + 0.4)
            .collect();
        let fit = fit_t2_cpmg(&delays, &ys, 2.0, "Off", true).unwrap();
        assert!((fit.primary_value - 0.18).abs() / 0.18 < 1e-4);
        assert!((fit.secondary_param.unwrap() - 0.4).abs() < 1e-3);
    }

    #[test]
    fn dosy_recovers_true_diffusion_coefficients_and_builds_2d_spectrum() {
        let sig = generate_synthetic_dosy_array();
        let res = analyze_pseudo_2d(&sig, DynamicsModel::DosyBipolarLed, &[], 2).unwrap();
        assert_eq!(res.primary_unit, "m^2/s");
        assert_eq!(res.curves.len(), 3);

        let expected = [(7.10, 3.20e-10), (3.72, 1.15e-9), (1.25, 1.15e-9)];
        for &(ppm, true_d) in &expected {
            let curve = res
                .curves
                .iter()
                .find(|c| (c.ppm - ppm).abs() < 0.05)
                .unwrap();
            let rel_err = (curve.primary_value - true_d).abs() / true_d;
            assert!(
                rel_err < 0.01,
                "ppm={ppm} fitted D={:.3e} vs true={true_d:.3e} (err={rel_err:.4})",
                curve.primary_value
            );
            assert!(curve.primary_error.is_finite() && curve.primary_error >= 0.0);
            assert!(curve.r_squared > 0.999);
        }

        let dosy2d = build_dosy_2d_pseudo_spectrum(&sig, &res, -10.5, -8.5, 64).unwrap();
        assert_eq!(dosy2d.rows, 64);
        assert_eq!(dosy2d.cols, sig.cols);
        assert_eq!(dosy2d.matrix.len(), 64 * sig.cols);
        assert!(dosy2d.matrix.iter().all(|&v| v.is_finite() && v >= 0.0));
        assert!(dosy2d.matrix.iter().copied().fold(0.0_f64, f64::max) > 1.0);

        // Verify Monopolar & Dstebpgp3s sequence paths also recover D cleanly
        for seq in [DosySequence::Monopolar, DosySequence::Dstebpgp3s] {
            let mut axis = sig.meta.pseudo_2d.clone().unwrap();
            axis.dosy_sequence = Some(seq);
            let bs = compute_dosy_b_factors(&axis).unwrap();
            let ys: Vec<f64> = bs.iter().map(|&b| 10.0 * (-7.5e-10 * b).exp()).collect();
            let c = fit_dosy_stejskal_tanner(&axis, &ys, 3.5, "Mix").unwrap();
            assert!((c.primary_value - 7.5e-10).abs() / 7.5e-10 < 1e-4);
        }
    }
}
