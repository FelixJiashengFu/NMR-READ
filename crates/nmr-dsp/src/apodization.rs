use faer::linalg::solvers::Solve;
use nmr_core::{Domain, Signal1D};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowType {
    Exponential,
    LorentzToGauss,
    SineBell,
    Hanning,
    Hamming,
    /// Traficante resolution-enhancement matched window (`TRAF`).
    Traficante,
    /// Traficante SNR-enhanced matched window (`TRAFS`).
    TraficanteSnr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApodizationConfig {
    pub window: WindowType,
    /// Line broadening in Hz (positive = exponential decay, negative = Lorentz sharpening in GM).
    pub lb_hz: f64,
    /// Gaussian fraction [0.0..1.0] for Lorentz-to-Gauss window (maximum position as fraction of AQ).
    pub gb_frac: f64,
    /// Sine-bell shift (`0.0` = unshifted sin, `0.5` = cos-bell) and exponent power.
    pub sine_shift: f64,
    pub sine_power: f64,
}

impl Default for ApodizationConfig {
    fn default() -> Self {
        Self {
            window: WindowType::Exponential,
            lb_hz: 0.5,
            gb_frac: 0.15,
            sine_shift: 0.5,
            sine_power: 2.0,
        }
    }
}

impl ApodizationConfig {
    /// Construct a Bruker TopSpin shifted sine-bell (`SINE` for `power = 1.0`,
    /// `QSINE` for `power = 2.0`) configuration, mapping `ssb >= 2` to
    /// `sine_shift = 1 / ssb` and `ssb < 2` to `sine_shift = 0`.
    pub fn from_topspin_ssb(ssb: f64, power: f64) -> Self {
        let sine_shift = if ssb.is_finite() && ssb >= 2.0 {
            (1.0 / ssb).clamp(0.0, 0.99)
        } else {
            0.0
        };
        let sine_power = if power.is_finite() {
            power.clamp(0.5, 4.0)
        } else {
            1.0
        };
        Self {
            window: WindowType::SineBell,
            sine_shift,
            sine_power,
            ..Self::default()
        }
    }
}

/// Compute the time-domain apodization envelope of length `n` with dwell time `dt`.
pub fn compute_apodization_envelope(n: usize, dt: f64, cfg: &ApodizationConfig) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let aq = ((n.saturating_sub(1)) as f64 * dt).max(1e-9);
    let denom = (n.saturating_sub(1)).max(1) as f64;
    let traf_a = if cfg.lb_hz.is_finite() && cfg.lb_hz.abs() > 0.0 {
        (PI * cfg.lb_hz.abs()).min(60.0 / aq)
    } else {
        0.0
    };
    let traf_w0 = 1.0 / (1.0 + (-2.0 * traf_a * aq).exp());

    (0..n)
        .map(|i| {
            let t = i as f64 * dt;
            let frac = if n > 1 { i as f64 / denom } else { 0.0 };
            match cfg.window {
                WindowType::Exponential => (-PI * cfg.lb_hz * t).exp(),
                WindowType::LorentzToGauss => {
                    let t_max = cfg.gb_frac.clamp(0.01, 1.0) * aq;
                    let a = PI * cfg.lb_hz.abs();
                    let b = a / (2.0 * t_max);
                    (a * t - b * t * t).exp()
                }
                WindowType::SineBell => {
                    let s = cfg.sine_shift.clamp(0.0, 0.99);
                    let arg = PI * (s + (1.0 - s) * frac);
                    arg.sin().max(0.0).powf(cfg.sine_power.max(0.5))
                }
                WindowType::Hanning => 0.5 * (1.0 + (PI * frac).cos()),
                WindowType::Hamming => 0.54 + 0.46 * (PI * frac).cos(),
                WindowType::Traficante => {
                    if n < 2 || traf_a == 0.0 {
                        1.0
                    } else {
                        let e = (-traf_a * t).exp();
                        let f = (-traf_a * (aq - t)).exp();
                        (e / (e * e + f * f).max(1e-300)) / traf_w0
                    }
                }
                WindowType::TraficanteSnr => {
                    if n < 2 || traf_a == 0.0 {
                        1.0
                    } else {
                        let arg = (2.0 * traf_a * (2.0 * t - aq)).clamp(-60.0, 60.0);
                        1.0 / (1.0 + arg.exp())
                    }
                }
            }
        })
        .collect()
}

/// Apply a time-domain apodization window to a FID, returning the modified signal
/// and the window envelope values (`Option<Vec<f64>>` stored for overlay plotting).
pub fn apply_apodization(sig: &Signal1D, cfg: &ApodizationConfig) -> (Signal1D, Vec<f64>) {
    let n = sig.len();
    if n == 0 {
        return (sig.clone(), Vec::new());
    }
    if sig.domain != Domain::Time {
        // Time windows applied to a spectrum are meaningless; return the
        // signal with a unit envelope rather than silently distorting it.
        return (sig.clone(), vec![1.0; n]);
    }
    let dt = sig.meta.axis.dwell_time_s();
    let envelope = compute_apodization_envelope(n, dt, cfg);
    let mut out = sig.clone();
    for (c, &w) in out.data.iter_mut().zip(envelope.iter()) {
        *c *= w;
    }
    (out, envelope)
}

/// Savitzky-Golay polynomial smoothing filter (for frequency-domain spectra or FIDs).
pub fn savitzky_golay_smooth(sig: &Signal1D, half_window: usize, poly_order: usize) -> Signal1D {
    let n = sig.len();
    if n < 5 || half_window == 0 {
        return sig.clone();
    }
    let hw = half_window.min((n - 1) / 2);
    let order = poly_order.min(hw * 2).min(5);
    let win = 2 * hw + 1;

    // Edge handling: shift the window to stay inside the data and evaluate
    // the fitted polynomial at the (off-centre) sample position, instead of
    // clamping indices to the edge value (which corrupts the first/last
    // `hw` outputs and breaks polynomial preservation there). Coefficients
    // depend only on the evaluation offset, so cache the 2*hw+1 variants.
    let mut cache: Vec<Option<Vec<f64>>> = vec![None; win];

    let mut out = sig.clone();
    for (i, slot) in out.data.iter_mut().enumerate() {
        let start = i.saturating_sub(hw).min(n - win);
        let eval_offset = i - start;
        if cache[eval_offset].is_none() {
            cache[eval_offset] = Some(compute_sg_coeffs_at(hw, order, eval_offset));
        }
        let coeffs = cache[eval_offset].as_ref().unwrap();
        let mut acc = num_complex::Complex64::new(0.0, 0.0);
        for (k, &c) in coeffs.iter().enumerate() {
            acc += sig.data[start + k] * c;
        }
        *slot = acc;
    }
    if sig.domain == Domain::Frequency {
        out.domain = Domain::Frequency;
    }
    out
}

/// SG weights for evaluating the fitted polynomial at window position
/// `eval_offset` (0..=2*hw) instead of the centre. With basis `x_j = j - hw`
/// and evaluation point `x_e = eval_offset - hw`, the weights are
/// `A (A^T A)^{-1} v` with `v_k = x_e^k` (for `eval_offset == hw`, `v = e_0`).
fn compute_sg_coeffs_at(hw: usize, order: usize, eval_offset: usize) -> Vec<f64> {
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
    let x_e = eval_offset as isize - hw as isize;
    let ata = a.transpose() * &a;
    let qr = ata.qr();
    let mut v = faer::Mat::<f64>::zeros(cols, 1);
    let mut p = 1.0;
    for c in 0..cols {
        v[(c, 0)] = p;
        p *= x_e as f64;
    }
    let sol = qr.solve(&v);
    // c_j = sum_k sol[k] * A[j, k]
    (0..m)
        .map(|r| (0..cols).map(|k| a[(r, k)] * sol[(k, 0)]).sum())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    #[test]
    fn sg_preserves_quadratic_polynomial() {
        let data: Vec<Complex64> = (0..32)
            .map(|i| {
                let x = i as f64;
                Complex64::new(2.0 * x * x - 3.0 * x + 5.0, 0.0)
            })
            .collect();
        let sig = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
        let sm = savitzky_golay_smooth(&sig, 3, 2);
        // Everywhere, including the half-window at both edges: the shifted
        // window re-evaluates the exact least-squares polynomial there.
        for i in 0..32 {
            assert!((sm.data[i].re - sig.data[i].re).abs() < 1e-8, "i={i}");
        }
    }
}
