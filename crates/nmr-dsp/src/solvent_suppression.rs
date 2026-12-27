//! Time-domain and frequency-domain NMR solvent suppression:
//! - Time-domain low-frequency convolution difference (Marion, Ikura & Bax, *J. Magn. Reson.*
//!   **1989**, *84*, 425–430; `nmrglue.proc_bl.sol_*`) with phase-agnostic symmetric mirror edges
//!   and arbitrary off-resonance demodulation.
//! - Frequency-domain Whittaker gap-fill baseline bridging.
//! - Hankel-Lanczos / SVD state-space pole removal (`HLSVD`, Pijnappel et al., *J. Magn. Reson.*
//!   **1992**, *97*, 122–134) in pure Rust via `faer`.

use crate::advanced_filters::solve_whittaker_d2;
use faer::c64;
use faer::linalg::solvers::SolveLstsq;
use nmr_core::{Domain, Signal1D};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Low-pass convolution kernel shape for Marion-Ikura-Bax time-domain solvent suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SolventKernel {
    Boxcar,
    #[default]
    Sine,
    Sine2,
    Gaussian,
}

/// Solvent suppression strategy and parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SolventSuppressMethod {
    /// Time-domain low-frequency convolution difference (Marion-Ikura-Bax 1989).
    TimeDomain {
        kernel: SolventKernel,
        /// Kernel half-width `w` in FID samples (`L = 2w + 1`, typically `16..=64`).
        half_width: usize,
        /// Solvent frequency offset relative to carrier in Hz (`0.0` for on-resonance water).
        offset_hz: f64,
    },
    /// Frequency-domain selective band masking bridged by a Whittaker smoother (`D_2`).
    WhittakerGap {
        center_ppm: f64,
        half_width_ppm: f64,
        lambda: f64,
    },
    /// Time-domain Hankel SVD state-space pole subtraction (Pijnappel et al. 1992).
    Hlsvd {
        /// Number of complex exponential components retained in the Hankel subspace (`10..=30`).
        rank: usize,
        /// Lower frequency bound of solvent band in Hz (relative to carrier).
        freq_low_hz: f64,
        /// Upper frequency bound of solvent band in Hz (relative to carrier).
        freq_high_hz: f64,
        /// Number of leading FID points used to form the Hankel matrix (typically `128..=384`).
        hankel_len: usize,
    },
}

impl Default for SolventSuppressMethod {
    fn default() -> Self {
        Self::TimeDomain {
            kernel: SolventKernel::Sine,
            half_width: 32,
            offset_hz: 0.0,
        }
    }
}

fn build_kernel(kind: SolventKernel, w: usize) -> Vec<f64> {
    let len = 2 * w + 1;
    let mut g = Vec::with_capacity(len);
    let sigma = (w as f64 / 2.5).max(1.0);
    for m in 0..len {
        let d = m as f64 - w as f64;
        let v = match kind {
            SolventKernel::Boxcar => 1.0,
            SolventKernel::Sine => (PI * d / (2.0 * w as f64 + 2.0)).cos().max(0.0),
            SolventKernel::Sine2 => (PI * d / (2.0 * w as f64 + 2.0)).cos().max(0.0).powi(2),
            SolventKernel::Gaussian => (-0.5 * (d / sigma).powi(2)).exp(),
        };
        g.push(v);
    }
    let sum: f64 = g.iter().sum::<f64>().max(1e-18);
    for v in &mut g {
        *v /= sum;
    }
    g
}

fn suppress_time_domain(
    sig: &Signal1D,
    kernel: SolventKernel,
    half_width: usize,
    offset_hz: f64,
) -> Result<Signal1D, String> {
    if sig.domain != Domain::Time {
        return Err("TimeDomain solvent suppression requires a time-domain FID".into());
    }
    if !offset_hz.is_finite() {
        return Err("TimeDomain solvent suppression: offset_hz must be finite".into());
    }
    let n = sig.len();
    if n < 4 || half_width == 0 {
        return Ok(sig.clone());
    }
    let w = half_width.min(n - 1);
    let g = build_kernel(kernel, w);
    let dt = sig.meta.axis.dwell_time_s();

    // Demodulate solvent to 0 Hz if off-resonance
    let work: Vec<Complex64> = if offset_hz.abs() > 1e-12 {
        (0..n)
            .map(|i| sig.data[i] * Complex64::from_polar(1.0, -TAU * offset_hz * (i as f64) * dt))
            .collect()
    } else {
        sig.data.clone()
    };

    // Phase-agnostic symmetric mirror reflection at t=0 and t=N-1 preserves solvent phase
    // across boundaries so t=0 never suffers 50% leakage.
    let sample_at = |idx: isize| -> Complex64 {
        let mut j = idx;
        let last = (n - 1) as isize;
        while j < 0 || j > last {
            if j < 0 {
                j = -j;
            }
            if j > last {
                j = 2 * last - j;
            }
        }
        work[j as usize]
    };

    let mut out_data = Vec::with_capacity(n);
    for (i, &w_i) in work.iter().enumerate() {
        let mut smooth = Complex64::new(0.0, 0.0);
        for (k, &gk) in g.iter().enumerate() {
            let offset = k as isize - w as isize;
            smooth += sample_at(i as isize - offset) * gk;
        }
        let mut sup = w_i - smooth;
        if offset_hz.abs() > 1e-12 {
            sup *= Complex64::from_polar(1.0, TAU * offset_hz * (i as f64) * dt);
        }
        out_data.push(sup);
    }

    let mut out = sig.clone();
    out.data = out_data;
    Ok(out)
}

fn suppress_whittaker_gap(
    sig: &Signal1D,
    center_ppm: f64,
    half_width_ppm: f64,
    lambda: f64,
) -> Result<Signal1D, String> {
    if sig.domain != Domain::Frequency {
        return Err("WhittakerGap solvent suppression requires a frequency-domain spectrum".into());
    }
    if !center_ppm.is_finite()
        || !half_width_ppm.is_finite()
        || half_width_ppm <= 0.0
        || !lambda.is_finite()
        || lambda <= 0.0
    {
        return Err("WhittakerGap: invalid center_ppm, half_width_ppm, or lambda".into());
    }
    let n = sig.len();
    if n < 8 {
        return Ok(sig.clone());
    }
    let ppms = sig.x_axis_ppm();
    let bin_ppm = sig.meta.axis.bin_width_ppm(n).abs().max(1e-9);
    let ramp = 5.0 * bin_ppm;

    let mut w = vec![1.0_f64; n];
    for (i, &p) in ppms.iter().enumerate() {
        let dist = (p - center_ppm).abs();
        if dist <= half_width_ppm {
            w[i] = 0.0;
        } else if dist < half_width_ppm + ramp {
            let frac = (dist - half_width_ppm) / ramp;
            w[i] = 0.5 * (1.0 - (PI * frac).cos());
        }
    }
    if w.iter().all(|&wi| wi <= 1e-9) {
        return Err("WhittakerGap: masked band covers entire spectrum".into());
    }

    let lam = lambda.clamp(1.0, 1e12);
    let re: Vec<f64> = sig.data.iter().map(|c| c.re).collect();
    let im: Vec<f64> = sig.data.iter().map(|c| c.im).collect();
    let z_re = solve_whittaker_d2(&w, &re, lam);
    let z_im = solve_whittaker_d2(&w, &im, lam);

    let mut out = sig.clone();
    for i in 0..n {
        let blend = w[i];
        out.data[i] = Complex64::new(
            blend * re[i] + (1.0 - blend) * z_re[i],
            blend * im[i] + (1.0 - blend) * z_im[i],
        );
    }
    Ok(out)
}

fn suppress_hlsvd(
    sig: &Signal1D,
    rank: usize,
    freq_low_hz: f64,
    freq_high_hz: f64,
    hankel_len: usize,
) -> Result<Signal1D, String> {
    if sig.domain != Domain::Time {
        return Err("Hlsvd solvent suppression requires a time-domain FID".into());
    }
    if !freq_low_hz.is_finite() || !freq_high_hz.is_finite() {
        return Err("Hlsvd: frequency bounds must be finite".into());
    }
    let n = sig.len();
    let m = hankel_len.clamp(16, n);
    if n < 16 {
        return Err("Hlsvd requires at least 16 FID samples".into());
    }
    let rows = m / 2;
    let cols = m - rows + 1;
    let r_eff = rank.clamp(1, rows.min(cols).saturating_sub(1).max(1));

    let mut h = faer::Mat::<c64>::zeros(rows, cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = sig.data[r + c];
            h[(r, c)] = c64::new(v.re, v.im);
        }
    }
    let svd = h
        .thin_svd()
        .map_err(|_| "Hlsvd: Hankel thin_svd failed".to_string())?;
    let u = svd.U();

    // Kung's state-space shift-invariance: U_top * Z ≈ U_bot
    let mut u_top = faer::Mat::<c64>::zeros(rows - 1, r_eff);
    let mut u_bot = faer::Mat::<c64>::zeros(rows - 1, r_eff);
    for r in 0..(rows - 1) {
        for c in 0..r_eff {
            u_top[(r, c)] = u[(r, c)];
            u_bot[(r, c)] = u[(r + 1, c)];
        }
    }
    let z_mat = u_top.qr().solve_lstsq(&u_bot);
    let eigs = z_mat
        .eigenvalues()
        .map_err(|_| "Hlsvd: state-space eigenvalue decomposition failed".to_string())?;

    let mut poles: Vec<Complex64> = Vec::with_capacity(r_eff);
    for z in eigs {
        let mut p = Complex64::new(z.re, z.im);
        let r = p.norm();
        if r.is_finite() && r > 1e-6 {
            if r > 1.0 {
                p = Complex64::new(1.0, 0.0) / p.conj();
            }
            poles.push(p);
        }
    }
    if poles.is_empty() {
        return Ok(sig.clone());
    }

    // Joint Vandermonde least-squares for all pole complex amplitudes on leading `m` samples
    let k_poles = poles.len();
    let mut vand = faer::Mat::<c64>::zeros(m, k_poles);
    let mut rhs = faer::Mat::<c64>::zeros(m, 1);
    for (col, &pole) in poles.iter().enumerate() {
        let mut pow = Complex64::new(1.0, 0.0);
        for row in 0..m {
            vand[(row, col)] = c64::new(pow.re, pow.im);
            pow *= pole;
        }
    }
    for row in 0..m {
        rhs[(row, 0)] = c64::new(sig.data[row].re, sig.data[row].im);
    }
    let amps = vand.qr().solve_lstsq(&rhs);

    let dt = sig.meta.axis.dwell_time_s();
    let f_lo = freq_low_hz.min(freq_high_hz);
    let f_hi = freq_low_hz.max(freq_high_hz);
    let mut out = sig.clone();

    for (col, &pole) in poles.iter().enumerate() {
        let freq_hz = pole.arg() / (TAU * dt);
        if freq_hz >= f_lo && freq_hz <= f_hi {
            let amp = Complex64::new(amps[(col, 0)].re, amps[(col, 0)].im);
            let mut pow = Complex64::new(1.0, 0.0);
            for slot in &mut out.data {
                *slot -= amp * pow;
                pow *= pole;
            }
        }
    }
    Ok(out)
}

/// Apply solvent suppression to a 1D NMR signal using the chosen time-domain or
/// frequency-domain method.
pub fn suppress_solvent(
    sig: &Signal1D,
    method: &SolventSuppressMethod,
) -> Result<Signal1D, String> {
    if sig.is_empty() {
        return Err("suppress_solvent: input signal is empty".into());
    }
    if sig.data.iter().any(|c| !c.is_finite()) {
        return Err("suppress_solvent: input contains non-finite samples".into());
    }
    match *method {
        SolventSuppressMethod::TimeDomain {
            kernel,
            half_width,
            offset_hz,
        } => suppress_time_domain(sig, kernel, half_width, offset_hz),
        SolventSuppressMethod::WhittakerGap {
            center_ppm,
            half_width_ppm,
            lambda,
        } => suppress_whittaker_gap(sig, center_ppm, half_width_ppm, lambda),
        SolventSuppressMethod::Hlsvd {
            rank,
            freq_low_hz,
            freq_high_hz,
            hankel_len,
        } => suppress_hlsvd(sig, rank, freq_low_hz, freq_high_hz, hankel_len),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::fft_1d;
    use nmr_core::AcquisitionParams;

    fn make_water_plus_analyte_fid(
        water_amp: f64,
        water_hz: f64,
        water_phase_deg: f64,
    ) -> Signal1D {
        let n = 512;
        let sw_hz = 4000.0;
        let dt = 1.0 / sw_hz;
        let phi = water_phase_deg.to_radians();
        let data: Vec<Complex64> = (0..n)
            .map(|i| {
                let t = i as f64 * dt;
                // Huge water signal + narrow analyte peaks at +700 Hz and -900 Hz (amp 1)
                let water =
                    Complex64::from_polar(water_amp * (-4.0 * t).exp(), TAU * water_hz * t + phi);
                let a1 = Complex64::from_polar(1.0 * (-12.0 * t).exp(), TAU * 700.0 * t);
                let a2 = Complex64::from_polar(0.8 * (-15.0 * t).exp(), TAU * (-900.0) * t);
                water + a1 + a2
            })
            .collect();
        let mut meta = AcquisitionParams::default();
        meta.axis.spectral_width_hz = sw_hz;
        meta.axis.spectrometer_freq_mhz = 500.0;
        meta.axis.carrier_ppm = 4.79;
        Signal1D::new(data, Domain::Time, meta)
    }

    fn peak_mag_near_hz(spec: &Signal1D, target_hz: f64, half_band_hz: f64) -> f64 {
        let n = spec.len();
        spec.data
            .iter()
            .enumerate()
            .filter(|&(i, _)| (spec.meta.axis.index_to_hz(i, n) - target_hz).abs() <= half_band_hz)
            .map(|(_, c)| c.norm())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn marion_bax_attenuates_water_over_25db_even_with_arbitrary_phase_and_offset() {
        let fid = make_water_plus_analyte_fid(100.0, 50.0, 73.0);
        let clean_ref = fft_1d(&make_water_plus_analyte_fid(0.0, 50.0, 0.0), true);
        let orig_spec = fft_1d(&fid, true);
        let orig_water = peak_mag_near_hz(&orig_spec, 50.0, 30.0);
        let true_analyte = peak_mag_near_hz(&clean_ref, 700.0, 30.0);

        let sup = suppress_solvent(
            &fid,
            &SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Sine,
                half_width: 32,
                offset_hz: 50.0,
            },
        )
        .unwrap();
        let sup_spec = fft_1d(&sup, true);
        let sup_water = peak_mag_near_hz(&sup_spec, 50.0, 30.0);
        let sup_analyte = peak_mag_near_hz(&sup_spec, 700.0, 30.0);

        let atten_db = 20.0 * (orig_water / sup_water.max(1e-12)).log10();
        assert!(atten_db > 25.0, "Marion-Bax attenuation={atten_db} dB");
        assert!(
            (sup_analyte - true_analyte).abs() / true_analyte < 0.02,
            "analyte distorted: {sup_analyte} vs true {true_analyte}"
        );
    }

    #[test]
    fn hlsvd_attenuates_solvent_over_40db_while_preserving_analyte() {
        let fid = make_water_plus_analyte_fid(100.0, 0.0, 35.0);
        let clean_ref = fft_1d(&make_water_plus_analyte_fid(0.0, 0.0, 0.0), true);
        let orig_spec = fft_1d(&fid, true);
        let orig_water = peak_mag_near_hz(&orig_spec, 0.0, 30.0);
        let true_analyte = peak_mag_near_hz(&clean_ref, 700.0, 30.0);

        let sup = suppress_solvent(
            &fid,
            &SolventSuppressMethod::Hlsvd {
                rank: 6,
                freq_low_hz: -100.0,
                freq_high_hz: 100.0,
                hankel_len: 128,
            },
        )
        .unwrap();
        let sup_spec = fft_1d(&sup, true);
        let sup_water = peak_mag_near_hz(&sup_spec, 0.0, 30.0);
        let sup_analyte = peak_mag_near_hz(&sup_spec, 700.0, 30.0);

        let atten_db = 20.0 * (orig_water / sup_water.max(1e-12)).log10();
        assert!(atten_db > 40.0, "HLSVD attenuation={atten_db} dB");
        assert!(
            (sup_analyte - true_analyte).abs() / true_analyte < 0.01,
            "HLSVD distorted analyte: {sup_analyte} vs true {true_analyte}"
        );
    }

    #[test]
    fn whittaker_gap_suppresses_frequency_domain_water_band() {
        let fid = make_water_plus_analyte_fid(100.0, 0.0, 0.0);
        let spec = fft_1d(&fid, true);
        let orig_water = peak_mag_near_hz(&spec, 0.0, 30.0);
        let orig_analyte = peak_mag_near_hz(&spec, 700.0, 30.0);

        let sup = suppress_solvent(
            &spec,
            &SolventSuppressMethod::WhittakerGap {
                center_ppm: 4.79,
                half_width_ppm: 0.25,
                lambda: 1e4,
            },
        )
        .unwrap();
        let sup_water = peak_mag_near_hz(&sup, 0.0, 30.0);
        let sup_analyte = peak_mag_near_hz(&sup, 700.0, 30.0);

        assert!(sup_water < 0.05 * orig_water);
        assert!((sup_analyte - orig_analyte).abs() / orig_analyte < 0.01);
    }
}
