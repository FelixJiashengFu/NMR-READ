//! Frequency-domain Hilbert transform reconstruction (`ht`) for 1D and 2D NMR spectra.
//!
//! Reconstructs the missing dispersive imaginary channel from real-only spectra
//! (e.g. Bruker `1r`/`2rr`, real-only JCAMP-DX, or CSV imports) so phase correction
//! (`phase_correct` / `phase_correct_4quad`) works without raw time-domain FIDs.
//!
//! Sign convention is matched exactly to [`crate::fft::fft_1d`], which stores
//! spectra downfield-left (`ordered[i] = buf[(half + n - i) % n]`).

use crate::fft::{fft_1d, ifft_1d};
use nmr_core::{Domain, HyperComplex4Quad, Signal1D, Signal2D};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

fn validate_real_slice(data: &[Complex64], label: &str) -> Result<(), String> {
    if data.is_empty() {
        return Err(format!("{label}: input spectrum is empty"));
    }
    if data.iter().any(|c| !c.re.is_finite()) {
        return Err(format!("{label}: input contains non-finite real samples"));
    }
    Ok(())
}

/// Apply causal half-spectrum multiplier `h[m]` in-place (`1` at DC & Nyquist, `2` on positive
/// causal indices, `0` on negative mirror indices).
fn apply_causal_mask(buf: &mut [Complex64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let half = n / 2;
    let pos_end = if n.is_multiple_of(2) { half } else { half + 1 };
    for v in &mut buf[1..pos_end] {
        *v *= 2.0;
    }
    let zero_start = half + 1;
    for v in &mut buf[zero_start..n] {
        *v = Complex64::new(0.0, 0.0);
    }
}

/// Core 1D edge-safe Hilbert transform (`M = 2*n` zero-padded analytic signal) matching
/// `NMR-READ`'s downfield-left frequency ordering (`ordered[i] = sum_m s[m](-1)^m exp(+i 2π i m/n)`).
fn hilbert_real_slice_2x(
    real_in: &[f64],
    fft_fwd: &Arc<dyn Fft<f64>>,
    fft_inv: &Arc<dyn Fft<f64>>,
    buf: &mut [Complex64],
    scratch: &mut [Complex64],
    out: &mut [Complex64],
) {
    let n = real_in.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = Complex64::new(real_in[0], 0.0);
        return;
    }
    let m = 2 * n;
    for i in 0..n {
        buf[i] = Complex64::new(real_in[i], 0.0);
    }
    for v in &mut buf[n..m] {
        *v = Complex64::new(0.0, 0.0);
    }
    fft_fwd.process_with_scratch(&mut buf[..m], scratch);
    apply_causal_mask(&mut buf[..m]);
    fft_inv.process_with_scratch(&mut buf[..m], scratch);
    let inv_m = 1.0 / m as f64;
    for i in 0..n {
        out[i] = buf[i] * inv_m;
    }
}

/// Reconstruct the imaginary channel of a real-only 1D frequency-domain spectrum using
/// the edge-safe `2N` zero-padded Hilbert transform (equivalent to `nmrglue.proc_base.ht(x, N=2*n)`
/// and `NMRPipe HT -zf`).
///
/// Preserves the real channel to machine precision and matches [`crate::fft::fft_1d`]'s exact
/// dispersive sign convention so downstream [`crate::phase::phase_correct`] behaves identically
/// to a complex FFT spectrum.
pub fn hilbert_reconstruct(sig: &Signal1D) -> Result<Signal1D, String> {
    if sig.domain != Domain::Frequency {
        return Err("hilbert_reconstruct requires a frequency-domain spectrum".into());
    }
    validate_real_slice(&sig.data, "hilbert_reconstruct")?;

    let n = sig.len();
    if n == 1 {
        let mut out = sig.clone();
        out.data[0] = Complex64::new(sig.data[0].re, 0.0);
        return Ok(out);
    }

    let m = 2 * n;
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(m);
    let fft_inv = planner.plan_fft_inverse(m);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());

    let real_in: Vec<f64> = sig.data.iter().map(|c| c.re).collect();
    let mut buf = vec![Complex64::new(0.0, 0.0); m];
    let mut scratch = vec![Complex64::new(0.0, 0.0); scratch_len];
    let mut complex_out = vec![Complex64::new(0.0, 0.0); n];

    hilbert_real_slice_2x(
        &real_in,
        &fft_fwd,
        &fft_inv,
        &mut buf,
        &mut scratch,
        &mut complex_out,
    );

    let mut out = sig.clone();
    out.data = complex_out;
    Ok(out)
}

/// Exact `N`-point causal Hilbert reconstruction (`ifft_1d` -> causal time-domain mask -> `fft_1d(_, false)`).
///
/// Recovers the exact complex spectrum (both real and imaginary channels to `< 1e-12`) when the
/// original FID was zero-filled at least `2x` prior to Fourier transformation and had `P1 ∈ {0°, 360°}`.
pub fn hilbert_reconstruct_exact(sig: &Signal1D) -> Result<Signal1D, String> {
    if sig.domain != Domain::Frequency {
        return Err("hilbert_reconstruct_exact requires a frequency-domain spectrum".into());
    }
    validate_real_slice(&sig.data, "hilbert_reconstruct_exact")?;

    let mut real_only = sig.clone();
    for c in &mut real_only.data {
        c.im = 0.0;
    }
    let mut time_sig = ifft_1d(&real_only);
    apply_causal_mask(&mut time_sig.data);
    Ok(fft_1d(&time_sig, false))
}

/// Reconstruct all four hypercomplex frequency-domain quadrants `(RR, RI, IR, II)` from a
/// real-only 2D frequency spectrum (e.g. Bruker `2rr` or Sparky `.ucsf`) by applying the
/// edge-safe 1D Hilbert transform row-wise (F2) and then column-wise (F1).
pub fn hilbert_reconstruct_2d(sig: &Signal2D) -> Result<HyperComplex4Quad, String> {
    if sig.f2_domain != Domain::Frequency || sig.f1_domain != Domain::Frequency {
        return Err("hilbert_reconstruct_2d requires a 2D frequency-domain spectrum".into());
    }
    if sig.rows == 0 || sig.cols == 0 {
        return Err("hilbert_reconstruct_2d: empty 2D matrix".into());
    }
    validate_real_slice(&sig.data, "hilbert_reconstruct_2d")?;

    let (rows, cols) = (sig.rows, sig.cols);
    let mut planner = FftPlanner::<f64>::new();

    // Pass 1: Row-wise (F2) Hilbert transform -> (rr_f2, ri_f2)
    let m2 = (2 * cols).max(2);
    let fwd_f2 = planner.plan_fft_forward(m2);
    let inv_f2 = planner.plan_fft_inverse(m2);
    let scr2_len = fwd_f2
        .get_inplace_scratch_len()
        .max(inv_f2.get_inplace_scratch_len());
    let mut buf2 = vec![Complex64::new(0.0, 0.0); m2];
    let mut scr2 = vec![Complex64::new(0.0, 0.0); scr2_len];
    let mut row_in = vec![0.0_f64; cols];
    let mut row_out = vec![Complex64::new(0.0, 0.0); cols];

    let mut rr_f2 = vec![0.0_f64; rows * cols];
    let mut ri_f2 = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let src = sig.row(r);
        for c in 0..cols {
            row_in[c] = src[c].re;
        }
        hilbert_real_slice_2x(
            &row_in,
            &fwd_f2,
            &inv_f2,
            &mut buf2,
            &mut scr2,
            &mut row_out,
        );
        let base = r * cols;
        for c in 0..cols {
            rr_f2[base + c] = row_out[c].re;
            ri_f2[base + c] = row_out[c].im;
        }
    }

    // Pass 2: Column-wise (F1) Hilbert transform on rr_f2 -> (RR, IR) and ri_f2 -> (RI, II)
    let m1 = (2 * rows).max(2);
    let fwd_f1 = planner.plan_fft_forward(m1);
    let inv_f1 = planner.plan_fft_inverse(m1);
    let scr1_len = fwd_f1
        .get_inplace_scratch_len()
        .max(inv_f1.get_inplace_scratch_len());
    let mut buf1 = vec![Complex64::new(0.0, 0.0); m1];
    let mut scr1 = vec![Complex64::new(0.0, 0.0); scr1_len];
    let mut col_in = vec![0.0_f64; rows];
    let mut col_out = vec![Complex64::new(0.0, 0.0); rows];

    let mut rr_data = vec![Complex64::new(0.0, 0.0); rows * cols];
    let mut ir_data = vec![Complex64::new(0.0, 0.0); rows * cols];
    let mut ri_data = vec![Complex64::new(0.0, 0.0); rows * cols];
    let mut ii_data = vec![Complex64::new(0.0, 0.0); rows * cols];

    for c in 0..cols {
        for r in 0..rows {
            col_in[r] = rr_f2[r * cols + c];
        }
        hilbert_real_slice_2x(
            &col_in,
            &fwd_f1,
            &inv_f1,
            &mut buf1,
            &mut scr1,
            &mut col_out,
        );
        for r in 0..rows {
            rr_data[r * cols + c] = Complex64::new(col_out[r].re, 0.0);
            ir_data[r * cols + c] = Complex64::new(col_out[r].im, 0.0);
        }

        for r in 0..rows {
            col_in[r] = ri_f2[r * cols + c];
        }
        hilbert_real_slice_2x(
            &col_in,
            &fwd_f1,
            &inv_f1,
            &mut buf1,
            &mut scr1,
            &mut col_out,
        );
        for r in 0..rows {
            ri_data[r * cols + c] = Complex64::new(col_out[r].re, 0.0);
            ii_data[r * cols + c] = Complex64::new(col_out[r].im, 0.0);
        }
    }

    let make_plane = |data: Vec<Complex64>| {
        Signal2D::try_new(
            rows,
            cols,
            data,
            Domain::Frequency,
            Domain::Frequency,
            sig.meta.clone(),
        )
    };
    HyperComplex4Quad::try_new(
        make_plane(rr_data)?,
        make_plane(ri_data)?,
        make_plane(ir_data)?,
        make_plane(ii_data)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::{fft_1d, zero_fill};
    use crate::phase::phase_correct;
    use nmr_core::AcquisitionParams;
    use std::f64::consts::TAU;

    fn make_zero_filled_spectrum(phi0_deg: f64) -> Signal1D {
        let n = 128;
        let sw_hz = 2000.0;
        let dt = 1.0 / sw_hz;
        let phi = phi0_deg.to_radians();
        let data: Vec<Complex64> = (0..n)
            .map(|i| {
                let t = i as f64 * dt;
                Complex64::from_polar((-25.0 * t).exp(), TAU * 250.0 * t + phi)
                    + Complex64::from_polar(0.6 * (-30.0 * t).exp(), TAU * (-400.0) * t + phi)
            })
            .collect();
        let mut meta = AcquisitionParams::default();
        meta.axis.spectral_width_hz = sw_hz;
        let fid = Signal1D::new(data, Domain::Time, meta);
        let zf = zero_fill(&fid, 0, 2);
        fft_1d(&zf, true)
    }

    #[test]
    fn hilbert_exact_matches_fft_1d_to_machine_precision() {
        let spec = make_zero_filled_spectrum(0.0);
        let mut real_only = spec.clone();
        for c in &mut real_only.data {
            c.im = 0.0;
        }
        assert!(real_only.is_real_only());

        let rec = hilbert_reconstruct_exact(&real_only).unwrap();
        let max_re_err = spec
            .data
            .iter()
            .zip(rec.data.iter())
            .map(|(a, b)| (a.re - b.re).abs())
            .fold(0.0_f64, f64::max);
        let max_im_err = spec
            .data
            .iter()
            .zip(rec.data.iter())
            .map(|(a, b)| (a.im - b.im).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_re_err < 1e-12, "max_re_err={max_re_err}");
        assert!(max_im_err < 1e-12, "max_im_err={max_im_err}");
    }

    #[test]
    fn hilbert_2x_preserves_real_and_enables_rephasing_real_only_spectrum() {
        let distorted = make_zero_filled_spectrum(47.0);
        let mut real_only = distorted.clone();
        for c in &mut real_only.data {
            c.im = 0.0;
        }

        let rec = hilbert_reconstruct(&real_only).unwrap();
        let max_re_err = real_only
            .data
            .iter()
            .zip(rec.data.iter())
            .map(|(a, b)| (a.re - b.re).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_re_err < 1e-12, "max_re_err={max_re_err}");

        // Applying inverse zero-order phase must restore pure positive absorptive peaks!
        let rephased = phase_correct(&rec, 47.0, 0.0, 0.5);
        let max_re = rephased
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::NEG_INFINITY, f64::max);
        let min_re = rephased
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::INFINITY, f64::min);
        assert!(
            max_re > 0.0 && min_re > -0.05 * max_re,
            "rephasing failed: max_re={max_re}, min_re={min_re}"
        );
    }

    #[test]
    fn hilbert_2d_preserves_rr_and_reconstructs_nontrivial_quadrants() {
        let rows = 32;
        let cols = 32;
        let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let dr = (r as f64 - 12.0) / 2.0;
                let dc = (c as f64 - 20.0) / 2.0;
                let v = 1.0 / ((1.0 + dr * dr) * (1.0 + dc * dc));
                data[r * cols + c] = Complex64::new(v, 0.0);
            }
        }
        let s2d = Signal2D::try_new(
            rows,
            cols,
            data.clone(),
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams::default(),
        )
        .unwrap();
        let hc = hilbert_reconstruct_2d(&s2d).unwrap();
        assert_eq!((hc.rows(), hc.cols()), (rows, cols));

        let max_rr_err = data
            .iter()
            .zip(hc.rr.data.iter())
            .map(|(a, b)| (a.re - b.re).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_rr_err < 1e-12, "max_rr_err={max_rr_err}");

        let ri_energy: f64 = hc.ri.data.iter().map(|c| c.re * c.re).sum();
        let ir_energy: f64 = hc.ir.data.iter().map(|c| c.re * c.re).sum();
        let ii_energy: f64 = hc.ii.data.iter().map(|c| c.re * c.re).sum();
        assert!(ri_energy > 0.1 && ir_energy > 0.1 && ii_energy > 0.05);
    }

    #[test]
    fn hilbert_rejects_time_domain_and_nan() {
        let fid = Signal1D::new(
            vec![Complex64::new(1.0, 0.0); 16],
            Domain::Time,
            AcquisitionParams::default(),
        );
        assert!(hilbert_reconstruct(&fid).is_err());
        assert!(hilbert_reconstruct_exact(&fid).is_err());

        let nan_spec = Signal1D::new(
            vec![Complex64::new(f64::NAN, 0.0); 8],
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(hilbert_reconstruct(&nan_spec).is_err());
    }
}
