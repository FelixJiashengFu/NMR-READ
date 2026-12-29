use nmr_core::{Domain, Signal1D, Signal2D};
use num_complex::Complex64;
use rustfft::FftPlanner;

/// Subtract complex DC offset estimated from the trailing fraction (default last 15%) of the FID.
/// No-op for non-Time-domain input (a spectrum tail is not a DC estimate).
pub fn dc_offset_correction(sig: &Signal1D, tail_fraction: f64) -> Signal1D {
    if sig.is_empty() || sig.domain != Domain::Time {
        return sig.clone();
    }
    let frac = tail_fraction.clamp(0.01, 0.5);
    let tail_len = ((sig.len() as f64) * frac).round().max(1.0) as usize;
    let start = sig.len().saturating_sub(tail_len);
    let sum: Complex64 = sig.data[start..].iter().copied().sum();
    let mean = sum / (sig.len() - start) as f64;
    let mut out = sig.clone();
    for v in &mut out.data {
        *v -= mean;
    }
    out
}

// Keep the known pre-padding length for NMRPipe export. Do not replace a
// vendor-provided acquisition length with the current zero-filled grid.
fn remember_td_size(sig: &mut Signal1D) {
    if !sig.meta.vendor_params.contains_key("NMR_READ_TD_SIZE") {
        let len = sig
            .meta
            .vendor_params
            .get("FDF2TDSIZE")
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(sig.len());
        sig.meta
            .vendor_params
            .insert("NMR_READ_TD_SIZE".into(), len.to_string());
    }
}

/// Zero-fill a time-domain 1D signal to `target_len` (or next power of two
/// >= `len * multiplier` if `target_len == 0`).
///
/// An explicit `target_len` in `1..=len` is a no-op (it does not silently
/// expand to a power of two). Frequency-domain input is returned unchanged:
/// padding a spectrum with trailing zeros is not interpolation.
pub fn zero_fill(sig: &Signal1D, target_len: usize, multiplier: usize) -> Signal1D {
    if sig.domain != Domain::Time {
        return sig.clone();
    }
    if sig.is_empty() && target_len == 0 {
        return sig.clone();
    }
    if target_len > 0 && target_len <= sig.len() {
        return sig.clone();
    }
    let desired = if target_len > sig.len() {
        target_len
    } else {
        (sig.len() * multiplier.max(1)).next_power_of_two()
    };
    let mut out = sig.clone();
    if desired > out.data.len() {
        remember_td_size(&mut out);
        out.data.resize(desired, Complex64::new(0.0, 0.0));
    }
    out
}

/// Forward 1D NMR Fourier transform (Time -> Frequency), with optional half-dwell first-point
/// scaling (`fid[0] *= 0.5`) and standard downfield-left-to-upfield-right spectral ordering.
///
/// Output bin `i` of `n` sits at `(floor(n/2) - i) * SW/n` Hz relative to the
/// carrier (see `AxisMeta::hz_at`); this ordering is exact for both even and
/// odd `n`. Already-frequency input is returned unchanged (use [`ifft_1d`]
/// to invert), so chaining Fft1D nodes cannot double-transform.
pub fn fft_1d(sig: &Signal1D, half_first_point: bool) -> Signal1D {
    let n = sig.len();
    if n == 0 || sig.domain != Domain::Time {
        return sig.clone();
    }
    let mut buf = sig.data.clone();
    // Half-first-point scaling needs a second sample to model the half-dwell
    // offset; for n == 1 the transform is the identity and must not halve it.
    if half_first_point && n > 1 {
        buf[0] *= 0.5;
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buf);

    let norm = 1.0 / (n as f64).sqrt();
    let half = n / 2;
    let mut ordered = vec![Complex64::new(0.0, 0.0); n];
    for (i, slot) in ordered.iter_mut().enumerate() {
        // Map index 0 -> +SW/2 (downfield left), half -> 0 Hz (carrier), n-1 -> -SW/2 (upfield right)
        let k = (half + n - i) % n;
        *slot = buf[k] * norm;
    }

    let mut out = sig.clone();
    remember_td_size(&mut out);
    out.data = ordered;
    out.domain = Domain::Frequency;
    out
}

/// Inverse 1D NMR Fourier transform (Frequency -> Time), inverting [`fft_1d`]
/// (without the optional half-first-point scaling, which is not invertible).
/// Already-time-domain input is returned unchanged.
pub fn ifft_1d(sig: &Signal1D) -> Signal1D {
    let n = sig.len();
    if n == 0 || sig.domain != Domain::Frequency {
        return sig.clone();
    }
    let half = n / 2;
    let mut buf = vec![Complex64::new(0.0, 0.0); n];
    for (k, slot) in buf.iter_mut().enumerate() {
        let i = (half + n - k) % n;
        *slot = sig.data[i];
    }

    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(n);
    ifft.process(&mut buf);

    let norm = 1.0 / (n as f64).sqrt();
    for v in &mut buf {
        *v *= norm;
    }

    let mut out = sig.clone();
    out.data = buf;
    out.domain = Domain::Time;
    out
}

/// Perform 2D NMR FFT along direct F2 (rows) and optionally indirect F1 (columns).
///
/// Each axis is transformed only if it is still in the time domain, with the
/// half-first-point scaling applied once per transformed axis. Partially
/// transformed input (e.g. F2 already frequency) therefore completes the
/// remaining axis instead of re-transforming — and re-halving — the done
/// axis, and a fully transformed input is returned unchanged. Transforming
/// F2-then-F1 in two calls matches one full call. A single-bin axis
/// (`cols == 1` or `rows == 1`) transforms as the identity — no spurious
/// first-point halving — and is marked Frequency.
pub fn fft_2d(sig: &Signal2D, transform_f1: bool) -> Signal2D {
    let rows = sig.rows;
    let cols = sig.cols;
    if rows == 0 || cols == 0 {
        return sig.clone();
    }

    let mut out = sig.clone();
    let mut planner = FftPlanner::<f64>::new();

    if sig.f2_domain == Domain::Time {
        let fft_row = planner.plan_fft_forward(cols);
        let norm_c = 1.0 / (cols as f64).sqrt();
        let half_c = cols / 2;
        let mut scratch = vec![Complex64::new(0.0, 0.0); cols];
        for r in 0..rows {
            let row = out.row_mut(r);
            scratch.copy_from_slice(row);
            if cols > 1 {
                scratch[0] *= 0.5;
            }
            fft_row.process(&mut scratch);
            for (i, slot) in row.iter_mut().enumerate() {
                let k = (half_c + cols - i) % cols;
                *slot = scratch[k] * norm_c;
            }
        }
        out.f2_domain = Domain::Frequency;
    }

    if transform_f1 && sig.f1_domain == Domain::Time {
        let fft_col = planner.plan_fft_forward(rows);
        let norm_r = 1.0 / (rows as f64).sqrt();
        let half_r = rows / 2;
        let mut col_buf = vec![Complex64::new(0.0, 0.0); rows];
        for c in 0..cols {
            for r in 0..rows {
                col_buf[r] = out.data[r * cols + c];
            }
            if rows > 1 {
                col_buf[0] *= 0.5;
            }
            fft_col.process(&mut col_buf);
            for r in 0..rows {
                let k = (half_r + rows - r) % rows;
                out.data[r * cols + c] = col_buf[k] * norm_r;
            }
        }
        out.f1_domain = Domain::Frequency;
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;

    #[test]
    fn fft_ifft_roundtrip_exact() {
        let data: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new((i as f64 * 0.2).cos(), (i as f64 * 0.3).sin()))
            .collect();
        let sig = Signal1D::new(data.clone(), Domain::Time, AcquisitionParams::default());
        let spec = fft_1d(&sig, false);
        assert_eq!(spec.domain, Domain::Frequency);
        let rec = ifft_1d(&spec);
        assert_eq!(rec.domain, Domain::Time);
        for (a, b) in data.iter().zip(rec.data.iter()) {
            assert!((*a - *b).norm() < 1e-11);
        }
    }

    #[test]
    fn odd_grid_roundtrip_and_double_transform_is_noop() {
        for n in [1usize, 5, 63, 255] {
            let data: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new((i as f64 * 0.37).cos(), (i as f64 * 0.11).sin()))
                .collect();
            let sig = Signal1D::new(data.clone(), Domain::Time, AcquisitionParams::default());
            let spec = fft_1d(&sig, false);
            let spec2 = fft_1d(&spec, true); // already frequency: unchanged
            assert_eq!(spec.data, spec2.data);
            let rec = ifft_1d(&spec);
            let rec2 = ifft_1d(&sig); // already time: unchanged
            assert_eq!(rec2.data, sig.data);
            for (a, b) in data.iter().zip(rec.data.iter()) {
                assert!((*a - *b).norm() < 1e-11, "n={n}");
            }
        }
    }

    #[test]
    fn analytic_tone_lands_on_axis_prediction_even_and_odd() {
        // Tone at f0 Hz rel. carrier; SW = 5000 Hz, sf = 500 MHz, carrier 5 ppm.
        // Peak bin must satisfy axis.hz_at(bin) ~= f0 (within a bin), and for
        // bin-centred tones exactly.
        let sw_hz = 5000.0;
        for (n, f0) in [
            (256usize, 1000.0f64),
            (255, 1000.0),
            (255, -2000.0),
            (256, 0.0),
        ] {
            let dt = 1.0 / sw_hz;
            let mut meta = AcquisitionParams::default();
            meta.axis.spectral_width_hz = sw_hz;
            meta.axis.spectrometer_freq_mhz = 500.0;
            meta.axis.carrier_ppm = 5.0;
            meta.axis.offset_ppm = None;
            let data: Vec<Complex64> = (0..n)
                .map(|i| {
                    let t = i as f64 * dt;
                    Complex64::from_polar((-2.0 * t).exp(), std::f64::consts::TAU * f0 * t)
                })
                .collect();
            let sig = Signal1D::new(data, Domain::Time, meta);
            let spec = fft_1d(&sig, false);
            let axis = &sig.meta.axis;
            let (bin, _) = spec
                .data
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.norm().total_cmp(&b.1.norm()))
                .unwrap();
            let hz = axis.index_to_hz(bin, n);
            let tol = axis.bin_width_hz(n);
            assert!((hz - f0).abs() < tol, "n={n} f0={f0} bin={bin} hz={hz}");
            // ppm and Hz views must agree.
            assert!((axis.index_to_ppm(bin, n) - (5.0 + hz / 500.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn fft2d_partial_then_complete_matches_full_and_is_idempotent() {
        use nmr_core::Signal2D;
        let (rows, cols) = (63usize, 65usize); // odd x odd
        let data: Vec<Complex64> = (0..rows * cols)
            .map(|i| {
                let r = (i / cols) as f64;
                let c = (i % cols) as f64;
                Complex64::new((r * 0.2 + c * 0.31).cos(), (r * 0.11 - c * 0.17).sin())
            })
            .collect();
        let sig = Signal2D::new(
            rows,
            cols,
            data,
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        let full = fft_2d(&sig, true);
        assert_eq!(full.f1_domain, Domain::Frequency);
        assert_eq!(full.f2_domain, Domain::Frequency);
        // Idempotent: second full call changes nothing.
        let again = fft_2d(&full, true);
        assert_eq!(again.data, full.data);
        // Partial (F2 only) then complete (F1 only) == full.
        let f2only = fft_2d(&sig, false);
        assert_eq!(f2only.f2_domain, Domain::Frequency);
        assert_eq!(f2only.f1_domain, Domain::Time);
        let completed = fft_2d(&f2only, true);
        assert_eq!(completed.f1_domain, Domain::Frequency);
        for (a, b) in completed.data.iter().zip(full.data.iter()) {
            assert!((*a - *b).norm() < 1e-12);
        }
    }

    #[test]
    fn single_bin_axes_are_identity_without_first_point_halving() {
        use nmr_core::Signal2D;
        // 1x1: both axes are identities; the sole sample must not be halved.
        let one = Signal2D::new(
            1,
            1,
            vec![Complex64::new(2.0, 1.0)],
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        let out = fft_2d(&one, true);
        assert_eq!(out.data, one.data);
        assert_eq!(out.f1_domain, Domain::Frequency);
        assert_eq!(out.f2_domain, Domain::Frequency);
        // 1D n=1 with half-first-point requested: still the identity.
        let sig1 = Signal1D::new(
            vec![Complex64::new(2.0, 1.0)],
            Domain::Time,
            AcquisitionParams::default(),
        );
        assert_eq!(fft_1d(&sig1, true).data, sig1.data);

        // 4x1 with F1 off: F2 is a length-1 identity, data unchanged.
        let col = Signal2D::new(
            4,
            1,
            (0..4)
                .map(|i| Complex64::new(i as f64 + 1.0, 0.5 * i as f64))
                .collect(),
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        let f2only = fft_2d(&col, false);
        assert_eq!(f2only.data, col.data);
        assert_eq!(f2only.f2_domain, Domain::Frequency);
        assert_eq!(f2only.f1_domain, Domain::Time);
        // Completing F1 on a 1-row signal adds nothing beyond the F2 result.
        let row = Signal2D::new(
            1,
            4,
            (0..4)
                .map(|i| Complex64::new(i as f64 + 1.0, -0.25 * i as f64))
                .collect(),
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        assert_eq!(fft_2d(&row, true).data, fft_2d(&row, false).data);
        assert_eq!(fft_2d(&row, true).f1_domain, Domain::Frequency);
    }

    #[test]
    fn zero_fill_and_dc_guards() {
        let mut meta = AcquisitionParams::default();
        meta.axis.spectral_width_hz = 5000.0;
        let sig = Signal1D::new(
            vec![Complex64::new(1.0, 0.5); 64],
            Domain::Time,
            meta.clone(),
        );
        // Explicit target <= len: no-op (previously expanded to pow2).
        assert_eq!(zero_fill(&sig, 32, 4).len(), 64);
        assert_eq!(zero_fill(&sig, 64, 4).len(), 64);
        assert_eq!(zero_fill(&sig, 100, 1).len(), 100);
        assert_eq!(zero_fill(&sig, 0, 2).len(), 128);
        // Frequency-domain input untouched.
        let spec = fft_1d(&sig, false);
        assert_eq!(zero_fill(&spec, 0, 4).data, spec.data);
        assert_eq!(dc_offset_correction(&spec, 0.15).data, spec.data);
    }
}
