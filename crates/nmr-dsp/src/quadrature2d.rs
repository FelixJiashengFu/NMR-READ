//! 2D NMR quadrature detection decoding (`States`, `States-TPPI`, `Echo-Antiecho` / Rance-Kay,
//! `TPPI`, `QSEQ`, `QF`, custom 8-element `f1coef`), row-wise F2 digital filter removal,
//! phase-sensitive 4-quadrant 2D FFT, live 2D phasing without re-FFT, and synthetic 2D generators.

use crate::apodization::{ApodizationConfig, WindowType};
use nmr_core::{
    AcquisitionParams, AxisMeta, Domain, HyperComplex2D, HyperComplex4Quad, NmrFormat,
    QuadratureMode, Signal2D,
};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

/// Configuration for phase-sensitive 2D NMR Fourier processing (`F2` and `F1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fft2DPhaseOptions {
    pub f2_apodization: Option<ApodizationConfig>,
    pub f1_apodization: Option<ApodizationConfig>,
    pub f2_zero_fill_factor: usize,
    pub f1_zero_fill_factor: usize,
    pub half_first_point_f2: bool,
    /// Set `false` for `f1180` half-dwell initial F1 delay (`P0 = -90°, P1 = +180°`).
    pub half_first_point_f1: bool,
    /// Quadrature mode override (`Undefined` falls back to `raw.meta.quadrature_mode`).
    pub quadrature_mode: QuadratureMode,
    /// Optional explicit 8-element `f1coef` override `[c0..c7]`.
    pub custom_f1_coef: Option<[f64; 8]>,
    /// Optional override for `(-1)^k` TPPI sign alternation along indirect increments.
    pub sign_alt_override: Option<bool>,
    /// Negate the indirect imaginary (`sin`) channel prior to F1 FFT (`NMRPipe FT -neg`).
    pub negate_f1_imag: bool,
    /// Remove Bruker/vendor direct-dimension digital filter group delay before F2 FFT.
    pub remove_digital_filter_f2: bool,
}

impl Default for Fft2DPhaseOptions {
    fn default() -> Self {
        Self {
            f2_apodization: None,
            f1_apodization: None,
            f2_zero_fill_factor: 2,
            f1_zero_fill_factor: 2,
            half_first_point_f2: true,
            half_first_point_f1: true,
            quadrature_mode: QuadratureMode::Undefined,
            custom_f1_coef: None,
            sign_alt_override: None,
            negate_f1_imag: false,
            remove_digital_filter_f2: true,
        }
    }
}

/// Unified 8-coefficient hypercomplex linear combiner (`States`, `States-TPPI`, `Echo-Antiecho`,
/// or `Custom([c0..c7])`) mapping interleaved `2*M1` raw rows into `(cos_plane, sin_plane)` of
/// shape `M1 x cols`:
/// `S_cos = scale * sign * ((c0 - i*c1)*S0 + (c2 - i*c3)*S1)`,
/// `S_sin = scale * sign * ((c4 - i*c5)*S0 + (c6 - i*c7)*S1)`.
pub fn combine_hypercomplex_2d(
    raw: &Signal2D,
    mode: QuadratureMode,
    custom_coef: Option<[f64; 8]>,
    sign_alt_override: Option<bool>,
) -> Result<HyperComplex2D, String> {
    if raw.rows < 2 || !raw.rows.is_multiple_of(2) || raw.cols == 0 {
        return Err(format!(
            "combine_hypercomplex_2d requires an even non-zero row count, got {}x{}",
            raw.rows, raw.cols
        ));
    }
    let resolved_mode = if mode != QuadratureMode::Undefined {
        mode
    } else {
        raw.meta.quadrature_mode
    };
    let coefs = custom_coef
        .or(raw.meta.f1_coef)
        .or_else(|| resolved_mode.default_f1_coef())
        .ok_or_else(|| {
            format!(
                "combine_hypercomplex_2d: mode {:?} is not a paired hypercomplex mode",
                resolved_mode
            )
        })?;
    if coefs.iter().any(|v| !v.is_finite()) {
        return Err("combine_hypercomplex_2d: non-finite f1coef entry".into());
    }

    let sign_alt = sign_alt_override.unwrap_or_else(|| resolved_mode.uses_tppi_sign_alt());
    let scale = if resolved_mode == QuadratureMode::EchoAntiecho
        && custom_coef.is_none()
        && raw.meta.f1_coef.is_none()
    {
        0.5
    } else {
        1.0
    };

    let w00 = Complex64::new(coefs[0], -coefs[1]);
    let w01 = Complex64::new(coefs[2], -coefs[3]);
    let w10 = Complex64::new(coefs[4], -coefs[5]);
    let w11 = Complex64::new(coefs[6], -coefs[7]);

    let m1 = raw.rows / 2;
    let cols = raw.cols;
    let mut cos_data = vec![Complex64::new(0.0, 0.0); m1 * cols];
    let mut sin_data = vec![Complex64::new(0.0, 0.0); m1 * cols];

    for k in 0..m1 {
        let sign = if sign_alt && (k % 2 == 1) { -1.0 } else { 1.0 };
        let factor = sign * scale;
        let r0 = raw.row(2 * k);
        let r1 = raw.row(2 * k + 1);
        let dst = k * cols;
        for c in 0..cols {
            cos_data[dst + c] = (w00 * r0[c] + w01 * r1[c]) * factor;
            sin_data[dst + c] = (w10 * r0[c] + w11 * r1[c]) * factor;
        }
    }

    let make_plane = |data: Vec<Complex64>| -> Result<Signal2D, String> {
        let mut s = Signal2D::try_new(
            m1,
            cols,
            data,
            raw.f2_domain,
            raw.f1_domain,
            raw.meta.clone(),
        )?;
        s.digital_filter_removed = raw.digital_filter_removed;
        Ok(s)
    };
    HyperComplex2D::try_new(make_plane(cos_data)?, make_plane(sin_data)?)
}

/// Remove Bruker/vendor direct-dimension (`F2`) digital filter group delay row-wise from a 2D FID.
pub fn remove_digital_filter_2d(sig: &Signal2D) -> Result<Signal2D, String> {
    if sig.rows == 0 || sig.cols == 0 || sig.f2_domain != Domain::Time || sig.digital_filter_removed
    {
        return Ok(sig.clone());
    }
    let delay = sig.meta.group_delay.unwrap_or(0.0);
    if !delay.is_finite() || delay <= 0.0 {
        let mut out = sig.clone();
        out.digital_filter_removed = true;
        out.meta.group_delay = None;
        return Ok(out);
    }

    let n = sig.cols;
    let drop_tail = (delay.ceil() as usize).min(n.saturating_sub(1));
    let keep = n - drop_tail;
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n);
    let fft_inv = planner.plan_fft_inverse(n);
    let scr_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());
    let mut buf = vec![Complex64::new(0.0, 0.0); n];
    let mut scratch = vec![Complex64::new(0.0, 0.0); scr_len];

    let half = n / 2;
    let inv_n = 1.0 / n as f64;
    let phase_rot: Vec<Complex64> = (0..n)
        .map(|k| {
            let k_signed = if k <= half {
                k as f64
            } else {
                (k as isize - n as isize) as f64
            };
            Complex64::from_polar(1.0, TAU * k_signed * delay / n as f64)
        })
        .collect();

    let mut out_data = Vec::with_capacity(sig.rows * keep);
    for r in 0..sig.rows {
        buf.copy_from_slice(sig.row(r));
        fft_fwd.process_with_scratch(&mut buf, &mut scratch);
        for k in 0..n {
            buf[k] *= phase_rot[k];
        }
        fft_inv.process_with_scratch(&mut buf, &mut scratch);
        for &v in buf.iter().take(keep) {
            out_data.push(v * inv_n);
        }
    }

    let mut meta = sig.meta.clone();
    meta.group_delay = None;
    let mut out = Signal2D::try_new(sig.rows, keep, out_data, Domain::Time, sig.f1_domain, meta)?;
    out.digital_filter_removed = true;
    Ok(out)
}

fn apod_envelope(n: usize, dt: f64, cfg: &ApodizationConfig) -> Vec<f64> {
    let aq = ((n.saturating_sub(1)) as f64 * dt).max(1e-9);
    let denom = (n.saturating_sub(1)).max(1) as f64;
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
                    (PI * (s + (1.0 - s) * frac))
                        .sin()
                        .max(0.0)
                        .powf(cfg.sine_power.max(0.5))
                }
                WindowType::Hanning => 0.5 * (1.0 + (PI * frac).cos()),
                WindowType::Hamming => 0.54 + 0.46 * (PI * frac).cos(),
            }
        })
        .collect()
}

struct Fft1DWorkspace {
    n_out: usize,
    fft: Arc<dyn Fft<f64>>,
    buf: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl Fft1DWorkspace {
    fn new(n_out: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n_out);
        let scratch_len = fft.get_inplace_scratch_len();
        Self {
            n_out,
            fft,
            buf: vec![Complex64::new(0.0, 0.0); n_out],
            scratch: vec![Complex64::new(0.0, 0.0); scratch_len],
        }
    }

    fn transform(
        &mut self,
        src: &[Complex64],
        env: Option<&[f64]>,
        half_first: bool,
        dst: &mut [Complex64],
    ) {
        let n_out = self.n_out;
        self.buf[..n_out].fill(Complex64::new(0.0, 0.0));
        let n_in = src.len().min(n_out);
        match env {
            Some(w) => {
                for i in 0..n_in {
                    self.buf[i] = src[i] * w[i];
                }
            }
            None => self.buf[..n_in].copy_from_slice(&src[..n_in]),
        }
        if half_first && n_out > 1 {
            self.buf[0] *= 0.5;
        }
        self.fft
            .process_with_scratch(&mut self.buf[..n_out], &mut self.scratch);
        let norm = 1.0 / (n_out as f64).sqrt();
        let half = n_out / 2;
        for (i, slot) in dst.iter_mut().take(n_out).enumerate() {
            let k = (half + n_out - i) % n_out;
            *slot = self.buf[k] * norm;
        }
    }
}

fn process_f2_rows(plane: &Signal2D, opts: &Fft2DPhaseOptions) -> Result<Signal2D, String> {
    if plane.f2_domain == Domain::Frequency {
        return Ok(plane.clone());
    }
    let rows = plane.rows;
    let cols = plane.cols;
    let n2 = if opts.f2_zero_fill_factor <= 1 {
        cols
    } else {
        (cols * opts.f2_zero_fill_factor).next_power_of_two()
    };
    let env = opts
        .f2_apodization
        .as_ref()
        .map(|cfg| apod_envelope(cols, plane.meta.axis.dwell_time_s(), cfg));
    let mut ws = Fft1DWorkspace::new(n2);
    let mut row_out = vec![Complex64::new(0.0, 0.0); n2];
    let mut out_data = vec![Complex64::new(0.0, 0.0); rows * n2];

    for r in 0..rows {
        ws.transform(
            plane.row(r),
            env.as_deref(),
            opts.half_first_point_f2,
            &mut row_out,
        );
        out_data[r * n2..(r + 1) * n2].copy_from_slice(&row_out);
    }

    let mut out = Signal2D::try_new(
        rows,
        n2,
        out_data,
        Domain::Frequency,
        plane.f1_domain,
        plane.meta.clone(),
    )?;
    out.digital_filter_removed = plane.digital_filter_removed;
    Ok(out)
}

fn finish_paired_f1_4quad(
    cos_f2: &Signal2D,
    sin_f2: &Signal2D,
    opts: &Fft2DPhaseOptions,
) -> Result<HyperComplex4Quad, String> {
    let m1 = cos_f2.rows;
    let n2 = cos_f2.cols;
    let n1 = if cos_f2.f1_domain == Domain::Frequency || opts.f1_zero_fill_factor <= 1 {
        m1
    } else {
        (m1 * opts.f1_zero_fill_factor).next_power_of_two()
    };
    let dt1 = cos_f2
        .meta
        .indirect_axis
        .as_ref()
        .map_or(cos_f2.meta.axis.dwell_time_s(), AxisMeta::dwell_time_s);
    let env = opts
        .f1_apodization
        .as_ref()
        .map(|cfg| apod_envelope(m1, dt1, cfg));
    let neg = if opts.negate_f1_imag { -1.0 } else { 1.0 };

    let mut ws = Fft1DWorkspace::new(n1);
    let mut col_in = vec![Complex64::new(0.0, 0.0); m1];
    let mut col_out = vec![Complex64::new(0.0, 0.0); n1];

    let mut rr = vec![Complex64::new(0.0, 0.0); n1 * n2];
    let mut ri = vec![Complex64::new(0.0, 0.0); n1 * n2];
    let mut ir = vec![Complex64::new(0.0, 0.0); n1 * n2];
    let mut ii = vec![Complex64::new(0.0, 0.0); n1 * n2];

    for c in 0..n2 {
        for k in 0..m1 {
            col_in[k] =
                Complex64::new(cos_f2.data[k * n2 + c].re, neg * sin_f2.data[k * n2 + c].re);
        }
        if cos_f2.f1_domain == Domain::Time {
            ws.transform(
                &col_in,
                env.as_deref(),
                opts.half_first_point_f1,
                &mut col_out,
            );
        } else {
            col_out[..m1].copy_from_slice(&col_in);
        }
        for r in 0..n1 {
            rr[r * n2 + c] = Complex64::new(col_out[r].re, 0.0);
            ir[r * n2 + c] = Complex64::new(col_out[r].im, 0.0);
        }

        for k in 0..m1 {
            col_in[k] =
                Complex64::new(cos_f2.data[k * n2 + c].im, neg * sin_f2.data[k * n2 + c].im);
        }
        if cos_f2.f1_domain == Domain::Time {
            ws.transform(
                &col_in,
                env.as_deref(),
                opts.half_first_point_f1,
                &mut col_out,
            );
        } else {
            col_out[..m1].copy_from_slice(&col_in);
        }
        for r in 0..n1 {
            ri[r * n2 + c] = Complex64::new(col_out[r].re, 0.0);
            ii[r * n2 + c] = Complex64::new(col_out[r].im, 0.0);
        }
    }

    let make = |d: Vec<Complex64>| {
        Signal2D::try_new(
            n1,
            n2,
            d,
            Domain::Frequency,
            Domain::Frequency,
            cos_f2.meta.clone(),
        )
    };
    HyperComplex4Quad::try_new(make(rr)?, make(ri)?, make(ir)?, make(ii)?)
}

fn finish_real_tppi_or_qseq_f1(
    f2_plane: &Signal2D,
    is_qseq: bool,
    opts: &Fft2DPhaseOptions,
) -> Result<HyperComplex4Quad, String> {
    let m1 = f2_plane.rows;
    let n2 = f2_plane.cols;
    let n_fft = (m1 * opts.f1_zero_fill_factor.max(1))
        .next_power_of_two()
        .max(2);
    let out_rows = n_fft / 2;
    let dt1 = f2_plane
        .meta
        .indirect_axis
        .as_ref()
        .map_or(f2_plane.meta.axis.dwell_time_s(), AxisMeta::dwell_time_s)
        * 0.5;
    let env = opts
        .f1_apodization
        .as_ref()
        .map(|cfg| apod_envelope(m1, dt1, cfg));

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut scratch = vec![Complex64::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let norm = 1.0 / (n_fft as f64).sqrt();

    let mut rr = vec![Complex64::new(0.0, 0.0); out_rows * n2];
    let mut ri = vec![Complex64::new(0.0, 0.0); out_rows * n2];
    let mut ir = vec![Complex64::new(0.0, 0.0); out_rows * n2];
    let mut ii = vec![Complex64::new(0.0, 0.0); out_rows * n2];

    for c in 0..n2 {
        for pass in 0..2 {
            buf.fill(Complex64::new(0.0, 0.0));
            for r in 0..m1 {
                let sgn = if is_qseq && ((r / 2) % 2 == 1) {
                    -1.0
                } else {
                    1.0
                };
                let w = env.as_ref().map_or(1.0, |e| e[r]);
                let v = if pass == 0 {
                    f2_plane.data[r * n2 + c].re
                } else {
                    f2_plane.data[r * n2 + c].im
                };
                buf[r] = Complex64::new(sgn * w * v, 0.0);
            }
            if opts.half_first_point_f1 && m1 > 1 {
                buf[0] *= 0.5;
            }
            fft.process_with_scratch(&mut buf, &mut scratch);
            for r in 0..out_rows {
                // Positive half-spectrum reversed to downfield-left order
                let k = out_rows - 1 - r;
                let val = buf[k] * norm;
                if pass == 0 {
                    rr[r * n2 + c] = Complex64::new(val.re, 0.0);
                    ir[r * n2 + c] = Complex64::new(val.im, 0.0);
                } else {
                    ri[r * n2 + c] = Complex64::new(val.re, 0.0);
                    ii[r * n2 + c] = Complex64::new(val.im, 0.0);
                }
            }
        }
    }

    let make = |d: Vec<Complex64>| {
        Signal2D::try_new(
            out_rows,
            n2,
            d,
            Domain::Frequency,
            Domain::Frequency,
            f2_plane.meta.clone(),
        )
    };
    HyperComplex4Quad::try_new(make(rr)?, make(ri)?, make(ir)?, make(ii)?)
}

fn finish_qf_f1_4quad(
    f2_plane: &Signal2D,
    opts: &Fft2DPhaseOptions,
) -> Result<HyperComplex4Quad, String> {
    let m1 = f2_plane.rows;
    let n2 = f2_plane.cols;
    let n1 = if f2_plane.f1_domain == Domain::Frequency || opts.f1_zero_fill_factor <= 1 {
        m1
    } else {
        (m1 * opts.f1_zero_fill_factor).next_power_of_two()
    };
    let dt1 = f2_plane
        .meta
        .indirect_axis
        .as_ref()
        .map_or(f2_plane.meta.axis.dwell_time_s(), AxisMeta::dwell_time_s);
    let env = opts
        .f1_apodization
        .as_ref()
        .map(|cfg| apod_envelope(m1, dt1, cfg));
    let mut ws = Fft1DWorkspace::new(n1);
    let mut col_in = vec![Complex64::new(0.0, 0.0); m1];
    let mut col_out = vec![Complex64::new(0.0, 0.0); n1];

    let mut rr = vec![Complex64::new(0.0, 0.0); n1 * n2];
    let mut ri = vec![Complex64::new(0.0, 0.0); n1 * n2];
    let zeros = vec![Complex64::new(0.0, 0.0); n1 * n2];

    for c in 0..n2 {
        for r in 0..m1 {
            col_in[r] = f2_plane.data[r * n2 + c];
        }
        if f2_plane.f1_domain == Domain::Time {
            ws.transform(
                &col_in,
                env.as_deref(),
                opts.half_first_point_f1,
                &mut col_out,
            );
        } else {
            col_out[..m1].copy_from_slice(&col_in);
        }
        for r in 0..n1 {
            rr[r * n2 + c] = Complex64::new(col_out[r].re, 0.0);
            ri[r * n2 + c] = Complex64::new(col_out[r].im, 0.0);
        }
    }

    let make = |d: Vec<Complex64>| {
        Signal2D::try_new(
            n1,
            n2,
            d,
            Domain::Frequency,
            Domain::Frequency,
            f2_plane.meta.clone(),
        )
    };
    HyperComplex4Quad::try_new(make(rr)?, make(ri)?, make(zeros.clone())?, make(zeros)?)
}

/// Perform full phase-sensitive 2D NMR Fourier processing into a 4-quadrant hypercomplex
/// spectrum (`RR`, `RI`, `IR`, `II`) supporting `States`, `States-TPPI`, `Echo-Antiecho`,
/// `Custom`, `TPPI`, `QSEQ`, and `QF`.
pub fn fft_2d_phase_sensitive(
    raw: &Signal2D,
    opts: &Fft2DPhaseOptions,
) -> Result<HyperComplex4Quad, String> {
    if raw.rows == 0 || raw.cols == 0 {
        return Err("fft_2d_phase_sensitive: empty 2D matrix".into());
    }
    if raw.data.iter().any(|c| !c.is_finite()) {
        return Err("fft_2d_phase_sensitive: input contains non-finite values".into());
    }
    let conditioned = if opts.remove_digital_filter_f2
        && raw.f2_domain == Domain::Time
        && !raw.digital_filter_removed
    {
        remove_digital_filter_2d(raw)?
    } else {
        raw.clone()
    };

    let mode = if opts.quadrature_mode != QuadratureMode::Undefined {
        opts.quadrature_mode
    } else {
        conditioned.meta.quadrature_mode
    };

    match mode {
        QuadratureMode::States
        | QuadratureMode::StatesTppi
        | QuadratureMode::EchoAntiecho
        | QuadratureMode::Custom(_) => {
            let hc = combine_hypercomplex_2d(
                &conditioned,
                mode,
                opts.custom_f1_coef,
                opts.sign_alt_override,
            )?;
            let cos_f2 = process_f2_rows(&hc.cos_plane, opts)?;
            let sin_f2 = process_f2_rows(&hc.sin_plane, opts)?;
            finish_paired_f1_4quad(&cos_f2, &sin_f2, opts)
        }
        QuadratureMode::Tppi => {
            let f2 = process_f2_rows(&conditioned, opts)?;
            finish_real_tppi_or_qseq_f1(&f2, false, opts)
        }
        QuadratureMode::Qseq => {
            let f2 = process_f2_rows(&conditioned, opts)?;
            finish_real_tppi_or_qseq_f1(&f2, true, opts)
        }
        QuadratureMode::Qf | QuadratureMode::Undefined => {
            let f2 = process_f2_rows(&conditioned, opts)?;
            finish_qf_f1_4quad(&f2, opts)
        }
    }
}

/// Apply live 0th- and 1st-order phase correction along both `F2` and `F1` directly on a
/// 4-quadrant hypercomplex 2D spectrum without re-running FFTs.
pub fn phase_correct_4quad(
    hc: &HyperComplex4Quad,
    f2_p0_deg: f64,
    f2_p1_deg: f64,
    f2_pivot: f64,
    f1_p0_deg: f64,
    f1_p1_deg: f64,
    f1_pivot: f64,
) -> Signal2D {
    let rows = hc.rows();
    let cols = hc.cols();
    if rows == 0 || cols == 0 {
        return hc.rr.clone();
    }
    let p2_0 = f2_p0_deg.to_radians();
    let p2_1 = f2_p1_deg.to_radians();
    let piv2 = f2_pivot.clamp(0.0, 1.0);
    let den2 = (cols - 1).max(1) as f64;
    let rot2: Vec<(f64, f64)> = (0..cols)
        .map(|c| {
            let a = p2_0 + p2_1 * (c as f64 / den2 - piv2);
            (a.cos(), a.sin())
        })
        .collect();

    let p1_0 = f1_p0_deg.to_radians();
    let p1_1 = f1_p1_deg.to_radians();
    let piv1 = f1_pivot.clamp(0.0, 1.0);
    let den1 = (rows - 1).max(1) as f64;
    let rot1: Vec<(f64, f64)> = (0..rows)
        .map(|r| {
            let a = p1_0 + p1_1 * (r as f64 / den1 - piv1);
            (a.cos(), a.sin())
        })
        .collect();

    let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];
    for (r, &(c1, s1)) in rot1.iter().enumerate() {
        let base = r * cols;
        for (c, &(c2, s2)) in rot2.iter().enumerate() {
            let idx = base + c;
            let rr = hc.rr.data[idx].re;
            let ri = hc.ri.data[idx].re;
            let ir = hc.ir.data[idx].re;
            let ii = hc.ii.data[idx].re;

            let r_f1_re = rr * c2 + ri * s2;
            let r_f1_im = ri * c2 - rr * s2;
            let i_f1_re = ir * c2 + ii * s2;
            let i_f1_im = ii * c2 - ir * s2;

            let out_re = r_f1_re * c1 + i_f1_re * s1;
            let out_im = r_f1_im * c1 + i_f1_im * s1;
            data[idx] = Complex64::new(out_re, out_im);
        }
    }

    Signal2D::try_new(
        rows,
        cols,
        data,
        Domain::Frequency,
        Domain::Frequency,
        hc.rr.meta.clone(),
    )
    .expect("dimensions match HyperComplex4Quad")
}

/// Generate a synthetic phase-sensitive 2D States-TPPI HSQC-style time-domain dataset
/// (`2 * f1_complex_points` interleaved rows × `f2_points` columns) with asymmetric cross-peaks
/// so quadrature decoding produces clean absorptive peaks with zero mirror-image artifacts.
pub fn generate_synthetic_states_tppi_2d(f1_complex_points: usize, f2_points: usize) -> Signal2D {
    let peaks = [
        // (f1_ppm, f2_ppm, amplitude, f1_r2_hz, f2_r2_hz)
        (120.0, 8.20, 1.0, 12.0, 10.0),
        (108.5, 7.45, 0.85, 14.0, 12.0),
        (126.0, 7.90, 0.75, 10.0, 9.0),
        (114.0, 6.80, 0.90, 11.0, 11.0),
    ];
    generate_synthetic_2d_quadrature(
        f1_complex_points,
        f2_points,
        QuadratureMode::StatesTppi,
        &peaks,
        0.0,
        0.0,
    )
}

/// Flexible synthetic 2D quadrature generator supporting `States`, `StatesTppi`, and `EchoAntiecho`
/// with optional known F1/F2 phase offsets for verifying 4-quadrant phasing and mirror rejection.
pub fn generate_synthetic_2d_quadrature(
    f1_complex_points: usize,
    f2_points: usize,
    mode: QuadratureMode,
    peaks: &[(f64, f64, f64, f64, f64)],
    f1_phase_deg: f64,
    f2_phase_deg: f64,
) -> Signal2D {
    let m1 = f1_complex_points.max(8);
    let n2 = f2_points.max(16);
    let f2_axis = AxisMeta {
        nucleus: "1H".into(),
        spectrometer_freq_mhz: 500.0,
        spectral_width_hz: 2500.0, // 5.0 ppm centered at 7.5 ppm -> [10.0, 5.0]
        offset_ppm: None,
        carrier_ppm: 7.5,
    };
    let f1_axis = AxisMeta {
        nucleus: "15N".into(),
        spectrometer_freq_mhz: 50.68,
        spectral_width_hz: 1520.4, // 30.0 ppm centered at 117.0 ppm -> [132.0, 102.0]
        offset_ppm: None,
        carrier_ppm: 117.0,
    };
    let dt1 = f1_axis.dwell_time_s();
    let dt2 = f2_axis.dwell_time_s();
    let phi1 = f1_phase_deg.to_radians();
    let phi2 = f2_phase_deg.to_radians();

    let rows = 2 * m1;
    let mut data = vec![Complex64::new(0.0, 0.0); rows * n2];
    for k in 0..m1 {
        let t1 = k as f64 * dt1;
        let tppi_sign = if mode == QuadratureMode::StatesTppi && (k % 2 == 1) {
            -1.0
        } else {
            1.0
        };
        for m in 0..n2 {
            let t2 = m as f64 * dt2;
            let mut s0 = Complex64::new(0.0, 0.0);
            let mut s1 = Complex64::new(0.0, 0.0);
            for &(f1_ppm, f2_ppm, amp, r1, r2) in peaks {
                let w1 = TAU * (f1_ppm - f1_axis.carrier_ppm) * f1_axis.spectrometer_freq_mhz;
                let w2 = TAU * (f2_ppm - f2_axis.carrier_ppm) * f2_axis.spectrometer_freq_mhz;
                let decay = (-r1 * t1 - r2 * t2).exp();
                let f2_sig = Complex64::from_polar(amp * decay, w2 * t2 + phi2);
                match mode {
                    QuadratureMode::EchoAntiecho => {
                        let e_p = Complex64::from_polar(1.0, w1 * t1 + phi1);
                        let e_n = Complex64::from_polar(1.0, -(w1 * t1 + phi1));
                        s0 += e_p * f2_sig;
                        s1 += e_n * f2_sig;
                    }
                    _ => {
                        s0 += tppi_sign * (w1 * t1 + phi1).cos() * f2_sig;
                        s1 += tppi_sign * (w1 * t1 + phi1).sin() * f2_sig;
                    }
                }
            }
            data[(2 * k) * n2 + m] = s0;
            data[(2 * k + 1) * n2 + m] = s1;
        }
    }

    let meta = AcquisitionParams {
        title: format!("Synthetic 2D {:?}", mode),
        format: NmrFormat::Synthetic,
        axis: f2_axis,
        indirect_axis: Some(f1_axis),
        quadrature_mode: mode,
        ..Default::default()
    };
    Signal2D::new(rows, n2, data, Domain::Time, Domain::Time, meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_peak_max(spec: &Signal2D) -> (usize, usize, f64) {
        let mut best = (0usize, 0usize, f64::NEG_INFINITY);
        for r in 0..spec.rows {
            for c in 0..spec.cols {
                let v = spec.data[r * spec.cols + c].re;
                if v > best.2 {
                    best = (r, c, v);
                }
            }
        }
        best
    }

    #[test]
    fn states_states_tppi_and_echo_antiecho_reject_f1_mirror_images() {
        // Single off-center peak at F1 = 124 ppm (+7 ppm above carrier 117), F2 = 8.5 ppm
        let peak = [(124.0, 8.5, 1.0, 12.0, 12.0)];
        for mode in [
            QuadratureMode::States,
            QuadratureMode::StatesTppi,
            QuadratureMode::EchoAntiecho,
        ] {
            let raw = generate_synthetic_2d_quadrature(32, 64, mode, &peak, 0.0, 0.0);
            let opts = Fft2DPhaseOptions {
                f2_zero_fill_factor: 2,
                f1_zero_fill_factor: 2,
                ..Default::default()
            };
            let hc = fft_2d_phase_sensitive(&raw, &opts).unwrap();
            let phased = phase_correct_4quad(&hc, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5);

            let (r_max, c_max, v_max) = find_peak_max(&phased);
            let f1_axis = phased.meta.indirect_axis.as_ref().unwrap();
            let f1_ppm = f1_axis.index_to_ppm(r_max, phased.rows);
            let f2_ppm = phased.meta.axis.index_to_ppm(c_max, phased.cols);
            assert!(
                (f1_ppm - 124.0).abs() < 0.6 && (f2_ppm - 8.5).abs() < 0.15,
                "mode={mode:?} landed at ({f1_ppm}, {f2_ppm})"
            );

            // Mirror position at F1 = 110 ppm (-7 ppm below carrier 117) must have near-zero amplitude
            let r_mirror = (phased.rows - r_max) % phased.rows;
            let mirror_amp = phased.data[r_mirror * phased.cols + c_max].re.abs();
            assert!(
                mirror_amp < 0.03 * v_max,
                "mode={mode:?} mirror leak: {mirror_amp} vs {v_max}"
            );
        }
    }

    #[test]
    fn four_quadrant_phasing_restores_rotated_2d_peak_without_refft() {
        // Properly decayed 2D peak (r1=150, r2=150 so exp(-r*T) < 0.05) rotated in both F1 & F2
        let peak = [(123.0, 8.3, 1.0, 150.0, 150.0)];
        let raw = generate_synthetic_2d_quadrature(
            32,
            64,
            QuadratureMode::StatesTppi,
            &peak,
            52.0,
            -38.0,
        );
        let hc = fft_2d_phase_sensitive(&raw, &Fft2DPhaseOptions::default()).unwrap();
        let unphased = phase_correct_4quad(&hc, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5);
        let fixed = phase_correct_4quad(&hc, -38.0, 0.0, 0.5, 52.0, 0.0, 0.5);

        let hc_ref = fft_2d_phase_sensitive(
            &generate_synthetic_2d_quadrature(32, 64, QuadratureMode::StatesTppi, &peak, 0.0, 0.0),
            &Fft2DPhaseOptions::default(),
        )
        .unwrap();
        let truth = phase_correct_4quad(&hc_ref, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5);

        let (_, _, v_unphased) = find_peak_max(&unphased);
        let (_, _, v_fixed) = find_peak_max(&fixed);
        let min_unphased = unphased
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::INFINITY, f64::min);
        let min_fixed = fixed
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::INFINITY, f64::min);
        let max_err = fixed
            .data
            .iter()
            .zip(truth.data.iter())
            .map(|(a, b)| (a.re - b.re).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-10,
            "4-quad phasing vs zero-phase truth err={max_err}"
        );
        assert!(v_fixed > v_unphased * 1.25 && min_unphased < -0.2 * v_unphased);
        assert!(min_fixed > -0.05 * v_fixed);
    }

    #[test]
    fn synthetic_states_tppi_demo_and_remove_digital_filter_2d_work() {
        let raw = generate_synthetic_states_tppi_2d(32, 64);
        assert_eq!((raw.rows, raw.cols), (64, 64));
        let hc = fft_2d_phase_sensitive(&raw, &Fft2DPhaseOptions::default()).unwrap();
        assert_eq!((hc.rows(), hc.cols()), (64, 128));

        // Digital filter 2D shifts & truncates rows cleanly
        let mut with_gd = raw.clone();
        with_gd.meta.group_delay = Some(4.0);
        with_gd.digital_filter_removed = false;
        let clean = remove_digital_filter_2d(&with_gd).unwrap();
        assert_eq!(clean.cols, 60);
        assert!(clean.digital_filter_removed);
        assert_eq!(clean.meta.group_delay, None);
    }
}
