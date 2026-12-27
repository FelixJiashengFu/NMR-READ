//! Multi-spectrum 1D normalization, grid-aligned difference spectra (`A - B`),
//! and quantitative spectral similarity metrics (Pearson `r`, cosine similarity, RMSE).

use crate::peaks::integrated_area_ppm;
use nmr_core::{Domain, Signal1D, estimate_noise_sigma};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Intensity normalization strategy for multi-spectrum comparison and stacking.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum NormMode {
    /// Keep original intensities unchanged.
    #[default]
    Raw,
    /// Divide by the maximum absolute real intensity (fallback: complex modulus).
    MaxAbs,
    /// Divide by the total integrated absolute area (`∫ |Re(S)| dδ` in frequency domain).
    TotalArea,
    /// Divide by robust MAD first-difference noise sigma.
    NoiseSigma,
    /// Divide by the absolute integrated area inside `[ppm_low, ppm_high]`.
    RefWindow { ppm_high: f64, ppm_low: f64 },
}

/// Quantitative similarity metrics comparing two aligned 1D spectra.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimilarityMetrics {
    pub pearson_r: f64,
    pub cosine_sim: f64,
    pub rmse: f64,
}

fn validate_signal_finite(sig: &Signal1D) -> Result<(), String> {
    if sig.is_empty() {
        return Err("Signal is empty.".into());
    }
    if sig.data.iter().any(|c| !c.is_finite()) {
        return Err("Signal contains non-finite complex samples.".into());
    }
    Ok(())
}

fn total_abs_area(sig: &Signal1D) -> f64 {
    let n = sig.len();
    if n < 2 {
        return sig.data.first().map_or(0.0, |c| c.re.abs());
    }
    let step = match sig.domain {
        Domain::Frequency => sig.meta.axis.bin_width_ppm(n).abs(),
        Domain::Time => sig.meta.axis.dwell_time_s().abs(),
    };
    let mut area = 0.0;
    for i in 0..(n - 1) {
        area += 0.5 * (sig.data[i].re.abs() + sig.data[i + 1].re.abs()) * step;
    }
    area
}

/// Normalize a 1D NMR signal according to `mode`, scaling both real/imaginary channels
/// and any attached baseline trace consistently.
pub fn normalize_signal(sig: &Signal1D, mode: NormMode) -> Result<Signal1D, String> {
    validate_signal_finite(sig)?;
    if mode == NormMode::Raw {
        return Ok(sig.clone());
    }

    let scale = match mode {
        NormMode::Raw => 1.0,
        NormMode::MaxAbs => {
            let max_re = sig.data.iter().map(|c| c.re.abs()).fold(0.0_f64, f64::max);
            if max_re > 1e-30 {
                max_re
            } else {
                sig.data.iter().map(|c| c.norm()).fold(0.0_f64, f64::max)
            }
        }
        NormMode::TotalArea => total_abs_area(sig),
        NormMode::NoiseSigma => {
            let y = sig.real();
            estimate_noise_sigma(&y)
        }
        NormMode::RefWindow { ppm_high, ppm_low } => {
            if sig.domain != Domain::Frequency {
                return Err("RefWindow normalization requires a frequency-domain spectrum.".into());
            }
            if !ppm_high.is_finite() || !ppm_low.is_finite() {
                return Err("RefWindow ppm bounds must be finite.".into());
            }
            integrated_area_ppm(sig, ppm_low, ppm_high)
                .ok_or_else(|| "Unable to integrate reference window.".to_string())?
                .abs()
        }
    };

    if !scale.is_finite() || scale <= 1e-15 {
        return Err(format!(
            "Normalization scale is zero or non-finite for mode {mode:?}."
        ));
    }

    let inv = 1.0 / scale;
    let mut out = sig.clone();
    for c in &mut out.data {
        *c *= inv;
    }
    if let Some(bl) = &mut out.baseline {
        for v in bl.iter_mut() {
            *v *= inv;
        }
    }
    Ok(out)
}

/// Catmull-Rom cubic interpolation at fractional sample index `pos` (linear at edges).
fn interp_complex_cubic(data: &[Complex64], pos: f64) -> Complex64 {
    let n = data.len();
    let clamped = pos.clamp(0.0, (n - 1) as f64);
    let i1 = (clamped.floor() as usize).min(n - 1);
    let i2 = (i1 + 1).min(n - 1);
    let t = clamped - i1 as f64;
    if i1 == 0 || i2 + 1 >= n {
        return data[i1] * (1.0 - t) + data[i2] * t;
    }
    let p0 = data[i1 - 1];
    let p1 = data[i1];
    let p2 = data[i2];
    let p3 = data[i2 + 1];
    let t2 = t * t;
    let t3 = t2 * t;
    (p1 * 2.0
        + (p2 - p0) * t
        + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * t2
        + (p1 * 3.0 - p0 - p2 * 3.0 + p3) * t3)
        * 0.5
}

/// Resample `b` onto `a`'s frequency (ppm) or time (s) grid via cubic interpolation,
/// returning `(interpolated_values, in_bounds_mask)`.
fn resample_b_onto_a(a: &Signal1D, b: &Signal1D) -> Result<(Vec<Complex64>, Vec<bool>), String> {
    validate_signal_finite(a)?;
    validate_signal_finite(b)?;
    if a.domain != b.domain {
        return Err("Signals must be in the same domain (Frequency or Time).".into());
    }

    let na = a.len();
    let nb = b.len();
    if a.domain == Domain::Time {
        let dt_a = a.meta.axis.dwell_time_s();
        let dt_b = b.meta.axis.dwell_time_s();
        if na == nb && (dt_a - dt_b).abs() <= 1e-12 * dt_a.max(dt_b).max(1.0) {
            return Ok((b.data.clone(), vec![true; na]));
        }
        if dt_b <= 0.0 || !dt_b.is_finite() {
            return Err("Invalid dwell time on secondary FID.".into());
        }
        let mut out = vec![Complex64::new(0.0, 0.0); na];
        let mut mask = vec![false; na];
        let max_idx = (nb - 1) as f64;
        for i in 0..na {
            let pos = (i as f64 * dt_a) / dt_b;
            if pos >= 0.0 && pos <= max_idx {
                out[i] = interp_complex_cubic(&b.data, pos);
                mask[i] = true;
            }
        }
        return Ok((out, mask));
    }

    // Frequency domain: match ppm grids
    let a_first = a.meta.axis.index_to_ppm(0, na);
    let a_last = a.meta.axis.index_to_ppm(na - 1, na);
    let b_first = b.meta.axis.index_to_ppm(0, nb);
    let b_last = b.meta.axis.index_to_ppm(nb - 1, nb);
    let b_step = b.meta.axis.bin_width_ppm(nb);
    if !b_step.is_finite() || b_step <= 0.0 {
        return Err("Secondary spectrum has invalid ppm calibration.".into());
    }

    let eps = b_step * 1e-6;
    if na == nb && (a_first - b_first).abs() <= eps && (a_last - b_last).abs() <= eps {
        return Ok((b.data.clone(), vec![true; na]));
    }

    let mut out = vec![Complex64::new(0.0, 0.0); na];
    let mut mask = vec![false; na];
    let max_idx = (nb - 1) as f64;
    for i in 0..na {
        let ppm = a.meta.axis.index_to_ppm(i, na);
        let pos = (b_first - ppm) / b_step;
        if pos >= -1e-9 && pos <= max_idx + 1e-9 {
            out[i] = interp_complex_cubic(&b.data, pos);
            mask[i] = true;
        }
    }
    Ok((out, mask))
}

/// Compute the difference spectrum `a - b`, interpolating `b` onto `a`'s calibrated ppm grid
/// whenever the two grids differ.
pub fn difference_spectrum(a: &Signal1D, b: &Signal1D) -> Result<Signal1D, String> {
    let (b_interp, _) = resample_b_onto_a(a, b)?;
    let data: Vec<Complex64> = a
        .data
        .iter()
        .zip(b_interp.iter())
        .map(|(&va, &vb)| va - vb)
        .collect();
    let mut out = a.clone();
    out.data = data;
    out.baseline = None;
    out.meta.title = format!("{} - {}", a.meta.title, b.meta.title);
    Ok(out)
}

/// Compute Pearson `r`, cosine similarity, and RMSE between the real parts of `a` and `b`
/// across their overlapping calibrated grid points.
pub fn spectral_similarity(a: &Signal1D, b: &Signal1D) -> Result<SimilarityMetrics, String> {
    let (b_interp, mask) = resample_b_onto_a(a, b)?;
    let pairs: Vec<(f64, f64)> = a
        .data
        .iter()
        .zip(b_interp.iter())
        .zip(mask.iter())
        .filter(|&(_, &in_bounds)| in_bounds)
        .map(|((va, vb), _)| (va.re, vb.re))
        .collect();

    if pairs.len() < 2 {
        return Err("Spectra do not have sufficient overlapping points for similarity.".into());
    }
    let n = pairs.len() as f64;
    let mean_a = pairs.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_b = pairs.iter().map(|(_, y)| *y).sum::<f64>() / n;

    let mut cov = 0.0;
    let mut var_a = 0.0;
    let mut var_b = 0.0;
    let mut dot = 0.0;
    let mut norm_a2 = 0.0;
    let mut norm_b2 = 0.0;
    let mut sse = 0.0;

    for &(xa, xb) in &pairs {
        let da = xa - mean_a;
        let db = xb - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
        dot += xa * xb;
        norm_a2 += xa * xa;
        norm_b2 += xb * xb;
        sse += (xa - xb).powi(2);
    }

    let rmse = (sse / n).sqrt();
    let pearson_r = if var_a > 1e-30 && var_b > 1e-30 {
        (cov / (var_a * var_b).sqrt()).clamp(-1.0, 1.0)
    } else if rmse <= 1e-15 {
        1.0
    } else {
        0.0
    };
    let cosine_sim = if norm_a2 > 1e-30 && norm_b2 > 1e-30 {
        (dot / (norm_a2 * norm_b2).sqrt()).clamp(-1.0, 1.0)
    } else if rmse <= 1e-15 {
        1.0
    } else {
        0.0
    };

    Ok(SimilarityMetrics {
        pearson_r,
        cosine_sim,
        rmse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta};

    fn make_spec(n: usize, sw_ppm: f64, carrier: f64, scale: f64) -> Signal1D {
        let axis = AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: sw_ppm * 500.0,
            offset_ppm: None,
            carrier_ppm: carrier,
        };
        let x = axis.ppm_axis(n);
        let data: Vec<Complex64> = x
            .iter()
            .map(|&ppm| {
                let d1 = (ppm - 3.72) / 0.03;
                let d2 = (ppm - 1.25) / 0.03;
                let y = scale * (2.0 / (1.0 + d1 * d1) + 3.0 / (1.0 + d2 * d2));
                Complex64::new(y, 0.0)
            })
            .collect();
        Signal1D::new(
            data,
            Domain::Frequency,
            AcquisitionParams {
                axis,
                ..Default::default()
            },
        )
    }

    #[test]
    fn normalization_modes_scale_accurately() {
        let sig = make_spec(1024, 10.0, 5.0, 4.0);
        let max_norm = normalize_signal(&sig, NormMode::MaxAbs).unwrap();
        let max_v = max_norm.real().into_iter().fold(0.0_f64, f64::max);
        assert!((max_v - 1.0).abs() < 1e-12);

        let area_norm = normalize_signal(&sig, NormMode::TotalArea).unwrap();
        assert!((total_abs_area(&area_norm) - 1.0).abs() < 1e-12);

        let ref_norm = normalize_signal(
            &sig,
            NormMode::RefWindow {
                ppm_high: 4.0,
                ppm_low: 3.4,
            },
        )
        .unwrap();
        let win_area = integrated_area_ppm(&ref_norm, 3.4, 4.0).unwrap();
        assert!((win_area - 1.0).abs() < 1e-12);
    }

    #[test]
    fn difference_and_similarity_handle_mismatched_grids() {
        let a = make_spec(1024, 10.0, 5.0, 1.0);
        let b = make_spec(2048, 12.0, 5.5, 1.0);
        let diff = difference_spectrum(&a, &b).unwrap();
        let max_diff = diff
            .real()
            .into_iter()
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 0.01, "max_diff={max_diff}");

        let sim = spectral_similarity(&a, &b).unwrap();
        assert!(sim.pearson_r > 0.9999, "r={}", sim.pearson_r);
        assert!(sim.cosine_sim > 0.9999, "cos={}", sim.cosine_sim);
        assert!(sim.rmse < 0.002, "rmse={}", sim.rmse);
    }
}
