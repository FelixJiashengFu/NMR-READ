use nmr_core::{Domain, IntegralRegion, Peak, PeakList, Signal1D, estimate_noise_sigma};

/// Sub-bin offset of a three-point parabolic maximum.
pub(crate) fn apex_offset(left: f64, center: f64, right: f64) -> f64 {
    let denom = 2.0 * (left - 2.0 * center + right);
    if denom == 0.0 {
        0.0
    } else {
        ((left - right) / denom).clamp(-0.5, 0.5)
    }
}

/// Detect resonance peaks in a frequency-domain spectrum (or magnitude array) with
/// three-point parabolic sub-bin interpolation and FWHM estimation.
pub fn pick_peaks(
    sig: &Signal1D,
    snr_threshold: f64,
    min_separation_pts: usize,
    use_magnitude: bool,
) -> PeakList {
    let vals = if use_magnitude {
        sig.magnitude()
    } else {
        sig.real()
    };
    let n = vals.len();
    if n < 3 {
        return PeakList::default();
    }

    let noise_sigma = estimate_noise_sigma(&vals).max(1e-15);
    let min_height = snr_threshold.max(1.0) * noise_sigma;
    let sep = min_separation_pts.max(1);

    let mut candidates = Vec::new();
    for i in 0..n {
        let y1 = vals[i];
        // Interior maxima (first index of a plateau wins); the two edge bins
        // are also eligible so a peak whose apex is the Nyquist/edge bin is
        // not silently dropped (no parabolic shift is applied there).
        let is_max = if i == 0 {
            y1 > vals[1]
        } else if i == n - 1 {
            y1 > vals[n - 2]
        } else {
            y1 > vals[i - 1] && y1 >= vals[i + 1]
        };
        if y1 >= min_height && is_max {
            let delta = if i == 0 || i == n - 1 {
                0.0
            } else {
                apex_offset(vals[i - 1], y1, vals[i + 1])
            };
            let interp_idx = i as f64 + delta;
            // Bin-spacing convention SW/n via AxisMeta (see nmr-core).
            let ppm = if sig.domain == Domain::Frequency {
                sig.meta.axis.ppm_at(interp_idx, n)
            } else {
                interp_idx
            };
            let hz = if sig.domain == Domain::Frequency {
                sig.meta.axis.hz_at(interp_idx, n)
            } else {
                0.0
            };

            let fwhm_hz = estimate_fwhm_hz(&vals, i, sig.meta.axis.spectral_width_hz);
            candidates.push(Peak {
                index: i,
                ppm,
                hz,
                intensity: y1,
                fwhm_hz,
                snr: y1 / noise_sigma,
            });
        }
    }

    // Non-maximum suppression within `sep` points (sort highest first)
    candidates.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
    let mut kept: Vec<Peak> = Vec::new();
    for c in candidates {
        if kept.iter().all(|k| k.index.abs_diff(c.index) >= sep) {
            kept.push(c);
        }
    }
    kept.sort_by(|a, b| a.index.cmp(&b.index));

    PeakList {
        peaks: kept,
        integrals: Vec::new(),
        noise_sigma,
    }
}

fn estimate_fwhm_hz(vals: &[f64], apex: usize, sw_hz: f64) -> Option<f64> {
    let half_max = 0.5 * vals[apex];
    if half_max <= 0.0 || vals.len() < 3 {
        return None;
    }
    // If the half-maximum crossing is not reached on a side (peak runs into
    // the spectrum edge), the width is not measurable from the data: report
    // None instead of a one-sided half-width dressed up as a full width.
    let mut left = None;
    for i in (0..apex).rev() {
        if vals[i] <= half_max {
            let denom = vals[i + 1] - vals[i];
            let t = if denom > 1e-15 {
                ((half_max - vals[i]) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            left = Some(i as f64 + t);
            break;
        }
    }
    let mut right = None;
    for i in (apex + 1)..vals.len() {
        if vals[i] <= half_max {
            let denom = vals[i - 1] - vals[i];
            let t = if denom > 1e-15 {
                ((vals[i - 1] - half_max) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            right = Some((i - 1) as f64 + t);
            break;
        }
    }
    let (left, right) = (left?, right?);
    let width_pts = (right - left).max(0.5);
    // Adjacent frequency bins are SW/n apart (see AxisMeta::bin_width_hz).
    let hz_per_pt = sw_hz / vals.len().max(1) as f64;
    Some(width_pts * hz_per_pt)
}

/// Integrate real spectrum intensity within `[ppm_low, ppm_high]`.
pub fn integrate_region(
    sig: &Signal1D,
    ppm_low: f64,
    ppm_high: f64,
    reference_scale: f64,
) -> IntegralRegion {
    let lo = ppm_low.min(ppm_high);
    let hi = ppm_low.max(ppm_high);
    let x = sig.x_axis_ppm();
    let sum: f64 = x
        .iter()
        .zip(sig.data.iter())
        .filter(|(p, _)| **p >= lo && **p <= hi)
        .map(|(_, c)| c.re)
        .sum();
    IntegralRegion {
        ppm_high: hi,
        ppm_low: lo,
        raw_integral: sum,
        normalized_integral: if reference_scale.abs() > 1e-15 {
            sum / reference_scale
        } else {
            sum
        },
    }
}

/// Trapezoidal area of a real spectrum between two ppm limits, in intensity·ppm.
/// The integration interval is clipped to the sampled frequencies.
pub fn integrated_area_ppm(sig: &Signal1D, ppm_low: f64, ppm_high: f64) -> Option<f64> {
    if sig.domain != Domain::Frequency || !ppm_low.is_finite() || !ppm_high.is_finite() {
        return None;
    }
    Some(clipped_area(sig, ppm_low, ppm_high).map_or(0.0, |r| r.area))
}

/// The actual bounds and their interpolated intensities also define the chord
/// for optional local baseline subtraction in multi-region measurements.
pub(crate) struct ClippedArea {
    pub high: f64,
    pub low: f64,
    pub high_y: f64,
    pub low_y: f64,
    pub area: f64,
    pub indices: std::ops::Range<usize>,
}

pub(crate) fn clipped_area(sig: &Signal1D, a: f64, b: f64) -> Option<ClippedArea> {
    let axis = &sig.meta.axis;
    let n = sig.len();
    let step = axis.bin_width_ppm(n);
    if n < 2 || !step.is_finite() || step <= 0.0 {
        return None;
    }
    let first = axis.index_to_ppm(0, n);
    let high = a.max(b).min(first);
    let low = a.min(b).max(axis.index_to_ppm(n - 1, n));
    if high <= low {
        return None;
    }

    // Restrict each integral to its own samples. Include one bin of margin
    // on both sides to allow roundoff at boundaries lying exactly on a bin.
    let bin = |x: f64| (((first - x) / step) as usize).min(n - 1);
    let indices = bin(high).saturating_sub(1)..(bin(low) + 2).min(n);
    let mut result = ClippedArea {
        high,
        low,
        high_y: 0.0,
        low_y: 0.0,
        area: 0.0,
        indices: indices.clone(),
    };
    for i in indices.start..indices.end - 1 {
        let x0 = axis.index_to_ppm(i, n);
        let x1 = axis.index_to_ppm(i + 1, n);
        let start = high.min(x0);
        let end = low.max(x1);
        if start > end {
            let y0 = sig.data[i].re;
            let y1 = sig.data[i + 1].re;
            let intensity = |ppm| y0 + (y1 - y0) * (ppm - x0) / (x1 - x0);
            let (ys, ye) = (intensity(start), intensity(end));
            if start == high {
                result.high_y = ys;
            }
            if end == low {
                result.low_y = ye;
            }
            result.area += 0.5 * (ys + ye) * (start - end);
        }
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    fn lorentzian(n: usize, centre: f64, width_pts: f64) -> Signal1D {
        let data: Vec<Complex64> = (0..n)
            .map(|i| {
                let d = (i as f64 - centre) / width_pts;
                Complex64::new(10.0 / (1.0 + d * d), 0.0)
            })
            .collect();
        Signal1D::new(data, Domain::Frequency, AcquisitionParams::default())
    }

    #[test]
    fn edge_bin_peak_is_picked_with_unknown_fwhm() {
        let n = 256;
        let sig = lorentzian(n, 0.0, 3.0);
        let peaks = pick_peaks(&sig, 5.0, 4, false);
        assert_eq!(peaks.peaks.len(), 1);
        assert_eq!(peaks.peaks[0].index, 0);
        assert_eq!(peaks.peaks[0].fwhm_hz, None);
    }

    #[test]
    fn quadratic_apex_has_calibrated_sub_bin_position() {
        let n = 256;
        let data = (0..n)
            .map(|i| {
                let height = 10.0 - (i as f64 - 100.3).powi(2);
                Complex64::new(height.max(0.0), 0.0)
            })
            .collect();
        let sig = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
        let peaks = pick_peaks(&sig, 5.0, 4, false);
        assert_eq!(peaks.peaks.len(), 1);
        let axis = &sig.meta.axis;
        let expected_ppm = axis.ppm_at(100.3, n);
        let err_bins = (peaks.peaks[0].ppm - expected_ppm).abs() / axis.bin_width_ppm(n);
        assert!(err_bins < 0.01, "centre error {err_bins} bins");
        assert_eq!(peaks.peaks[0].index, 100);
    }

    #[test]
    fn integral_matches_analytic_lorentzian_and_is_zero_fill_invariant() {
        // Default axis: SW = 6000 Hz / 500 MHz = 12 ppm, carrier 5 ppm.
        let n = 1024;
        let sig = lorentzian(n, 512.0, 8.0);
        let axis = &sig.meta.axis;
        let centre_ppm = axis.index_to_ppm(512, n);
        let half_ppm = 200.0 * axis.bin_width_ppm(n); // +-200 bins around centre
        let area = integrated_area_ppm(&sig, centre_ppm - half_ppm, centre_ppm + half_ppm).unwrap();
        // Analytic: integral of 10/(1+((x-c)/w)^2) dx over the window,
        // w in ppm = 8 bins * dx.
        let w = 8.0 * axis.bin_width_ppm(n);
        let analytic = 10.0 * w * (2.0 * (half_ppm / w).atan());
        assert!(
            (area - analytic).abs() / analytic < 0.02,
            "{} vs analytic {analytic}",
            area
        );

        // Zero-fill x4 in the time domain would interpolate; here simply
        // resample the same continuous Lorentzian on a 4x finer grid: the
        // trapezoidal integral must agree (a raw bin sum would grow 4x).
        let m = 4 * n;
        let sig_fine = lorentzian(m, 4.0 * 512.0, 32.0);
        let axis_f = &sig_fine.meta.axis;
        let centre_f = axis_f.index_to_ppm(4 * 512, m);
        let fine_area =
            integrated_area_ppm(&sig_fine, centre_f - half_ppm, centre_f + half_ppm).unwrap();
        assert!(
            (fine_area - area).abs() / area < 0.01,
            "fine {} vs coarse {}",
            fine_area,
            area
        );
    }
}
