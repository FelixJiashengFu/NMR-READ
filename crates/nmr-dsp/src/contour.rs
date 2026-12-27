//! Dual-polarity 2D Marching Squares contour extraction in calibrated `(f2_ppm, f1_ppm)`
//! coordinates, contour polyline stitching, box/elliptical 2D volume integration,
//! and sub-bin parabolic refined 2D cross-peak picking.

use crate::peaks::apex_offset;
use crate::plane::{Polarity, estimate_noise_sigma as plane_noise_sigma};
use nmr_core::{AxisMeta, ContourLevel, ContourSet, Domain, Peak2D, Signal2D};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for geometric dual-polarity 2D contour extraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContourOptions {
    /// Lowest contour threshold as a fraction of the plane's maximum absolute amplitude.
    pub base_fraction: f64,
    /// Geometric multiplier between consecutive contour levels (must be `> 1.0`).
    pub level_factor: f64,
    /// Number of contour levels per active polarity.
    pub num_levels: usize,
    /// Extract positive-polarity contours (`+level`).
    pub positive: bool,
    /// Extract negative-polarity contours (`-level`, ignored when `use_magnitude == true`).
    pub negative: bool,
    /// Contour the complex modulus `|z|` instead of the signed real channel `Re(z)`.
    pub use_magnitude: bool,
}

impl Default for ContourOptions {
    fn default() -> Self {
        Self {
            base_fraction: 0.05,
            level_factor: 1.4,
            num_levels: 12,
            positive: true,
            negative: true,
            use_magnitude: false,
        }
    }
}

fn validated_axes(sig: &Signal2D) -> Result<(&AxisMeta, &AxisMeta), String> {
    if sig.rows < 2 || sig.cols < 2 || sig.rows.checked_mul(sig.cols) != Some(sig.data.len()) {
        return Err("2D contour/peak analysis requires a valid (>= 2x2) 2D matrix.".into());
    }
    if sig.f1_domain != Domain::Frequency || sig.f2_domain != Domain::Frequency {
        return Err("2D contour/peak analysis requires a frequency-domain 2D spectrum.".into());
    }
    let f2 = &sig.meta.axis;
    let f1 = sig.meta.indirect_axis.as_ref().unwrap_or(&sig.meta.axis);
    Ok((f1, f2))
}

fn sample_value(sig: &Signal2D, r: usize, c: usize, use_magnitude: bool) -> f64 {
    let z = sig.data[r * sig.cols + c];
    if use_magnitude { z.norm() } else { z.re }
}

fn lerp_edge(p0: f64, p1: f64, v0: f64, v1: f64, iso: f64) -> f64 {
    let denom = v1 - v0;
    let t = if denom.abs() > 1e-30 {
        ((iso - v0) / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    p0 + t * (p1 - p0)
}

/// Extract Marching Squares iso-contour segments at `iso` across a calibrated `(f2_ppm, f1_ppm)` grid,
/// using the center-value asymptotic decider for saddle cases 5 and 10.
fn marching_squares_level(
    grid: &[f64],
    rows: usize,
    cols: usize,
    f1_ppm: &[f64],
    f2_ppm: &[f64],
    iso: f64,
) -> Vec<([f64; 2], [f64; 2])> {
    let mut segments = Vec::new();
    for r in 0..(rows - 1) {
        let y0 = f1_ppm[r];
        let y1 = f1_ppm[r + 1];
        let row0 = r * cols;
        let row1 = (r + 1) * cols;
        for c in 0..(cols - 1) {
            let v00 = grid[row0 + c];
            let v10 = grid[row0 + c + 1];
            let v11 = grid[row1 + c + 1];
            let v01 = grid[row1 + c];

            let idx = (usize::from(v00 >= iso))
                | (usize::from(v10 >= iso) << 1)
                | (usize::from(v11 >= iso) << 2)
                | (usize::from(v01 >= iso) << 3);
            if idx == 0 || idx == 15 {
                continue;
            }

            let x0 = f2_ppm[c];
            let x1 = f2_ppm[c + 1];
            let edge = |e: u8| -> [f64; 2] {
                match e {
                    0 => [lerp_edge(x0, x1, v00, v10, iso), y0],
                    1 => [x1, lerp_edge(y0, y1, v10, v11, iso)],
                    2 => [lerp_edge(x0, x1, v01, v11, iso), y1],
                    _ => [x0, lerp_edge(y0, y1, v00, v01, iso)],
                }
            };

            match idx {
                1 | 14 => segments.push((edge(3), edge(0))),
                2 | 13 => segments.push((edge(0), edge(1))),
                3 | 12 => segments.push((edge(3), edge(1))),
                4 | 11 => segments.push((edge(1), edge(2))),
                6 | 9 => segments.push((edge(0), edge(2))),
                7 | 8 => segments.push((edge(3), edge(2))),
                5 => {
                    let vc = 0.25 * (v00 + v10 + v11 + v01);
                    if vc >= iso {
                        segments.push((edge(0), edge(1)));
                        segments.push((edge(3), edge(2)));
                    } else {
                        segments.push((edge(3), edge(0)));
                        segments.push((edge(1), edge(2)));
                    }
                }
                10 => {
                    let vc = 0.25 * (v00 + v10 + v11 + v01);
                    if vc >= iso {
                        segments.push((edge(3), edge(0)));
                        segments.push((edge(1), edge(2)));
                    } else {
                        segments.push((edge(0), edge(1)));
                        segments.push((edge(3), edge(2)));
                    }
                }
                _ => {}
            }
        }
    }
    segments
}

/// Extract multi-level dual-polarity Marching Squares contours in `(f2_ppm, f1_ppm)` coordinates.
pub fn extract_contours_2d(sig: &Signal2D, opts: &ContourOptions) -> Result<ContourSet, String> {
    let (f1_axis, f2_axis) = validated_axes(sig)?;
    if !opts.base_fraction.is_finite()
        || opts.base_fraction <= 0.0
        || opts.base_fraction > 1.0
        || !opts.level_factor.is_finite()
        || opts.level_factor <= 1.0
        || opts.num_levels == 0
    {
        return Err(
            "ContourOptions require base_fraction in (0, 1], level_factor > 1.0, and num_levels >= 1."
                .into(),
        );
    }

    let mut grid = Vec::with_capacity(sig.data.len());
    let mut max_abs = 0.0_f64;
    for &z in &sig.data {
        if !z.is_finite() {
            return Err("2D spectrum contains non-finite complex values.".into());
        }
        let v = if opts.use_magnitude { z.norm() } else { z.re };
        max_abs = max_abs.max(v.abs());
        grid.push(v);
    }

    if max_abs <= 0.0 {
        return Ok(ContourSet {
            levels: Vec::new(),
            base_level: 0.0,
            level_factor: opts.level_factor,
            max_abs: 0.0,
        });
    }

    let f1_ppm = f1_axis.ppm_axis(sig.rows);
    let f2_ppm = f2_axis.ppm_axis(sig.cols);
    let base_level = max_abs * opts.base_fraction;
    let mut levels = Vec::new();

    for k in 0..opts.num_levels {
        let mag = base_level * opts.level_factor.powi(k as i32);
        if mag > max_abs {
            break;
        }
        if opts.positive {
            let segs = marching_squares_level(&grid, sig.rows, sig.cols, &f1_ppm, &f2_ppm, mag);
            if !segs.is_empty() {
                levels.push(ContourLevel {
                    value: mag,
                    positive: true,
                    segments: segs,
                });
            }
        }
        if opts.negative && !opts.use_magnitude {
            let segs = marching_squares_level(&grid, sig.rows, sig.cols, &f1_ppm, &f2_ppm, -mag);
            if !segs.is_empty() {
                levels.push(ContourLevel {
                    value: -mag,
                    positive: false,
                    segments: segs,
                });
            }
        }
    }

    Ok(ContourSet {
        levels,
        base_level,
        level_factor: opts.level_factor,
        max_abs,
    })
}

/// Stitch unordered Marching Squares line segments into connected open or closed polylines
/// (quantizing endpoint coordinates at resolution `tol`) for efficient vector/GPU rendering.
pub fn stitch_contour_polylines(segments: &[([f64; 2], [f64; 2])], tol: f64) -> Vec<Vec<[f64; 2]>> {
    if segments.is_empty() {
        return Vec::new();
    }
    let inv_tol = 1.0 / tol.abs().max(1e-12);
    let key_of = |p: [f64; 2]| -> (i64, i64) {
        (
            (p[0] * inv_tol).round() as i64,
            (p[1] * inv_tol).round() as i64,
        )
    };

    let mut adj: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (idx, &(p0, p1)) in segments.iter().enumerate() {
        adj.entry(key_of(p0)).or_default().push(idx);
        adj.entry(key_of(p1)).or_default().push(idx);
    }

    let mut used = vec![false; segments.len()];
    let mut polylines = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let (a, b) = segments[start_idx];
        let mut chain = vec![a, b];

        // Extend forward from the tail
        loop {
            let tail_key = key_of(*chain.last().unwrap());
            let next = adj
                .get(&tail_key)
                .and_then(|list| list.iter().copied().find(|&i| !used[i]));
            let Some(seg_i) = next else { break };
            used[seg_i] = true;
            let (p0, p1) = segments[seg_i];
            if key_of(p0) == tail_key {
                chain.push(p1);
            } else {
                chain.push(p0);
            }
        }

        // Extend backward from the head (for open chains clipped by the plot border)
        let mut prefix = Vec::new();
        let mut head = chain[0];
        loop {
            let head_key = key_of(head);
            let next = adj
                .get(&head_key)
                .and_then(|list| list.iter().copied().find(|&i| !used[i]));
            let Some(seg_i) = next else { break };
            used[seg_i] = true;
            let (p0, p1) = segments[seg_i];
            let prev_pt = if key_of(p0) == head_key { p1 } else { p0 };
            prefix.push(prev_pt);
            head = prev_pt;
        }
        if !prefix.is_empty() {
            prefix.reverse();
            prefix.extend(chain);
            chain = prefix;
        }
        polylines.push(chain);
    }

    polylines
}

/// Integrate 2D cross-peak volume as the discrete sum over a rectangular box
/// `[f1_idx - r_f1 ..= f1_idx + r_f1] × [f2_idx - r_f2 ..= f2_idx + r_f2]`.
pub fn integrate_peak_2d_box(
    sig: &Signal2D,
    f1_idx: usize,
    f2_idx: usize,
    r_f1: usize,
    r_f2: usize,
    use_magnitude: bool,
) -> f64 {
    if f1_idx >= sig.rows
        || f2_idx >= sig.cols
        || sig.rows.checked_mul(sig.cols) != Some(sig.data.len())
    {
        return 0.0;
    }
    let r_lo = f1_idx.saturating_sub(r_f1);
    let r_hi = (f1_idx + r_f1).min(sig.rows - 1);
    let c_lo = f2_idx.saturating_sub(r_f2);
    let c_hi = (f2_idx + r_f2).min(sig.cols - 1);

    let mut sum = 0.0;
    for r in r_lo..=r_hi {
        for c in c_lo..=c_hi {
            sum += sample_value(sig, r, c, use_magnitude);
        }
    }
    sum
}

/// Integrate 2D cross-peak volume as the discrete sum over an elliptical footprint
/// centered at `(f1_idx, f2_idx)` with semi-axes `(r_f1, r_f2)` in bins.
pub fn integrate_peak_2d_ellipse(
    sig: &Signal2D,
    f1_idx: usize,
    f2_idx: usize,
    r_f1: usize,
    r_f2: usize,
    use_magnitude: bool,
) -> f64 {
    if f1_idx >= sig.rows
        || f2_idx >= sig.cols
        || sig.rows.checked_mul(sig.cols) != Some(sig.data.len())
    {
        return 0.0;
    }
    let r_lo = f1_idx.saturating_sub(r_f1);
    let r_hi = (f1_idx + r_f1).min(sig.rows - 1);
    let c_lo = f2_idx.saturating_sub(r_f2);
    let c_hi = (f2_idx + r_f2).min(sig.cols - 1);

    let mut sum = 0.0;
    for r in r_lo..=r_hi {
        let dr = (r as f64 - f1_idx as f64).abs();
        let nr = if r_f1 == 0 {
            if r == f1_idx { 0.0 } else { 2.0 }
        } else {
            dr / r_f1 as f64
        };
        for c in c_lo..=c_hi {
            let dc = (c as f64 - f2_idx as f64).abs();
            let nc = if r_f2 == 0 {
                if c == f2_idx { 0.0 } else { 2.0 }
            } else {
                dc / r_f2 as f64
            };
            if nr * nr + nc * nc <= 1.0 + 1e-12 {
                sum += sample_value(sig, r, c, use_magnitude);
            }
        }
    }
    sum
}

/// Pick 2D cross-peaks with 8-neighbor extremum detection, optional diagonal masking,
/// non-maximum suppression (`min_sep_bins`), sub-bin 3-point parabolic centroid refinement,
/// and elliptical volume integration (`radius_bins`).
pub fn pick_peaks_2d_refined(
    sig: &Signal2D,
    threshold_fraction: f64,
    min_snr: f64,
    min_sep_bins: usize,
    radius_bins: usize,
    use_magnitude: bool,
    mask_diagonal_ppm: Option<f64>,
) -> Result<Vec<Peak2D>, String> {
    let (f1_axis, f2_axis) = validated_axes(sig)?;
    if sig.rows < 3 || sig.cols < 3 {
        return Err("Refined 2D peak picking requires at least a 3x3 spectrum.".into());
    }
    if !threshold_fraction.is_finite()
        || !(0.0..=1.0).contains(&threshold_fraction)
        || !min_snr.is_finite()
        || min_snr < 0.0
    {
        return Err("threshold_fraction must be in [0, 1] and min_snr must be >= 0.".into());
    }
    if let Some(d) = mask_diagonal_ppm
        && (!d.is_finite() || d < 0.0)
    {
        return Err("mask_diagonal_ppm must be finite and non-negative.".into());
    }

    let mut max_abs = 0.0_f64;
    for &z in &sig.data {
        if !z.is_finite() {
            return Err("2D spectrum contains non-finite values.".into());
        }
        let v = if use_magnitude { z.norm() } else { z.re };
        max_abs = max_abs.max(v.abs());
    }
    let polarity = if use_magnitude {
        Polarity::Magnitude
    } else {
        Polarity::Both
    };
    let noise_sigma = plane_noise_sigma(sig, polarity);
    let threshold = (max_abs * threshold_fraction).max(noise_sigma * min_snr);

    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
    for r in 0..sig.rows {
        let f1_p = f1_axis.index_to_ppm(r, sig.rows);
        for c in 0..sig.cols {
            let val = sample_value(sig, r, c, use_magnitude);
            if val.abs() < threshold || val == 0.0 {
                continue;
            }
            if let Some(diag_w) = mask_diagonal_ppm
                && diag_w > 0.0
                && (f1_p - f2_axis.index_to_ppm(c, sig.cols)).abs() <= diag_w
            {
                continue;
            }
            if is_local_extremum(sig, r, c, val, use_magnitude) {
                candidates.push((r, c, val));
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.2.abs()
            .total_cmp(&a.2.abs())
            .then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
    });

    let sep_sq = (min_sep_bins as isize) * (min_sep_bins as isize);
    let mut kept: Vec<(usize, usize, f64)> = Vec::new();
    for cand in candidates {
        let far_enough = kept.iter().all(|k| {
            let dr = cand.0 as isize - k.0 as isize;
            let dc = cand.1 as isize - k.1 as isize;
            dr * dr + dc * dc >= sep_sq
        });
        if far_enough {
            kept.push(cand);
        }
    }

    let safe_noise = noise_sigma.max(1e-15);
    let peaks = kept
        .into_iter()
        .map(|(r, c, val)| {
            let sgn = val.signum();
            let dr = if r > 0 && r + 1 < sig.rows {
                apex_offset(
                    sample_value(sig, r - 1, c, use_magnitude) * sgn,
                    val * sgn,
                    sample_value(sig, r + 1, c, use_magnitude) * sgn,
                )
            } else {
                0.0
            };
            let dc = if c > 0 && c + 1 < sig.cols {
                apex_offset(
                    sample_value(sig, r, c - 1, use_magnitude) * sgn,
                    val * sgn,
                    sample_value(sig, r, c + 1, use_magnitude) * sgn,
                )
            } else {
                0.0
            };
            let f1_index = r as f64 + dr;
            let f2_index = c as f64 + dc;
            Peak2D {
                f1_index,
                f2_index,
                f1_ppm: f1_axis.ppm_at(f1_index, sig.rows),
                f2_ppm: f2_axis.ppm_at(f2_index, sig.cols),
                intensity: val,
                snr: val.abs() / safe_noise,
                volume: Some(integrate_peak_2d_ellipse(
                    sig,
                    r,
                    c,
                    radius_bins,
                    radius_bins,
                    use_magnitude,
                )),
                label: None,
            }
        })
        .collect();

    Ok(peaks)
}

fn is_local_extremum(
    sig: &Signal2D,
    row: usize,
    col: usize,
    val: f64,
    use_magnitude: bool,
) -> bool {
    let sgn = val.signum();
    let mag = val.abs();
    let mut distinct = false;
    for r in row.saturating_sub(1)..=(row + 1).min(sig.rows - 1) {
        for c in col.saturating_sub(1)..=(col + 1).min(sig.cols - 1) {
            let v = sample_value(sig, r, c, use_magnitude) * sgn;
            if v > mag || (v == mag && (r, c) < (row, col)) {
                return false;
            }
            distinct |= v < mag;
        }
    }
    distinct
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    fn gaussian_2d_spectrum(rows: usize, cols: usize, peaks: &[(f64, f64, f64, f64)]) -> Signal2D {
        let axis = AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 5000.0, // 10 ppm
            offset_ppm: None,
            carrier_ppm: 5.0,
        };
        let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];
        for r in 0..rows {
            let f1 = axis.index_to_ppm(r, rows);
            for c in 0..cols {
                let f2 = axis.index_to_ppm(c, cols);
                let mut v = 0.0;
                for &(p1, p2, amp, sigma_ppm) in peaks {
                    let d2 =
                        ((f1 - p1).powi(2) + (f2 - p2).powi(2)) / (2.0 * sigma_ppm * sigma_ppm);
                    v += amp * (-d2).exp();
                }
                data[r * cols + c] = Complex64::new(v, 0.0);
            }
        }
        Signal2D::new(
            rows,
            cols,
            data,
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams {
                axis: axis.clone(),
                indirect_axis: Some(axis),
                ..Default::default()
            },
        )
    }

    #[test]
    fn marching_squares_closes_dual_polarity_contours_around_2d_gaussians() {
        let sig = gaussian_2d_spectrum(64, 64, &[(6.0, 3.5, 10.0, 0.4), (3.5, 6.0, -8.0, 0.4)]);
        let opts = ContourOptions {
            base_fraction: 0.15,
            level_factor: 1.5,
            num_levels: 5,
            positive: true,
            negative: true,
            use_magnitude: false,
        };
        let cs = extract_contours_2d(&sig, &opts).unwrap();
        assert!(cs.levels.iter().any(|l| l.positive));
        assert!(cs.levels.iter().any(|l| !l.positive));

        for level in &cs.levels {
            let loops = stitch_contour_polylines(&level.segments, 1e-6);
            assert!(!loops.is_empty());
            for poly in &loops {
                let first = poly.first().unwrap();
                let last = poly.last().unwrap();
                let dist = ((first[0] - last[0]).powi(2) + (first[1] - last[1]).powi(2)).sqrt();
                assert!(
                    dist < 1e-5,
                    "expected closed contour loop at level {}, gap={dist}",
                    level.value
                );
            }
        }
    }

    #[test]
    fn refined_2d_peak_picking_recovers_subbin_centroid_and_volumes() {
        let sig = gaussian_2d_spectrum(
            64,
            64,
            &[
                (5.0, 5.0, 12.0, 0.35),
                (6.83, 2.41, 10.0, 0.35),
                (2.41, 6.83, -7.5, 0.35),
            ],
        );
        let peaks = pick_peaks_2d_refined(&sig, 0.1, 3.0, 4, 3, false, Some(0.4)).unwrap();
        // Diagonal peak at (5,5) masked; two cross-peaks retained
        assert_eq!(peaks.len(), 2, "peaks={peaks:?}");
        let pos = peaks.iter().find(|p| p.intensity > 0.0).unwrap();
        let neg = peaks.iter().find(|p| p.intensity < 0.0).unwrap();
        assert!((pos.f1_ppm - 6.83).abs() < 0.04, "f1={}", pos.f1_ppm);
        assert!((pos.f2_ppm - 2.41).abs() < 0.04, "f2={}", pos.f2_ppm);
        assert!(pos.volume.unwrap() > pos.intensity);
        assert!(neg.volume.unwrap() < neg.intensity);

        let r = pos.f1_index.round() as usize;
        let c = pos.f2_index.round() as usize;
        let vbox = integrate_peak_2d_box(&sig, r, c, 3, 3, false);
        let vell = integrate_peak_2d_ellipse(&sig, r, c, 3, 3, false);
        assert!(vbox >= vell && vell > pos.intensity);
    }
}
