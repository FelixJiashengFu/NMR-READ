//! Global Spectral Deconvolution (GSD) and multi-peak Levenberg-Marquardt lineshape fitting.
//!
//! Pure-Rust implementation supporting Lorentzian, Gaussian, and Pseudo-Voigt lineshapes
//! with exact analytical Jacobians, disjoint cluster windowing, and `faer` LLT/QR linear solves.

use faer::Side;
use faer::linalg::solvers::Solve;
use nmr_core::{DeconvResult, Domain, FittedPeak, LineshapeKind, Signal1D, estimate_noise_sigma};
use serde::{Deserialize, Serialize};
use std::f64::consts::LN_2;

/// Configuration for Global Spectral Deconvolution (GSD) peak detection and nonlinear fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GsdOptions {
    /// Half-width `hw` of the Savitzky-Golay derivative window (`window = 2*hw + 1`).
    pub sg_half_width: usize,
    /// Polynomial order for Savitzky-Golay smoothing/differentiation (`2..=5`).
    pub poly_order: usize,
    /// Minimum peak height in multiples of robust noise sigma above baseline.
    pub snr_threshold: f64,
    /// Minimum peak height as a fraction of the global maximum intensity.
    pub min_max_ratio: f64,
    /// Whether to detect hidden overlapping inflection shoulders via negative `d2` minima.
    pub detect_shoulders: bool,
    /// Parametric lineshape family used for width conversion and LM optimization.
    pub lineshape: LineshapeKind,
    /// Maximum number of peaks retained for deconvolution.
    pub max_peaks: usize,
    /// Maximum Levenberg-Marquardt iterations per peak cluster.
    pub max_iter: usize,
}

impl Default for GsdOptions {
    fn default() -> Self {
        Self {
            sg_half_width: 4,
            poly_order: 3,
            snr_threshold: 5.0,
            min_max_ratio: 0.00025,
            detect_shoulders: true,
            lineshape: LineshapeKind::PseudoVoigt,
            max_peaks: 256,
            max_iter: 100,
        }
    }
}

/// Validate frequency-domain input and options, returning the real spectrum vector.
fn validate_spectrum(sig: &Signal1D, opts: &GsdOptions) -> Result<Vec<f64>, String> {
    if sig.domain != Domain::Frequency || sig.len() < 5 {
        return Err("Deconvolution requires a frequency-domain 1D spectrum (>= 5 points).".into());
    }
    if sig.known_sf_mhz().is_none() {
        return Err("Linewidths and couplings in Hz require a known observing frequency. Supply --sf-mhz, set MHz in Integrals, or use an axis CSV.".into());
    }
    if !opts.snr_threshold.is_finite()
        || opts.snr_threshold < 0.0
        || !opts.min_max_ratio.is_finite()
        || opts.min_max_ratio < 0.0
    {
        return Err("GSD thresholds must be finite and non-negative.".into());
    }
    let axis = &sig.meta.axis;
    let step = axis.bin_width_ppm(sig.len());
    if !step.is_finite()
        || step <= 0.0
        || !axis.spectrometer_freq_mhz.is_finite()
        || axis.spectrometer_freq_mhz <= 0.0
    {
        return Err("Deconvolution requires a calibrated finite ppm axis.".into());
    }
    let y = sig.real();
    if y.iter().any(|v| !v.is_finite()) {
        return Err("Spectrum contains non-finite real intensities.".into());
    }
    Ok(y)
}

/// Compute Savitzky-Golay filter weights for the `deriv`-th derivative (`0, 1, 2`)
/// evaluated at `eval_offset` (`0..=2*hw`) in index units (`dx = 1`).
fn compute_sg_deriv_coeffs(hw: usize, order: usize, eval_offset: usize, deriv: usize) -> Vec<f64> {
    let m = 2 * hw + 1;
    let cols = order + 1;
    let scale = hw.max(1) as f64;
    let mut a = faer::Mat::<f64>::zeros(m, cols);
    for r in 0..m {
        let u = (r as isize - hw as isize) as f64 / scale;
        let mut p = 1.0;
        for c in 0..cols {
            a[(r, c)] = p;
            p *= u;
        }
    }
    let u_e = (eval_offset as isize - hw as isize) as f64 / scale;
    let ata = a.transpose() * &a;
    let qr = ata.qr();
    let mut v = faer::Mat::<f64>::zeros(cols, 1);
    let inv_scale_d = scale.powi(-(deriv as i32));
    for c in deriv..cols {
        let mut fact = 1.0;
        for k in 0..deriv {
            fact *= (c - k) as f64;
        }
        v[(c, 0)] = fact * u_e.powi((c - deriv) as i32) * inv_scale_d;
    }
    let sol = qr.solve(&v);
    (0..m)
        .map(|r| (0..cols).map(|k| a[(r, k)] * sol[(k, 0)]).sum())
        .collect()
}

/// Estimate typical peak FWHM (in bins) from strong raw local maxima so Savitzky-Golay
/// derivative windows adapt automatically to sharp, critically-sampled NMR lines.
fn estimate_typical_fwhm_bins(y: &[f64], sigma: f64) -> Option<f64> {
    let n = y.len();
    let y_max = y.iter().copied().fold(0.0_f64, f64::max);
    if y_max <= 0.0 || n < 5 {
        return None;
    }
    let min_h = (6.0 * sigma).max(0.05 * y_max);
    let mut widths = Vec::new();
    for i in 1..(n - 1) {
        if y[i] >= min_h && y[i] > y[i - 1] && y[i] >= y[i + 1] {
            let half = 0.5 * y[i];
            let mut l = i;
            while l > 0 && y[l] > half {
                l -= 1;
            }
            let mut r = i;
            while r + 1 < n && y[r] > half {
                r += 1;
            }
            if y[l] <= half && y[r] <= half {
                let dl = if l < i && (y[l + 1] - y[l]).abs() > 1e-30 {
                    (i - l) as f64 - ((half - y[l]) / (y[l + 1] - y[l])).clamp(0.0, 1.0)
                } else {
                    (i - l) as f64
                };
                let dr = if r > i && (y[r - 1] - y[r]).abs() > 1e-30 {
                    (r - i) as f64 - ((half - y[r]) / (y[r - 1] - y[r])).clamp(0.0, 1.0)
                } else {
                    (r - i) as f64
                };
                widths.push((dl + dr).max(1.0));
            }
        }
    }
    if widths.is_empty() {
        None
    } else {
        Some(median(&widths))
    }
}

/// Compute smoothed signal and its 1st/2nd Savitzky-Golay derivatives in index coordinates,
/// adapting the half-width to typical peak linewidths so sharp peaks do not ring.
fn compute_sg_derivatives(
    y: &[f64],
    hw: usize,
    poly_order: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, usize) {
    let n = y.len();
    let sigma = estimate_noise_sigma(y).max(0.0);
    let max_hw = hw.max(1).min((n - 1) / 2);
    let eff_hw = match estimate_typical_fwhm_bins(y, sigma) {
        Some(fwhm_bins) if fwhm_bins < 3.0 => 1,
        Some(fwhm_bins) => ((0.55 * fwhm_bins).round() as usize).clamp(2, max_hw),
        None => max_hw,
    };
    let order = poly_order.clamp(2, (2 * eff_hw).min(5));
    let win = 2 * eff_hw + 1;

    let mut c0: Vec<Vec<f64>> = Vec::with_capacity(win);
    let mut c1: Vec<Vec<f64>> = Vec::with_capacity(win);
    let mut c2: Vec<Vec<f64>> = Vec::with_capacity(win);
    for off in 0..win {
        c0.push(compute_sg_deriv_coeffs(eff_hw, order, off, 0));
        c1.push(compute_sg_deriv_coeffs(eff_hw, order, off, 1));
        c2.push(compute_sg_deriv_coeffs(eff_hw, order, off, 2));
    }
    let c0_kernel_norm = c0[eff_hw].iter().map(|v| v * v).sum::<f64>().sqrt();
    let d2_kernel_norm = c2[eff_hw].iter().map(|v| v * v).sum::<f64>().sqrt();

    let mut y0 = vec![0.0; n];
    let mut d1 = vec![0.0; n];
    let mut d2 = vec![0.0; n];
    for i in 0..n {
        let start = i.saturating_sub(eff_hw).min(n - win);
        let off = i - start;
        let slice = &y[start..start + win];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        for k in 0..win {
            let yk = slice[k];
            s0 += c0[off][k] * yk;
            s1 += c1[off][k] * yk;
            s2 += c2[off][k] * yk;
        }
        y0[i] = s0;
        d1[i] = s1;
        d2[i] = s2;
    }
    (y0, d1, d2, c0_kernel_norm, d2_kernel_norm, eff_hw)
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    let mid = tmp.len() / 2;
    let (_, m, _) = tmp.select_nth_unstable_by(mid, f64::total_cmp);
    *m
}

/// Convert inflection-point width `w_inf` (bins) to initial FWHM (bins).
fn w_inf_to_fwhm(w_inf: f64, kind: LineshapeKind) -> f64 {
    let f_l = 3.0_f64.sqrt();
    let f_g = (2.0 * LN_2).sqrt();
    match kind {
        LineshapeKind::Lorentzian => f_l * w_inf,
        LineshapeKind::Gaussian => f_g * w_inf,
        LineshapeKind::PseudoVoigt => (0.85 * f_l + 0.15 * f_g) * w_inf,
    }
}

/// Measure inflection width `w_inf` in bins around apex `center` using `d2` zero crossings
/// (or nearest `d2` local maxima when overlapping neighbors keep `d2 < 0`).
fn measure_inflection_width(d2: &[f64], center: f64) -> f64 {
    let n = d2.len();
    let idx = (center.round() as isize).clamp(1, (n - 2) as isize) as usize;

    let mut left_pos = 0.0_f64;
    let mut left_zero = false;
    for i in (1..=idx).rev() {
        if d2[i - 1] >= 0.0 && d2[i] < 0.0 {
            let denom = d2[i - 1] - d2[i];
            let frac = if denom.abs() > 1e-30 {
                (-d2[i] / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            left_pos = i as f64 - frac;
            left_zero = true;
            break;
        }
        if i < idx && d2[i] >= d2[i - 1] && d2[i] > d2[i + 1] {
            left_pos = i as f64;
            break;
        }
    }

    let mut right_pos = (n - 1) as f64;
    let mut right_zero = false;
    for i in idx..(n - 1) {
        if d2[i] < 0.0 && d2[i + 1] >= 0.0 {
            let denom = d2[i + 1] - d2[i];
            let frac = if denom.abs() > 1e-30 {
                (-d2[i] / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            right_pos = i as f64 + frac;
            right_zero = true;
            break;
        }
        if i > idx && d2[i] > d2[i - 1] && d2[i] >= d2[i + 1] {
            right_pos = i as f64;
            break;
        }
    }

    let dl = (center - left_pos).max(0.5);
    let dr = (right_pos - center).max(0.5);
    match (left_zero, right_zero) {
        (true, true) => dl + dr,
        (true, false) => 2.0 * dl.min(dr * 1.25),
        (false, true) => 2.0 * dr.min(dl * 1.25),
        (false, false) => dl + dr,
    }
}

/// Internal candidate detected during GSD before final `FittedPeak` assembly.
struct RawPeak {
    center_bin: f64,
    height: f64,
    fwhm_bins: f64,
    is_shoulder: bool,
}

/// Compute topographic prominence of a local maximum at `apex` in `y0`:
/// height above the higher of the minimum valleys reached before encountering a taller peak.
fn peak_prominence(y0: &[f64], apex: usize) -> f64 {
    let h = y0[apex];
    let mut left_min = h;
    for i in (0..apex).rev() {
        left_min = left_min.min(y0[i]);
        if y0[i] > h {
            break;
        }
    }
    let mut right_min = h;
    for &v in &y0[(apex + 1)..] {
        right_min = right_min.min(v);
        if v > h {
            break;
        }
    }
    h - left_min.max(right_min)
}

/// Detect resolved maxima (`d1` `+ -> -` zero crossings with `d2 < 0`) and optional
/// hidden inflection shoulders (unmatched negative `d2` local minima).
#[allow(clippy::too_many_arguments)]
fn detect_raw_peaks(
    y: &[f64],
    y0: &[f64],
    d1: &[f64],
    d2: &[f64],
    c0_kernel_norm: f64,
    d2_kernel_norm: f64,
    eff_hw: usize,
    opts: &GsdOptions,
) -> Vec<RawPeak> {
    let n = y.len();
    let y_max = y0.iter().copied().fold(0.0_f64, f64::max);
    if y_max <= 0.0 {
        return Vec::new();
    }
    let sigma = estimate_noise_sigma(y).max(0.0);
    let sigma_y0 = sigma * c0_kernel_norm;
    let base = median(y0).max(0.0);
    let threshold = (base + opts.snr_threshold * sigma).max(opts.min_max_ratio * y_max);
    let min_prom = 3.5 * sigma_y0;

    let mut raw = Vec::new();
    let mut resolved_indices: Vec<usize> = Vec::new();

    for i in 1..(n - 1) {
        if d1[i - 1] >= 0.0 && d1[i] < 0.0 {
            let denom = d1[i - 1] - d1[i];
            let frac = if denom.abs() > 1e-30 {
                (d1[i - 1] / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let center = (i - 1) as f64 + frac;
            let apex = if y0[i - 1] >= y0[i] { i - 1 } else { i };
            if d2[apex] < 0.0 && y0[apex] >= threshold && peak_prominence(y0, apex) >= min_prom {
                let w_inf = measure_inflection_width(d2, center);
                let fwhm = w_inf_to_fwhm(w_inf, opts.lineshape).clamp(1.0, (n as f64) * 0.25);
                let height = y[apex].max(y0[apex]).max(1e-12);
                resolved_indices.push(apex);
                raw.push(RawPeak {
                    center_bin: center,
                    height,
                    fwhm_bins: fwhm,
                    is_shoulder: false,
                });
            }
        }
    }

    if opts.detect_shoulders {
        append_shoulders(
            y0,
            d2,
            d2_kernel_norm,
            eff_hw,
            sigma,
            threshold,
            opts,
            &resolved_indices,
            &mut raw,
        );
    }

    raw
}

#[allow(clippy::too_many_arguments)]
fn append_shoulders(
    y0: &[f64],
    d2: &[f64],
    d2_kernel_norm: f64,
    eff_hw: usize,
    sigma_y: f64,
    threshold: f64,
    opts: &GsdOptions,
    resolved_indices: &[usize],
    raw: &mut Vec<RawPeak>,
) {
    let n = y0.len();
    let max_neg_d2 = d2.iter().map(|&v| (-v).max(0.0)).fold(0.0_f64, f64::max);
    let sigma_d2 = (sigma_y * d2_kernel_norm).max(estimate_noise_sigma(d2) * 0.5);
    let d2_floor = (4.0 * sigma_d2).max(2e-3 * max_neg_d2);
    let min_sep = eff_hw.clamp(2, 6);

    for i in 2..(n - 2) {
        if d2[i] >= 0.0 || d2[i] >= d2[i - 1] || d2[i] > d2[i + 1] {
            continue;
        }
        if -d2[i] < d2_floor || y0[i] < threshold {
            continue;
        }
        // Reject tiny negative SG ringing ripples on distant tails: a genuine shoulder
        // must have meaningful negative curvature relative to adjacent d2 maxima.
        let near_resolved = resolved_indices.iter().any(|&r| {
            if r.abs_diff(i) <= min_sep {
                return true;
            }
            let (lo, hi) = if r < i { (r, i) } else { (i, r) };
            let barrier = d2[lo..=hi]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            (barrier - d2[i]) < (0.12 * (-d2[i])).max(3.0 * sigma_d2)
        });
        if near_resolved {
            continue;
        }
        // Require a local negative prominence on BOTH sides of `i` in `d2` (filters ringing).
        let left_max = d2[i.saturating_sub(min_sep * 2)..i]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let right_max = d2[(i + 1)..=(i + min_sep * 2).min(n - 1)]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let prom = (left_max - d2[i]).min(right_max - d2[i]);
        if prom < (0.10 * (-d2[i])).max(2.5 * sigma_d2) {
            continue;
        }

        let delta = crate::peaks::apex_offset(-d2[i - 1], -d2[i], -d2[i + 1]);
        let center = i as f64 + delta;
        let w_inf = measure_inflection_width(d2, center);
        let fwhm = w_inf_to_fwhm(w_inf, opts.lineshape).clamp(1.0, (n as f64) * 0.25);

        let mut tail_sum = 0.0;
        let eta_init = initial_eta(opts.lineshape);
        for p in raw.iter().filter(|p| !p.is_shoulder) {
            let u = 2.0 * (center - p.center_bin) / p.fwhm_bins;
            let u2 = u * u;
            tail_sum += p.height * (eta_init / (1.0 + u2) + (1.0 - eta_init) * (-LN_2 * u2).exp());
        }
        let height = (y0[i] - tail_sum).clamp(0.15 * y0[i], y0[i]).max(1e-12);
        raw.push(RawPeak {
            center_bin: center,
            height,
            fwhm_bins: fwhm,
            is_shoulder: true,
        });
    }
}

fn initial_eta(kind: LineshapeKind) -> f64 {
    match kind {
        LineshapeKind::Lorentzian => 1.0,
        LineshapeKind::Gaussian => 0.0,
        LineshapeKind::PseudoVoigt => 0.85,
    }
}

/// Detect resolved resonance peaks and overlapping shoulders via Savitzky-Golay GSD.
pub fn gsd_detect_peaks(sig: &Signal1D, opts: &GsdOptions) -> Result<Vec<FittedPeak>, String> {
    let y = validate_spectrum(sig, opts)?;
    let n = y.len();
    let (y0, d1, d2, c0_norm, d2_norm, eff_hw) =
        compute_sg_derivatives(&y, opts.sg_half_width, opts.poly_order);
    let mut raw = detect_raw_peaks(&y, &y0, &d1, &d2, c0_norm, d2_norm, eff_hw, opts);
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    if opts.max_peaks > 0 && raw.len() > opts.max_peaks {
        raw.sort_by(|a, b| b.height.total_cmp(&a.height));
        raw.truncate(opts.max_peaks);
    }
    raw.sort_by(|a, b| a.center_bin.total_cmp(&b.center_bin));

    let axis = &sig.meta.axis;
    let bin_ppm = axis.bin_width_ppm(n);
    let bin_hz = axis.bin_width_hz(n);
    let eta = initial_eta(opts.lineshape);

    let mut peaks: Vec<FittedPeak> = raw
        .into_iter()
        .map(|p| {
            let fwhm_ppm = p.fwhm_bins * bin_ppm;
            let fwhm_hz = p.fwhm_bins * bin_hz;
            FittedPeak {
                ppm: axis.ppm_at(p.center_bin, n),
                hz: axis.hz_at(p.center_bin, n),
                height: p.height,
                fwhm_ppm,
                fwhm_hz,
                lorentzian_fraction: eta,
                area: FittedPeak::analytical_area(p.height, fwhm_ppm, eta),
                kind: opts.lineshape,
                is_shoulder: p.is_shoulder,
                is_broad: false,
                label: None,
            }
        })
        .collect();

    flag_broad_peaks(&mut peaks);
    Ok(peaks)
}

fn flag_broad_peaks(peaks: &mut [FittedPeak]) {
    if peaks.len() < 2 {
        return;
    }
    let widths: Vec<f64> = peaks.iter().map(|p| p.fwhm_hz).collect();
    let med = median(&widths);
    if med > 0.0 {
        for p in peaks.iter_mut() {
            p.is_broad = p.fwhm_hz > 5.0 * med;
        }
    }
}

/// Internal peak parameters in normalized cluster coordinates for well-conditioned LM solves.
#[derive(Clone)]
struct ClusterPeak {
    h: f64,
    x0: f64,
    gamma: f64,
    eta: f64,
    x0_init: f64,
    gamma_init: f64,
    is_shoulder: bool,
}

struct PeakCluster {
    win_start: usize,
    win_end: usize,
    peaks: Vec<ClusterPeak>,
}

/// Group peaks whose `[x0 - 6*FWHM, x0 + 6*FWHM]` windows overlap into disjoint clusters,
/// splitting oversized clusters (`> 20` peaks) at the deepest valley to bound LM matrix size.
fn build_clusters(peaks: &[FittedPeak], y: &[f64], sig: &Signal1D) -> Vec<PeakCluster> {
    let n = y.len();
    let axis = &sig.meta.axis;
    let first_ppm = axis.index_to_ppm(0, n);
    let step = axis.bin_width_ppm(n);

    let mut items: Vec<(usize, usize, ClusterPeak)> = peaks
        .iter()
        .map(|p| {
            let x0 = ((first_ppm - p.ppm) / step).clamp(0.0, (n - 1) as f64);
            let gamma = (p.fwhm_ppm / step).max(1.0);
            let pad = (6.0 * gamma).ceil().max(8.0) as usize;
            let lo = (x0.floor() as usize).saturating_sub(pad);
            let hi = ((x0.ceil() as usize) + pad).min(n - 1);
            (
                lo,
                hi,
                ClusterPeak {
                    h: p.height.max(1e-12),
                    x0,
                    gamma,
                    eta: p.lorentzian_fraction.clamp(0.0, 1.0),
                    x0_init: x0,
                    gamma_init: gamma,
                    is_shoulder: p.is_shoulder,
                },
            )
        })
        .collect();
    items.sort_by(|a, b| a.2.x0.total_cmp(&b.2.x0));

    let mut merged: Vec<PeakCluster> = Vec::new();
    for (lo, hi, cp) in items {
        if let Some(last) = merged.last_mut()
            && lo <= last.win_end
        {
            last.win_end = last.win_end.max(hi);
            last.peaks.push(cp);
            continue;
        }
        merged.push(PeakCluster {
            win_start: lo,
            win_end: hi,
            peaks: vec![cp],
        });
    }

    let mut out = Vec::with_capacity(merged.len());
    for cluster in merged {
        split_large_cluster(cluster, y, &mut out);
    }
    out
}

fn split_large_cluster(cluster: PeakCluster, y: &[f64], out: &mut Vec<PeakCluster>) {
    const MAX_CLUSTER_PEAKS: usize = 20;
    if cluster.peaks.len() <= MAX_CLUSTER_PEAKS {
        out.push(cluster);
        return;
    }
    let mid = cluster.peaks.len() / 2;
    let search_lo = mid.saturating_sub(4).max(1);
    let search_hi = (mid + 4).min(cluster.peaks.len() - 1);
    let mut best_split = mid;
    let mut best_valley = f64::INFINITY;
    let mut best_cut_idx = 0usize;

    for s in search_lo..=search_hi {
        let a = cluster.peaks[s - 1].x0.round() as usize;
        let b = cluster.peaks[s].x0.round() as usize;
        let (lo, hi) = (a.min(b), a.max(b).min(y.len() - 1));
        if let Some((idx, &val)) = y[lo..=hi]
            .iter()
            .enumerate()
            .min_by(|x, z| x.1.total_cmp(z.1))
            && val < best_valley
        {
            best_valley = val;
            best_split = s;
            best_cut_idx = lo + idx;
        }
    }

    let mut left_peaks = cluster.peaks;
    let right_peaks = left_peaks.split_off(best_split);
    let left = PeakCluster {
        win_start: cluster.win_start,
        win_end: best_cut_idx.max(cluster.win_start + 1),
        peaks: left_peaks,
    };
    let right = PeakCluster {
        win_start: best_cut_idx.min(cluster.win_end.saturating_sub(1)),
        win_end: cluster.win_end,
        peaks: right_peaks,
    };
    split_large_cluster(left, y, out);
    split_large_cluster(right, y, out);
}

fn eval_cluster_model(
    peaks: &[ClusterPeak],
    win_start: usize,
    m: usize,
    kind: LineshapeKind,
    out: &mut [f64],
) {
    out.fill(0.0);
    for p in peaks {
        let eta = match kind {
            LineshapeKind::Lorentzian => 1.0,
            LineshapeKind::Gaussian => 0.0,
            LineshapeKind::PseudoVoigt => p.eta,
        };
        let inv_g = 2.0 / p.gamma;
        for (idx, slot) in out.iter_mut().enumerate().take(m) {
            let u = ((win_start + idx) as f64 - p.x0) * inv_g;
            let u2 = u * u;
            let l0 = 1.0 / (1.0 + u2);
            let g0 = (-LN_2 * u2).exp();
            *slot += p.h * (eta * l0 + (1.0 - eta) * g0);
        }
    }
}

fn solve_normal_equations(a: &faer::Mat<f64>, g: &faer::Mat<f64>) -> Option<Vec<f64>> {
    let p = g.nrows();
    let sol = match a.llt(Side::Lower) {
        Ok(llt) => llt.solve(g),
        Err(_) => a.qr().solve(g),
    };
    let mut step = Vec::with_capacity(p);
    for j in 0..p {
        let v = sol[(j, 0)];
        if !v.is_finite() {
            return None;
        }
        step.push(v);
    }
    Some(step)
}

/// Optimize all peaks in one cluster via damped Levenberg-Marquardt with exact analytical Jacobian.
fn fit_cluster_lm(cluster: &mut PeakCluster, y_full: &[f64], opts: &GsdOptions) -> usize {
    let m = cluster.win_end - cluster.win_start + 1;
    let k_peaks = cluster.peaks.len();
    let p_per_peak = match opts.lineshape {
        LineshapeKind::PseudoVoigt => 4,
        LineshapeKind::Lorentzian | LineshapeKind::Gaussian => 3,
    };
    let p_total = k_peaks * p_per_peak;
    if m == 0 || p_total == 0 {
        return 0;
    }

    let y_win = &y_full[cluster.win_start..=cluster.win_end];
    let y_scale = y_win
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let y_norm: Vec<f64> = y_win.iter().map(|&v| v / y_scale).collect();
    for pk in &mut cluster.peaks {
        pk.h = (pk.h / y_scale).clamp(1e-6, 10.0);
    }

    let mut y_hat = vec![0.0; m];
    eval_cluster_model(
        &cluster.peaks,
        cluster.win_start,
        m,
        opts.lineshape,
        &mut y_hat,
    );
    let mut rss: f64 = y_norm
        .iter()
        .zip(y_hat.iter())
        .map(|(yi, yh)| (yi - yh).powi(2))
        .sum();

    let mut lambda = 1e-2_f64;
    let mut iters = 0usize;
    let mut trial_hat = vec![0.0; m];

    for _ in 0..opts.max_iter.max(1) {
        iters += 1;
        let (jtj, jtr) = accumulate_normal_equations(
            &cluster.peaks,
            cluster.win_start,
            &y_norm,
            &y_hat,
            opts.lineshape,
            p_per_peak,
        );

        let mut accepted = false;
        for _ in 0..8 {
            let mut a = jtj.clone();
            for j in 0..p_total {
                let d = a[(j, j)].abs().max(1e-8);
                a[(j, j)] += lambda * d;
            }
            let Some(step) = solve_normal_equations(&a, &jtr) else {
                lambda = (lambda * 10.0).min(1e12);
                continue;
            };
            let trial = apply_clamped_step(
                &cluster.peaks,
                &step,
                cluster.win_start,
                cluster.win_end,
                opts.lineshape,
                p_per_peak,
            );
            eval_cluster_model(&trial, cluster.win_start, m, opts.lineshape, &mut trial_hat);
            let trial_rss: f64 = y_norm
                .iter()
                .zip(trial_hat.iter())
                .map(|(yi, yh)| (yi - yh).powi(2))
                .sum();

            if trial_rss.is_finite() && trial_rss < rss {
                let rel_improv = (rss - trial_rss) / rss.max(1e-30);
                cluster.peaks = trial;
                std::mem::swap(&mut y_hat, &mut trial_hat);
                rss = trial_rss;
                lambda = (lambda / 3.0).max(1e-12);
                accepted = true;
                if rel_improv < 1e-9 {
                    for pk in &mut cluster.peaks {
                        pk.h *= y_scale;
                    }
                    return iters;
                }
                break;
            }
            lambda = (lambda * 5.0).min(1e12);
        }
        if !accepted {
            break;
        }
    }

    for pk in &mut cluster.peaks {
        pk.h *= y_scale;
    }
    iters
}

fn accumulate_normal_equations(
    peaks: &[ClusterPeak],
    win_start: usize,
    y_norm: &[f64],
    y_hat: &[f64],
    kind: LineshapeKind,
    p_per_peak: usize,
) -> (faer::Mat<f64>, faer::Mat<f64>) {
    let p_total = peaks.len() * p_per_peak;
    let mut jtj = faer::Mat::<f64>::zeros(p_total, p_total);
    let mut jtr = faer::Mat::<f64>::zeros(p_total, 1);
    let mut row = vec![0.0_f64; p_total];

    for (i, (&yi, &yh)) in y_norm.iter().zip(y_hat.iter()).enumerate() {
        let x = (win_start + i) as f64;
        let res = yi - yh;
        for (k, pk) in peaks.iter().enumerate() {
            let eta = match kind {
                LineshapeKind::Lorentzian => 1.0,
                LineshapeKind::Gaussian => 0.0,
                LineshapeKind::PseudoVoigt => pk.eta,
            };
            let u = 2.0 * (x - pk.x0) / pk.gamma;
            let u2 = u * u;
            let l0 = 1.0 / (1.0 + u2);
            let g0 = (-LN_2 * u2).exp();
            let t = eta * l0 * l0 + (1.0 - eta) * LN_2 * g0;
            let base = k * p_per_peak;
            row[base] = eta * l0 + (1.0 - eta) * g0;
            row[base + 1] = (4.0 * pk.h * u / pk.gamma) * t;
            row[base + 2] = (2.0 * pk.h * u2 / pk.gamma) * t;
            if p_per_peak == 4 {
                row[base + 3] = pk.h * (l0 - g0);
            }
        }
        for a in 0..p_total {
            let ja = row[a];
            jtr[(a, 0)] += ja * res;
            for b in a..p_total {
                jtj[(a, b)] += ja * row[b];
            }
        }
    }
    for a in 0..p_total {
        for b in 0..a {
            jtj[(a, b)] = jtj[(b, a)];
        }
    }
    (jtj, jtr)
}

fn apply_clamped_step(
    peaks: &[ClusterPeak],
    step: &[f64],
    win_start: usize,
    win_end: usize,
    kind: LineshapeKind,
    p_per_peak: usize,
) -> Vec<ClusterPeak> {
    let win_len = (win_end - win_start + 1) as f64;
    peaks
        .iter()
        .enumerate()
        .map(|(k, pk)| {
            let base = k * p_per_peak;
            let max_shift = (1.5 * pk.gamma_init).max(3.0);
            let lo_x = (pk.x0_init - max_shift).max(win_start as f64);
            let hi_x = (pk.x0_init + max_shift).min(win_end as f64);
            let gamma_max = (50.0 * pk.gamma_init).min(win_len).max(2.0);
            let eta = if p_per_peak == 4 {
                (pk.eta + step[base + 3]).clamp(0.0, 1.0)
            } else {
                match kind {
                    LineshapeKind::Lorentzian => 1.0,
                    LineshapeKind::Gaussian => 0.0,
                    LineshapeKind::PseudoVoigt => pk.eta,
                }
            };
            ClusterPeak {
                h: (pk.h + step[base]).clamp(1e-6, 10.0),
                x0: (pk.x0 + step[base + 1]).clamp(lo_x, hi_x),
                gamma: (pk.gamma + step[base + 2]).clamp(0.5, gamma_max),
                eta,
                x0_init: pk.x0_init,
                gamma_init: pk.gamma_init,
                is_shoulder: pk.is_shoulder,
            }
        })
        .collect()
}

/// Perform full Global Spectral Deconvolution (GSD) followed by clustered Levenberg-Marquardt
/// lineshape fitting, returning fitted component peaks, reconstructed sum curve, residual,
/// and global goodness-of-fit statistics (`R²`, `RMSE`, reduced `χ²`).
pub fn deconvolve_1d(sig: &Signal1D, opts: &GsdOptions) -> Result<DeconvResult, String> {
    let y = validate_spectrum(sig, opts)?;
    let n = y.len();
    let initial = gsd_detect_peaks(sig, opts)?;
    if initial.is_empty() {
        let rmse = (y.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
        return Ok(DeconvResult {
            peaks: Vec::new(),
            sum_curve: vec![0.0; n],
            residual: y,
            r_squared: 0.0,
            rmse,
            reduced_chi2: 0.0,
            iterations: 0,
        });
    }

    let mut clusters = build_clusters(&initial, &y, sig);
    let mut total_iters = 0usize;
    for cl in &mut clusters {
        total_iters += fit_cluster_lm(cl, &y, opts);
    }

    let axis = &sig.meta.axis;
    let bin_ppm = axis.bin_width_ppm(n);
    let bin_hz = axis.bin_width_hz(n);
    let mut fitted: Vec<FittedPeak> = Vec::with_capacity(initial.len());
    for cl in clusters {
        for pk in cl.peaks {
            let fwhm_ppm = pk.gamma * bin_ppm;
            let fwhm_hz = pk.gamma * bin_hz;
            fitted.push(FittedPeak {
                ppm: axis.ppm_at(pk.x0, n),
                hz: axis.hz_at(pk.x0, n),
                height: pk.h,
                fwhm_ppm,
                fwhm_hz,
                lorentzian_fraction: pk.eta,
                area: FittedPeak::analytical_area(pk.h, fwhm_ppm, pk.eta),
                kind: opts.lineshape,
                is_shoulder: pk.is_shoulder,
                is_broad: false,
                label: None,
            });
        }
    }
    let y_max = y.iter().copied().fold(0.0_f64, f64::max);
    let sigma = estimate_noise_sigma(&y);
    let min_fitted_h = (opts.min_max_ratio * y_max).max(2.0 * sigma);
    fitted.retain(|p| p.height >= min_fitted_h && p.area > 0.0);
    fitted.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));
    flag_broad_peaks(&mut fitted);

    let x_ppm = sig.x_axis_ppm();
    let mut sum_curve = vec![0.0_f64; n];
    for pk in &fitted {
        for (slot, &xp) in sum_curve.iter_mut().zip(x_ppm.iter()) {
            *slot += pk.evaluate_at_ppm(xp);
        }
    }

    let residual: Vec<f64> = y
        .iter()
        .zip(sum_curve.iter())
        .map(|(&yi, &si)| yi - si)
        .collect();
    let rss: f64 = residual.iter().map(|r| r * r).sum();
    let mean_y = y.iter().sum::<f64>() / n as f64;
    let tss: f64 = y.iter().map(|&yi| (yi - mean_y).powi(2)).sum();
    let r_squared = if tss > 1e-30 { 1.0 - rss / tss } else { 1.0 };
    let rmse = (rss / n as f64).sqrt();
    let p_per_peak = match opts.lineshape {
        LineshapeKind::PseudoVoigt => 4,
        LineshapeKind::Lorentzian | LineshapeKind::Gaussian => 3,
    };
    let dof = n.saturating_sub(fitted.len() * p_per_peak).max(1) as f64;
    let reduced_chi2 = if sigma > 1e-12 {
        rss / (dof * sigma * sigma)
    } else {
        0.0
    };

    Ok(DeconvResult {
        peaks: fitted,
        sum_curve,
        residual,
        r_squared,
        rmse,
        reduced_chi2,
        iterations: total_iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta};
    use num_complex::Complex64;

    fn make_voigt_spectrum(
        n: usize,
        specs: &[(f64, f64, f64, f64)], // (ppm, height, fwhm_ppm, eta)
    ) -> Signal1D {
        let axis = AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 5000.0, // 10 ppm
            offset_ppm: None,
            carrier_ppm: 5.0,
        };
        let x = axis.ppm_axis(n);
        let data: Vec<Complex64> = x
            .iter()
            .map(|&ppm| {
                let mut val = 0.0;
                for &(c, h, fwhm, eta) in specs {
                    let u = 2.0 * (ppm - c) / fwhm;
                    let u2 = u * u;
                    val += h * (eta / (1.0 + u2) + (1.0 - eta) * (-LN_2 * u2).exp());
                }
                Complex64::new(val, 0.0)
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
    fn gsd_and_voigt_lm_resolve_overlapping_doublet_accurately() {
        // Two overlapping Pseudo-Voigt peaks separated by 0.045 ppm (~1.12x FWHM)
        let specs = [(3.720, 10.0, 0.040, 0.80), (3.675, 8.5, 0.040, 0.80)];
        let sig = make_voigt_spectrum(2048, &specs);
        let opts = GsdOptions {
            sg_half_width: 3,
            lineshape: LineshapeKind::PseudoVoigt,
            ..Default::default()
        };
        let res = deconvolve_1d(&sig, &opts).unwrap();
        assert_eq!(res.peaks.len(), 2, "peaks: {:?}", res.peaks);
        assert!(res.r_squared > 0.9999, "R2={}", res.r_squared);

        for (fitted, &(true_ppm, true_h, true_fwhm, true_eta)) in res.peaks.iter().zip(specs.iter())
        {
            let true_area = FittedPeak::analytical_area(true_h, true_fwhm, true_eta);
            assert!(
                (fitted.ppm - true_ppm).abs() < 0.002,
                "ppm {} vs {true_ppm}",
                fitted.ppm
            );
            assert!(
                (fitted.area - true_area).abs() / true_area < 0.01,
                "area {} vs {true_area}",
                fitted.area
            );
        }
    }

    #[test]
    fn gsd_detects_hidden_inflection_shoulder_and_recovers_components() {
        // True monotonic inflection shoulder: raw trace has ONLY ONE local maximum,
        // while d2 reveals the hidden shoulder at 3.962 ppm on the flank of 4.000 ppm.
        let specs = [(4.000, 10.0, 0.060, 1.0), (3.962, 2.5, 0.035, 1.0)];
        let sig = make_voigt_spectrum(2048, &specs);
        let raw_y = sig.real();
        let raw_maxima = (1..(raw_y.len() - 1))
            .filter(|&i| raw_y[i] > 0.1 && raw_y[i] > raw_y[i - 1] && raw_y[i] >= raw_y[i + 1])
            .count();
        assert_eq!(
            raw_maxima, 1,
            "setup must have a single monotonic-flank shoulder"
        );

        let opts = GsdOptions {
            sg_half_width: 3,
            lineshape: LineshapeKind::Lorentzian,
            detect_shoulders: true,
            ..Default::default()
        };
        let detected = gsd_detect_peaks(&sig, &opts).unwrap();
        assert_eq!(detected.len(), 2, "detected: {detected:?}");
        assert!(
            detected.iter().any(|p| p.is_shoulder),
            "expected hidden shoulder flag: {detected:?}"
        );

        let res = deconvolve_1d(&sig, &opts).unwrap();
        assert_eq!(res.peaks.len(), 2);
        assert!(res.r_squared > 0.9995, "R2={}", res.r_squared);
        for (fitted, &(true_ppm, true_h, true_fwhm, _)) in res.peaks.iter().zip(specs.iter()) {
            let true_area = FittedPeak::analytical_area(true_h, true_fwhm, 1.0);
            assert!(
                (fitted.ppm - true_ppm).abs() < 0.002,
                "ppm {} vs {true_ppm}",
                fitted.ppm
            );
            assert!(
                (fitted.area - true_area).abs() / true_area < 0.01,
                "area {} vs {true_area}",
                fitted.area
            );
        }
    }

    #[test]
    fn rejects_time_domain_and_handles_gaussian_lineshape() {
        let specs = [(5.000, 6.0, 0.050, 0.0)];
        let mut sig = make_voigt_spectrum(1024, &specs);
        let opts = GsdOptions {
            lineshape: LineshapeKind::Gaussian,
            ..Default::default()
        };
        let res = deconvolve_1d(&sig, &opts).unwrap();
        assert_eq!(res.peaks.len(), 1);
        assert!((res.peaks[0].ppm - 5.0).abs() < 0.001);
        assert!((res.peaks[0].fwhm_ppm - 0.050).abs() < 0.001);
        assert!(res.r_squared > 0.9999);

        sig.domain = Domain::Time;
        assert!(deconvolve_1d(&sig, &opts).is_err());
    }

    #[test]
    fn flags_broad_peaks_and_computes_reduced_chi2_on_noisy_spectrum() {
        let specs = [
            (7.20, 8.0, 0.020, 1.0),
            (5.00, 3.0, 0.200, 1.0), // 10x wider broad peak (e.g. OH/NH)
            (2.10, 9.0, 0.020, 1.0),
            (1.20, 7.0, 0.020, 1.0),
        ];
        let mut sig = make_voigt_spectrum(2048, &specs);
        sig = crate::multiscan::add_complex_noise(&sig, 0.04, 42);
        let res = deconvolve_1d(&sig, &GsdOptions::default()).unwrap();
        assert_eq!(res.peaks.len(), 4, "peaks={:?}", res.peaks);
        let broad = res
            .peaks
            .iter()
            .find(|p| (p.ppm - 5.0).abs() < 0.05)
            .expect("missing broad peak");
        assert!(broad.is_broad, "expected broad peak flag: {broad:?}");
        assert!(
            res.reduced_chi2 > 0.5 && res.reduced_chi2 < 2.5,
            "reduced_chi2={}",
            res.reduced_chi2
        );
    }
}
