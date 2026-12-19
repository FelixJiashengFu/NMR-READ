use nmr_core::Signal1D;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Apply 0th-order (`phi0_deg`) and 1st-order (`phi1_deg`) phase correction around `pivot_frac` (0..1).
pub fn phase_correct(sig: &Signal1D, phi0_deg: f64, phi1_deg: f64, pivot_frac: f64) -> Signal1D {
    let n = sig.len();
    if n == 0 {
        return sig.clone();
    }
    let p0 = phi0_deg * PI / 180.0;
    let p1 = phi1_deg * PI / 180.0;
    let piv = pivot_frac.clamp(0.0, 1.0);
    let denom = (n - 1).max(1) as f64;

    let mut out = sig.clone();
    for (i, c) in out.data.iter_mut().enumerate() {
        let frac = (i as f64 / denom) - piv;
        let angle = -(p0 + p1 * frac);
        *c *= Complex64::from_polar(1.0, angle);
    }
    out
}

/// Resynchronize the unit-magnitude phasor from exact trigonometry every 1,024 samples
/// so accumulated floating-point drift stays negligible even on 65,536+ point spectra.
const PHASOR_RESYNC_INTERVAL: usize = 1024;

#[inline]
fn finalize_entropy_score(sum_d: f64, sum_d_ln_d: f64, total_energy: f64, neg_energy: f64) -> f64 {
    let entropy = if sum_d > 1e-18 {
        sum_d.ln() - sum_d_ln_d / sum_d
    } else if sum_d > 0.0 {
        (sum_d * 1e-18_f64.ln() - sum_d_ln_d) / 1e-18
    } else {
        0.0
    };
    let neg_ratio = neg_energy / total_energy.max(1e-18);
    entropy + 1000.0 * neg_ratio
}

/// Single-pass, allocation-free entropy and negative-lobe scorer for a constant
/// zero-order phase `p0_deg` applied to `data`.
fn score_zero_order_fused(data: &[Complex64], p0_deg: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let (sin_neg_p0, cos_neg_p0) = (-p0_deg * PI / 180.0).sin_cos();

    let c0 = data[0];
    let mut prev_re = c0.re * cos_neg_p0 - c0.im * sin_neg_p0;
    let sq0 = prev_re * prev_re;
    let mut total_energy = sq0;
    let mut neg_energy = if prev_re < 0.0 { sq0 } else { 0.0 };
    let mut sum_d = 0.0_f64;
    let mut sum_d_ln_d = 0.0_f64;

    for c in &data[1..] {
        let re = c.re * cos_neg_p0 - c.im * sin_neg_p0;
        let sq = re * re;
        total_energy += sq;
        if re < 0.0 {
            neg_energy += sq;
        }
        let d = (re - prev_re).abs();
        if d > 0.0 {
            sum_d += d;
            sum_d_ln_d += d * d.ln();
        }
        prev_re = re;
    }

    finalize_entropy_score(sum_d, sum_d_ln_d, total_energy, neg_energy)
}

/// Single-pass, allocation-free entropy and negative-lobe scorer using a unit-magnitude
/// phasor recurrence with periodic resynchronization every `PHASOR_RESYNC_INTERVAL` samples.
fn score_phase_fused(data: &[Complex64], p0_deg: f64, p1_deg: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    if p1_deg == 0.0 {
        return score_zero_order_fused(data, p0_deg);
    }

    let n = data.len();
    let p0_rad = p0_deg * PI / 180.0;
    let p1_rad = p1_deg * PI / 180.0;
    let denom = (n - 1).max(1) as f64;

    let start_angle = -(p0_rad - 0.5 * p1_rad);
    let step_angle = -p1_rad / denom;

    let (mut w_im, mut w_re) = start_angle.sin_cos();
    let (dw_im, dw_re) = step_angle.sin_cos();

    let c0 = data[0];
    let mut prev_re = c0.re * w_re - c0.im * w_im;
    let sq0 = prev_re * prev_re;
    let mut total_energy = sq0;
    let mut neg_energy = if prev_re < 0.0 { sq0 } else { 0.0 };
    let mut sum_d = 0.0_f64;
    let mut sum_d_ln_d = 0.0_f64;

    let next_re = w_re * dw_re - w_im * dw_im;
    let next_im = w_re * dw_im + w_im * dw_re;
    w_re = next_re;
    w_im = next_im;

    let first_chunk_end = n.min(PHASOR_RESYNC_INTERVAL);
    for c in &data[1..first_chunk_end] {
        let re = c.re * w_re - c.im * w_im;
        let sq = re * re;
        total_energy += sq;
        if re < 0.0 {
            neg_energy += sq;
        }
        let d = (re - prev_re).abs();
        if d > 0.0 {
            sum_d += d;
            sum_d_ln_d += d * d.ln();
        }
        prev_re = re;

        let nre = w_re * dw_re - w_im * dw_im;
        let nim = w_re * dw_im + w_im * dw_re;
        w_re = nre;
        w_im = nim;
    }

    let mut chunk_start = first_chunk_end;
    while chunk_start < n {
        let angle = -(p0_rad + p1_rad * (chunk_start as f64 / denom - 0.5));
        (w_im, w_re) = angle.sin_cos();

        let chunk_end = (chunk_start + PHASOR_RESYNC_INTERVAL).min(n);
        for c in &data[chunk_start..chunk_end] {
            let re = c.re * w_re - c.im * w_im;
            let sq = re * re;
            total_energy += sq;
            if re < 0.0 {
                neg_energy += sq;
            }
            let d = (re - prev_re).abs();
            if d > 0.0 {
                sum_d += d;
                sum_d_ln_d += d * d.ln();
            }
            prev_re = re;

            let nre = w_re * dw_re - w_im * dw_im;
            let nim = w_re * dw_im + w_im * dw_re;
            w_re = nre;
            w_im = nim;
        }
        chunk_start = chunk_end;
    }

    finalize_entropy_score(sum_d, sum_d_ln_d, total_energy, neg_energy)
}

/// Rotate `src` by first-order phase `p1_deg` around pivot 0.5 into `dst` using a
/// periodically resynchronized unit-magnitude phasor recurrence.
fn rotate_first_order_into(src: &[Complex64], p1_deg: f64, dst: &mut [Complex64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let p1_rad = p1_deg * PI / 180.0;
    let denom = (n - 1).max(1) as f64;
    let step_angle = -p1_rad / denom;
    let (dw_im, dw_re) = step_angle.sin_cos();

    let mut chunk_start = 0;
    while chunk_start < n {
        let angle = -p1_rad * (chunk_start as f64 / denom - 0.5);
        let (mut w_im, mut w_re) = angle.sin_cos();

        let chunk_end = (chunk_start + PHASOR_RESYNC_INTERVAL).min(n);
        for (c, out) in src[chunk_start..chunk_end]
            .iter()
            .zip(&mut dst[chunk_start..chunk_end])
        {
            out.re = c.re * w_re - c.im * w_im;
            out.im = c.re * w_im + c.im * w_re;

            let nre = w_re * dw_re - w_im * dw_im;
            let nim = w_re * dw_im + w_im * dw_re;
            w_re = nre;
            w_im = nim;
        }
        chunk_start = chunk_end;
    }
}

/// Automatic 0th & 1st order phase correction via minimum-entropy & negative-lobe penalty
/// (Chen et al., *J. Magn. Reson.* 2002), returning `(corrected_signal, phi0_deg, phi1_deg)`.
pub fn auto_phase_entropy(sig: &Signal1D, allow_first_order: bool) -> (Signal1D, f64, f64) {
    let n = sig.len();
    if n < 8 {
        return (sig.clone(), 0.0, 0.0);
    }

    // Coarse grid search: factor p1 as the outer loop so each p1-rotated slice is
    // reused across all 24 p0 candidates without per-candidate heap allocations.
    let mut best_p0 = 0.0;
    let mut best_p1 = 0.0;
    let mut best_score = f64::INFINITY;

    let p1_candidates: &[f64] = if allow_first_order {
        &[
            -180.0, -150.0, -120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0,
        ]
    } else {
        &[0.0]
    };

    let mut rotated_p1 = if allow_first_order {
        vec![Complex64::new(0.0, 0.0); n]
    } else {
        Vec::new()
    };

    for &p1 in p1_candidates {
        let slice: &[Complex64] = if p1 == 0.0 {
            &sig.data
        } else {
            rotate_first_order_into(&sig.data, p1, &mut rotated_p1);
            &rotated_p1
        };

        for p0_i in (-180..180).step_by(15) {
            let p0 = p0_i as f64;
            let s = score_zero_order_fused(slice, p0);
            if s < best_score {
                best_score = s;
                best_p0 = p0;
                best_p1 = p1;
            }
        }
    }

    // Multi-scale coordinate refinement
    for step in [8.0, 3.0, 1.0, 0.25] {
        let mut improved = true;
        let mut iters = 0;
        while improved && iters < 20 {
            improved = false;
            iters += 1;
            let dp1_opts: &[f64] = if allow_first_order {
                &[-step, 0.0, step]
            } else {
                &[0.0]
            };
            for dp0 in [-step, 0.0, step] {
                for &dp1 in dp1_opts {
                    if dp0 == 0.0 && dp1 == 0.0 {
                        continue;
                    }
                    let s = score_phase_fused(&sig.data, best_p0 + dp0, best_p1 + dp1);
                    if s + 1e-9 < best_score {
                        best_score = s;
                        best_p0 += dp0;
                        best_p1 += dp1;
                        improved = true;
                    }
                }
            }
        }
    }

    // Normalize phi0 into [-180, 180)
    best_p0 = ((best_p0 + 180.0).rem_euclid(360.0)) - 180.0;
    let corrected = phase_correct(sig, best_p0, best_p1, 0.5);
    (corrected, best_p0, best_p1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SyntheticPreset, fft_1d, generate_synthetic_fid};
    use nmr_core::{AcquisitionParams, Domain};

    fn reference_score(data: &[Complex64], p0: f64, p1: f64) -> f64 {
        let n = data.len();
        let p0_rad = p0 * PI / 180.0;
        let p1_rad = p1 * PI / 180.0;
        let denom = (n - 1) as f64;

        let mut reals = Vec::with_capacity(n);
        for (i, c) in data.iter().enumerate() {
            let angle = -(p0_rad + p1_rad * (i as f64 / denom - 0.5));
            let rot = c * Complex64::from_polar(1.0, angle);
            reals.push(rot.re);
        }

        let mut abs_d = Vec::with_capacity(n - 1);
        let mut sum_d = 0.0_f64;
        for w in reals.windows(2) {
            let d = (w[1] - w[0]).abs();
            abs_d.push(d);
            sum_d += d;
        }
        let sum_d = sum_d.max(1e-18);

        let mut entropy = 0.0_f64;
        for d in abs_d {
            let h = d / sum_d;
            if h > 1e-15 {
                entropy -= h * h.ln();
            }
        }

        let total_energy = reals.iter().map(|&v| v * v).sum::<f64>().max(1e-18);
        let neg_energy: f64 = reals.iter().filter(|&&v| v < 0.0).map(|&v| v * v).sum();
        let neg_ratio = neg_energy / total_energy;

        entropy + 1000.0 * neg_ratio
    }

    #[test]
    fn auto_phase_recovers_zero_order_distortion() {
        let n = 256;
        // Pure absorptive Lorentzian peak at center rotated by +63 degrees
        let pure: Vec<Complex64> = (0..n)
            .map(|i| {
                let x = (i as f64 - 128.0) / 4.0;
                // Absorptive real + dispersive imag
                Complex64::new(1.0 / (1.0 + x * x), -x / (1.0 + x * x))
            })
            .collect();
        let sig = Signal1D::new(pure, Domain::Frequency, AcquisitionParams::default());
        let distorted = phase_correct(&sig, 63.0, 0.0, 0.5);
        let (fixed, p0, _p1) = auto_phase_entropy(&distorted, false);
        assert!((p0 + 63.0).abs() < 3.0, "Recovered p0={p0}");
        let min_re = fixed
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::INFINITY, f64::min);
        let max_re = fixed
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_re > 0.9 && min_re > -0.1);
    }

    #[test]
    fn fused_scorer_matches_reference_within_1e_9() {
        let phase_pairs = [
            (0.0, 0.0),
            (63.0, 0.0),
            (-135.25, 0.0),
            (0.0, -45.0),
            (63.0, -45.0),
            (-180.0, 180.0),
            (127.75, -150.5),
            (-60.25, 34.5),
        ];

        for n in [4096_usize, 65536] {
            let fid =
                generate_synthetic_fid(SyntheticPreset::Ethanol, n, 500.0, 10.0, 5.0, 0.02, 42);
            let spec = fft_1d(&fid, true);
            let distorted = phase_correct(&spec, 63.0, -45.0, 0.5);
            let mut rotated_p1 = vec![Complex64::new(0.0, 0.0); n];

            for &(p0, p1) in &phase_pairs {
                let ref_s = reference_score(&distorted.data, p0, p1);
                let fused_s = score_phase_fused(&distorted.data, p0, p1);
                let err = (fused_s - ref_s).abs();
                assert!(
                    err < 1e-9,
                    "score_phase_fused mismatch at n={n}, p0={p0}, p1={p1}: fused={fused_s}, ref={ref_s}, err={err:e}"
                );

                // Also verify the p1-factored coarse-grid path matches reference within 1e-9
                let factored_s = if p1 == 0.0 {
                    score_zero_order_fused(&distorted.data, p0)
                } else {
                    rotate_first_order_into(&distorted.data, p1, &mut rotated_p1);
                    score_zero_order_fused(&rotated_p1, p0)
                };
                let factored_err = (factored_s - ref_s).abs();
                assert!(
                    factored_err < 1e-9,
                    "p1-factored scorer mismatch at n={n}, p0={p0}, p1={p1}: factored={factored_s}, ref={ref_s}, err={factored_err:e}"
                );
            }
        }
    }

    #[test]
    fn fused_scorer_handles_edge_cases_identically() {
        // 1. Short signal (n < 8) returns unchanged signal and (0.0, 0.0)
        let short_data = vec![Complex64::new(1.0, 2.0); 7];
        let short_sig = Signal1D::new(short_data, Domain::Frequency, AcquisitionParams::default());
        let (out, p0, p1) = auto_phase_entropy(&short_sig, true);
        assert_eq!(out.data, short_sig.data);
        assert_eq!((p0, p1), (0.0, 0.0));

        // 2. Zero-energy spectrum
        let zeros = vec![Complex64::new(0.0, 0.0); 64];
        for &(a0, a1) in &[(0.0, 0.0), (45.0, -30.0)] {
            assert_eq!(
                score_phase_fused(&zeros, a0, a1),
                reference_score(&zeros, a0, a1)
            );
        }
        let zero_sig = Signal1D::new(zeros, Domain::Frequency, AcquisitionParams::default());
        let (_out_z, pz0, pz1) = auto_phase_entropy(&zero_sig, true);
        assert!(pz0.is_finite() && pz1.is_finite());

        // 3. Tiny non-zero spectrum where sum_d <= 1e-18
        let tiny: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(if i % 2 == 0 { 1e-22 } else { -1e-22 }, 0.5e-22))
            .collect();
        for &(a0, a1) in &[(0.0, 0.0), (37.5, -60.0)] {
            let ref_s = reference_score(&tiny, a0, a1);
            let fused_s = score_phase_fused(&tiny, a0, a1);
            assert!(
                (fused_s - ref_s).abs() < 1e-12,
                "tiny sum_d mismatch at ({a0}, {a1}): fused={fused_s}, ref={ref_s}"
            );
        }
    }
}
