//! Spectral signature compound / impurity screening (Chenomx / ACD style)
//! and analyte-region overlap auditing against matched compounds.

use crate::peaks::pick_peaks;
use nmr_core::solvents::{
    CompoundSignature, OverlapWarning, ScreenMatch, SolventId, default_compound_library,
};
use nmr_core::{Domain, Peak, Signal1D};
use serde::{Deserialize, Serialize};

/// Configuration for library-based compound and trace-impurity screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenOptions {
    pub solvent: SolventId,
    /// Maximum chemical shift distance (ppm) for matching a library peak to an observed peak.
    pub ppm_tolerance: f64,
    /// Minimum fraction of a compound's diagnostic peaks that must match (`0.0..=1.0`).
    pub min_coverage: f64,
    /// Minimum peak SNR passed to internal peak picking.
    pub snr_threshold: f64,
}

impl Default for ScreenOptions {
    fn default() -> Self {
        Self {
            solvent: SolventId::CdCl3,
            ppm_tolerance: 0.05,
            min_coverage: 0.5,
            snr_threshold: 5.0,
        }
    }
}

/// Find the best observed peak (or symmetric multiplet centroid) matching `target_ppm` within `tol`.
fn match_library_peak(peaks: &[Peak], target_ppm: f64, tol: f64) -> Option<(f64, f64)> {
    let mut in_tol: Vec<&Peak> = peaks
        .iter()
        .filter(|p| p.intensity > 0.0 && (p.ppm - target_ppm).abs() <= tol)
        .collect();
    if in_tol.is_empty() {
        return None;
    }
    in_tol.sort_by(|a, b| {
        (a.ppm - target_ppm)
            .abs()
            .total_cmp(&(b.ppm - target_ppm).abs())
    });
    let best = in_tol[0];
    // For symmetric even multiplets (doublet/quartet) straddling `target_ppm`,
    // use the intensity-weighted midpoint of the two straddling lines.
    if in_tol.len() >= 2 {
        let second = in_tol[1];
        let straddles = (best.ppm - target_ppm) * (second.ppm - target_ppm) < 0.0;
        let close = (second.ppm - target_ppm).abs() <= tol.min(0.03);
        let ratio =
            best.intensity.min(second.intensity) / best.intensity.max(second.intensity).max(1e-30);
        if straddles && close && ratio >= 0.5 {
            let w_sum = best.intensity + second.intensity;
            let mid_ppm = (best.ppm * best.intensity + second.ppm * second.intensity) / w_sum;
            return Some((mid_ppm, best.intensity.max(second.intensity)));
        }
    }
    Some((best.ppm, best.intensity))
}

fn cosine_nonneg(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na > 1e-30 && nb > 1e-30 {
        (dot / (na * nb)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Screen a frequency-domain 1D spectrum against [`default_compound_library`] for `opts.solvent`,
/// returning ranked [`ScreenMatch`] entries sorted by descending composite confidence score.
pub fn screen_compounds(sig: &Signal1D, opts: &ScreenOptions) -> Vec<ScreenMatch> {
    if sig.domain != Domain::Frequency
        || sig.len() < 3
        || !opts.ppm_tolerance.is_finite()
        || opts.ppm_tolerance <= 0.0
        || !opts.min_coverage.is_finite()
        || !opts.snr_threshold.is_finite()
    {
        return Vec::new();
    }
    let tol = opts.ppm_tolerance.abs();
    let min_cov = opts.min_coverage.clamp(0.0, 1.0);
    let picked = pick_peaks(sig, opts.snr_threshold.max(1.0), 2, false);
    if picked.peaks.is_empty() {
        return Vec::new();
    }

    let library = default_compound_library(opts.solvent);
    let mut matches = Vec::new();

    for entry in library {
        let total = entry.peaks.len();
        if total == 0 {
            continue;
        }
        let mut matched_shifts = Vec::new();
        let mut lib_ints = Vec::new();
        let mut obs_ints = Vec::new();
        let mut prox_sum = 0.0;
        let mut delta_sum = 0.0;

        for cp in &entry.peaks {
            if let Some((obs_ppm, obs_int)) = match_library_peak(&picked.peaks, cp.ppm, tol) {
                let delta = (obs_ppm - cp.ppm).abs();
                matched_shifts.push((cp.ppm, obs_ppm));
                lib_ints.push(cp.relative_intensity.max(0.0));
                obs_ints.push(obs_int.max(0.0));
                prox_sum += (1.0 - (delta / tol).min(1.0)).max(0.0);
                delta_sum += delta;
            }
        }

        let matched = matched_shifts.len();
        if matched == 0 {
            continue;
        }
        let coverage = matched as f64 / total as f64;
        if coverage + 1e-12 < min_cov {
            continue;
        }
        let mean_prox = prox_sum / matched as f64;
        let mean_abs_delta_ppm = delta_sum / matched as f64;
        let int_score = if matched >= 2 {
            cosine_nonneg(&lib_ints, &obs_ints)
        } else {
            0.85
        };
        let multi_weight = if total >= 2 { 1.0 } else { 0.90 };
        let score = (coverage * (0.55 + 0.30 * mean_prox + 0.15 * int_score) * multi_weight)
            .clamp(0.0, 1.0);

        matches.push(ScreenMatch {
            compound_id: entry.id,
            compound_name: entry.name,
            category: entry.category,
            coverage,
            score,
            matched_peaks: matched,
            total_peaks: total,
            matched_shifts,
            mean_abs_delta_ppm,
        });
    }

    matches.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.matched_peaks.cmp(&a.matched_peaks))
            .then_with(|| a.mean_abs_delta_ppm.total_cmp(&b.mean_abs_delta_ppm))
            .then_with(|| a.compound_name.cmp(&b.compound_name))
    });
    matches
}

/// Audit analyte integration `regions` for overlaps against all peaks of screened `matches`.
pub fn screen_region_overlaps(
    regions: &[(f64, f64)],
    matches: &[ScreenMatch],
    library: &[CompoundSignature],
    tol_ppm: f64,
) -> Vec<OverlapWarning> {
    let tol = if tol_ppm.is_finite() {
        tol_ppm.abs()
    } else {
        0.0
    };
    let mut warnings = Vec::new();

    for &(a, b) in regions {
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let lo = a.min(b);
        let hi = a.max(b);

        for m in matches {
            if let Some(sig_entry) = library.iter().find(|c| c.id == m.compound_id) {
                for cp in &sig_entry.peaks {
                    if cp.ppm >= lo - tol && cp.ppm <= hi + tol {
                        warnings.push(OverlapWarning {
                            region_ppm_high: hi,
                            region_ppm_low: lo,
                            contaminant_name: m.compound_name.clone(),
                            contaminant_group: cp.group.clone(),
                            contaminant_ppm: cp.ppm,
                            message: format!(
                                "Screened {} ({}, {:.2} ppm, score {:.0}%) overlaps region [{hi:.2}, {lo:.2}] ppm.",
                                m.compound_name,
                                cp.group,
                                cp.ppm,
                                m.score * 100.0
                            ),
                        });
                    }
                }
            } else {
                for &(lib_ppm, _) in &m.matched_shifts {
                    if lib_ppm >= lo - tol && lib_ppm <= hi + tol {
                        warnings.push(OverlapWarning {
                            region_ppm_high: hi,
                            region_ppm_low: lo,
                            contaminant_name: m.compound_name.clone(),
                            contaminant_group: "diagnostic".into(),
                            contaminant_ppm: lib_ppm,
                            message: format!(
                                "Screened {} ({lib_ppm:.2} ppm, score {:.0}%) overlaps region [{hi:.2}, {lo:.2}] ppm.",
                                m.compound_name,
                                m.score * 100.0
                            ),
                        });
                    }
                }
            }
        }
    }

    warnings
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta};
    use num_complex::Complex64;

    fn spectrum_from_lines(lines: &[(f64, f64, f64)]) -> Signal1D {
        let n = 4096;
        let axis = AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 6000.0, // 12 ppm
            offset_ppm: None,
            carrier_ppm: 5.0,
        };
        let x = axis.ppm_axis(n);
        let data: Vec<Complex64> = x
            .iter()
            .map(|&ppm| {
                let val: f64 = lines
                    .iter()
                    .map(|&(c, h, w)| {
                        let d = (ppm - c) / w;
                        h / (1.0 + d * d)
                    })
                    .sum();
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
    fn screener_detects_ethanol_etoac_and_dcm_in_cdcl3_and_audits_overlaps() {
        // CDCl3 shifts: Ethanol (3.72, 1.25), EtOAc (4.12, 2.05, 1.26), DCM (5.30)
        let sig = spectrum_from_lines(&[
            (5.30, 8.0, 0.008),  // DCM
            (4.12, 6.0, 0.008),  // EtOAc CH2
            (3.72, 6.0, 0.008),  // EtOH CH2
            (2.05, 9.0, 0.008),  // EtOAc CH3CO
            (1.255, 18.0, 0.01), // EtOH/EtOAc CH3
        ]);
        let opts = ScreenOptions {
            solvent: SolventId::CdCl3,
            ppm_tolerance: 0.04,
            min_coverage: 0.99,
            snr_threshold: 5.0,
        };
        let matches = screen_compounds(&sig, &opts);
        let ids: Vec<&str> = matches.iter().map(|m| m.compound_id.as_str()).collect();
        assert!(ids.contains(&"etoh"), "missing Ethanol in {ids:?}");
        assert!(ids.contains(&"etoac"), "missing EtOAc in {ids:?}");
        assert!(ids.contains(&"dcm"), "missing DCM in {ids:?}");

        let lib = default_compound_library(SolventId::CdCl3);
        let overlaps = screen_region_overlaps(&[(5.40, 5.20), (4.20, 4.05)], &matches, &lib, 0.01);
        assert!(
            overlaps
                .iter()
                .any(|w| w.contaminant_name == "Dichloromethane")
        );
        assert!(
            overlaps
                .iter()
                .any(|w| w.contaminant_name == "Ethyl acetate")
        );
    }
}
