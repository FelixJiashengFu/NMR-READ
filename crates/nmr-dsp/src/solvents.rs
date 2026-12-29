//! Smart deuterated solvent chemical-shift auto-referencing (`sref`)
//! and residual-solvent / laboratory-impurity overlap auditing.

use crate::peaks::pick_peaks;
use nmr_core::solvents::{
    Nucleus, OverlapWarning, SolventId, impurity_peaks, primary_reference_ppm,
    residual_solvent_peaks,
};
use nmr_core::{Domain, Signal1D};
use serde::{Deserialize, Serialize};

/// Detected residual solvent peak and shift correction required for chemical-shift calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoRefResult {
    pub solvent: SolventId,
    pub target_ppm: f64,
    pub observed_ppm: f64,
    pub delta_ppm: f64,
    pub snr: f64,
}

/// Detect the primary residual solvent (or TMS/DSS) peak within
/// `[target_ppm - search_window_ppm, target_ppm + search_window_ppm]`.
pub fn detect_solvent_shift(
    sig: &Signal1D,
    solvent: SolventId,
    search_window_ppm: f64,
) -> Option<AutoRefResult> {
    if sig.domain != Domain::Frequency
        || sig.len() < 3
        || !search_window_ppm.is_finite()
        || search_window_ppm <= 0.0
    {
        return None;
    }
    let nucleus = Nucleus::parse(&sig.meta.axis.nucleus);
    let target_ppm = primary_reference_ppm(solvent, &nucleus)?;

    let lo = target_ppm - search_window_ppm;
    let hi = target_ppm + search_window_ppm;
    let peak_list = pick_peaks(sig, 3.0, 2, false);
    let in_window: Vec<_> = peak_list
        .peaks
        .iter()
        .filter(|p| p.ppm >= lo && p.ppm <= hi && p.intensity > 0.0)
        .collect();
    if in_window.is_empty() {
        return None;
    }

    // Check if the primary solvent line is a symmetric 1:1:1 13C triplet (e.g. CDCl3 at 77.16 ppm).
    let primary_res = residual_solvent_peaks(solvent, &nucleus)
        .into_iter()
        .find(|r| r.primary);

    let strongest = in_window.iter().copied().max_by(|a, b| {
        a.intensity.total_cmp(&b.intensity).then_with(|| {
            (b.ppm - target_ppm)
                .abs()
                .total_cmp(&(a.ppm - target_ppm).abs())
        })
    })?;

    let observed_ppm = if nucleus == Nucleus::C13
        && let Some(res) = &primary_res
        && res.multiplicity == "t"
        && let Some(j_hz) = res.j_hz
    {
        let sf = sig.meta.axis.spectrometer_freq_mhz.max(1.0);
        let j_ppm = j_hz / sf;
        let tol = (0.25 * j_ppm).max(0.05);
        let near: Vec<_> = in_window
            .iter()
            .copied()
            .filter(|p| {
                p.intensity >= 0.55 * strongest.intensity
                    && (p.ppm - strongest.ppm).abs() <= 2.2 * j_ppm + tol
            })
            .collect();
        if near.len() == 3 {
            near.iter().map(|p| p.ppm).sum::<f64>() / 3.0
        } else {
            strongest.ppm
        }
    } else {
        strongest.ppm
    };

    Some(AutoRefResult {
        solvent,
        target_ppm,
        observed_ppm,
        delta_ppm: target_ppm - observed_ppm,
        snr: strongest.snr,
    })
}

/// Automatically detect the residual solvent resonance and translate the spectrum ppm grid
/// via [`Signal1D::reference_ppm`] so the solvent lands on its IUPAC/Fulmer shift.
pub fn auto_reference_solvent(
    sig: &Signal1D,
    solvent: SolventId,
    search_window_ppm: f64,
) -> Result<(Signal1D, AutoRefResult), String> {
    if sig.domain != Domain::Frequency || sig.len() < 3 {
        return Err("Auto-referencing requires a 1D frequency-domain spectrum.".into());
    }
    if !search_window_ppm.is_finite() || search_window_ppm <= 0.0 {
        return Err("Search window (ppm) must be finite and positive.".into());
    }
    let res = detect_solvent_shift(sig, solvent, search_window_ppm).ok_or_else(|| {
        format!(
            "No {} residual peak found within ±{search_window_ppm:.3} ppm for nucleus {}.",
            solvent.display_name(),
            sig.meta.axis.nucleus
        )
    })?;
    let mut out = sig.clone();
    out.reference_ppm(res.observed_ppm, res.target_ppm)
        .map_err(|e| e.to_string())?;
    if out.meta.solvent.is_none() {
        out.meta.solvent = Some(solvent.display_name().to_string());
    }
    Ok((out, res))
}

/// Identify residual solvent and common laboratory impurity peaks overlapping any of `regions`.
pub fn find_impurity_overlaps(
    regions: &[(f64, f64)],
    solvent: SolventId,
    nucleus: &Nucleus,
    tol_ppm: f64,
) -> Vec<OverlapWarning> {
    let tol = if tol_ppm.is_finite() {
        tol_ppm.abs()
    } else {
        0.0
    };
    let residuals = residual_solvent_peaks(solvent, nucleus);
    let impurities = impurity_peaks(solvent, nucleus);
    let mut warnings = Vec::new();

    for &(a, b) in regions {
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let lo = a.min(b);
        let hi = a.max(b);

        for r in &residuals {
            if r.ppm >= lo - tol && r.ppm <= hi + tol {
                let name = format!("Residual {}", solvent.display_name());
                warnings.push(OverlapWarning {
                    region_ppm_high: hi,
                    region_ppm_low: lo,
                    contaminant_name: name.clone(),
                    contaminant_group: r.group.clone(),
                    contaminant_ppm: r.ppm,
                    message: format!(
                        "{name} ({}, {:.2} ppm) overlaps region [{hi:.2}, {lo:.2}] ppm.",
                        r.group, r.ppm
                    ),
                });
            }
        }

        for imp in &impurities {
            if imp.ppm >= lo - tol && imp.ppm <= hi + tol {
                warnings.push(OverlapWarning {
                    region_ppm_high: hi,
                    region_ppm_low: lo,
                    contaminant_name: imp.compound.clone(),
                    contaminant_group: imp.group.clone(),
                    contaminant_ppm: imp.ppm,
                    message: format!(
                        "{} ({}, {:.2} ppm) overlaps region [{hi:.2}, {lo:.2}] ppm.",
                        imp.compound, imp.group, imp.ppm
                    ),
                });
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

    fn spectrum_with_peaks(peaks: &[(f64, f64, f64)]) -> Signal1D {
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
                let val: f64 = peaks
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
    fn auto_reference_locks_shifted_cdcl3_within_0_002_ppm() {
        // True CDCl3 shifted by +0.137 ppm -> observed at 7.397 ppm
        let sig = spectrum_with_peaks(&[(7.397, 25.0, 0.008), (1.387, 10.0, 0.010)]);
        let (recalibrated, res) = auto_reference_solvent(&sig, SolventId::CdCl3, 0.5).unwrap();
        assert_eq!(res.solvent, SolventId::CdCl3);
        assert!((res.target_ppm - 7.26).abs() < 1e-12);
        assert!((res.observed_ppm - 7.397).abs() < 0.002);
        assert!((res.delta_ppm - (-0.137)).abs() < 0.002);

        // Verify recalibrated peak now sits at 7.26 ppm
        let after = detect_solvent_shift(&recalibrated, SolventId::CdCl3, 0.1).unwrap();
        assert!(
            (after.observed_ppm - 7.26).abs() < 0.002,
            "after={}",
            after.observed_ppm
        );
    }

    #[test]
    fn find_impurity_overlaps_flags_residual_solvent_and_common_lab_impurities() {
        let warnings = find_impurity_overlaps(
            &[(7.35, 7.20), (5.35, 5.25), (1.62, 1.50)],
            SolventId::CdCl3,
            &Nucleus::H1,
            0.02,
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contaminant_name.contains("CDCl3")),
            "expected CDCl3 warning: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contaminant_name == "Dichloromethane"),
            "expected DCM warning: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| w.contaminant_name == "H2O"),
            "expected H2O warning: {warnings:?}"
        );
    }

    #[test]
    fn auto_reference_centers_13c_cdcl3_triplet() {
        let n = 4096;
        let axis = AxisMeta {
            nucleus: "13C".into(),
            spectrometer_freq_mhz: 125.76,
            spectral_width_hz: 25_000.0, // ~198.8 ppm
            offset_ppm: None,
            carrier_ppm: 100.0,
        };
        let j_ppm = 32.0 / 125.76;
        let center = 77.66; // shifted by +0.50 ppm from 77.16
        let lines = [
            (center - j_ppm, 10.0),
            (center, 10.0),
            (center + j_ppm, 10.0),
        ];
        let x = axis.ppm_axis(n);
        let data: Vec<Complex64> = x
            .iter()
            .map(|&ppm| {
                let v: f64 = lines
                    .iter()
                    .map(|&(c, h)| h / (1.0 + ((ppm - c) / 0.04).powi(2)))
                    .sum();
                Complex64::new(v, 0.0)
            })
            .collect();
        let sig = Signal1D::new(
            data,
            Domain::Frequency,
            AcquisitionParams {
                axis,
                ..Default::default()
            },
        );
        let (_, res) = auto_reference_solvent(&sig, SolventId::CdCl3, 2.0).unwrap();
        assert!((res.target_ppm - 77.16).abs() < 1e-12);
        assert!((res.observed_ppm - center).abs() < 0.02);
    }
}
