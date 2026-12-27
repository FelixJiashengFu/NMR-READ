//! Quantitative NMR (qNMR) purity (%) and molar concentration (mM) calculator
//! with Root-Sum-of-Squares (RSS) 1σ uncertainty propagation, USP `<761>` SNR auditing,
//! multi-region dispersion statistics, and solvent/impurity overlap checks.

use nmr_core::{OverlapWarning, QnmrAnalyte, QnmrResult, QnmrStandard, QnmrWarning};

/// USP `<761>` recommended minimum peak signal-to-noise ratio for quantitative NMR assays.
const USP_761_MIN_SNR: f64 = 150.0;
/// Default relative integration uncertainty when SNR is not explicitly supplied.
const DEFAULT_INTEGRAL_REL_UNCERTAINTY: f64 = 0.005;
/// Typical volumetric NMR solution preparation relative uncertainty (0.5%).
const DEFAULT_VOLUME_REL_UNCERTAINTY: f64 = 0.005;

fn validate_positive(val: f64, label: &str) -> Result<(), String> {
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("{label} must be finite and strictly positive."));
    }
    Ok(())
}

fn validate_inputs(std: &QnmrStandard, analytes: &[QnmrAnalyte]) -> Result<(), String> {
    validate_positive(std.mw_g_mol, "Standard molar mass")?;
    validate_positive(std.mass_mg, "Standard mass (mg)")?;
    validate_positive(std.proton_count, "Standard proton count")?;
    validate_positive(std.integral, "Standard integral")?;
    if !std.purity_fraction.is_finite() || std.purity_fraction <= 0.0 || std.purity_fraction > 1.0 {
        return Err("Standard purity_fraction must be finite and in (0.0, 1.0].".into());
    }
    if !std.mass_rel_uncertainty.is_finite()
        || std.mass_rel_uncertainty < 0.0
        || !std.purity_rel_uncertainty.is_finite()
        || std.purity_rel_uncertainty < 0.0
    {
        return Err("Standard uncertainty fractions must be finite and non-negative.".into());
    }
    if let Some(s) = std.snr
        && (!s.is_finite() || s < 0.0)
    {
        return Err("Standard SNR must be finite and non-negative.".into());
    }
    if analytes.is_empty() {
        return Err("At least one analyte region is required for qNMR quantification.".into());
    }
    for (idx, a) in analytes.iter().enumerate() {
        let tag = if a.name.trim().is_empty() {
            format!("Analyte #{}", idx + 1)
        } else {
            format!("Analyte '{}'", a.name)
        };
        validate_positive(a.mw_g_mol, &format!("{tag} molar mass"))?;
        validate_positive(a.proton_count, &format!("{tag} proton count"))?;
        validate_positive(a.integral, &format!("{tag} integral"))?;
        if let Some(m) = a.mass_mg {
            validate_positive(m, &format!("{tag} mass (mg)"))?;
        }
        if let Some(v) = a.volume_ml {
            validate_positive(v, &format!("{tag} solution volume (mL)"))?;
        }
        if let Some(s) = a.snr
            && (!s.is_finite() || s < 0.0)
        {
            return Err(format!("{tag} SNR must be finite and non-negative."));
        }
    }
    Ok(())
}

fn integral_rel_uncertainty(snr: Option<f64>) -> f64 {
    match snr {
        Some(s) if s > 0.0 => (1.0 / s).max(0.002),
        Some(_) => 0.5,
        None => DEFAULT_INTEGRAL_REL_UNCERTAINTY,
    }
}

fn mean_and_sample_std(vals: &[f64]) -> (f64, f64) {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (mean, 0.0);
    }
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    (mean, var.sqrt())
}

fn region_intersects(a: &QnmrAnalyte, w: &OverlapWarning) -> bool {
    let (Some(hi), Some(lo)) = (a.ppm_high, a.ppm_low) else {
        return false;
    };
    let a_lo = lo.min(hi);
    let a_hi = lo.max(hi);
    let w_lo = w.region_ppm_low.min(w.region_ppm_high);
    let w_hi = w.region_ppm_low.max(w.region_ppm_high);
    (w.contaminant_ppm >= a_lo && w.contaminant_ppm <= a_hi) || (a_lo <= w_hi && w_lo <= a_hi)
}

/// Compute internal-standard qNMR mass-% purity, molar concentration (mM),
/// molar ratio, multi-region dispersion, RSS 1σ uncertainties, and QC warnings.
pub fn compute_qnmr(
    std: &QnmrStandard,
    analytes: &[QnmrAnalyte],
    overlap_warnings: &[OverlapWarning],
) -> Result<QnmrResult, String> {
    validate_inputs(std, analytes)?;

    // Standard moles in mmol: mg / (g/mol) = mmol
    let n_std_mmol = (std.mass_mg * std.purity_fraction) / std.mw_g_mol;
    let std_norm_int = std.integral / std.proton_count;
    let u_i_std = integral_rel_uncertainty(std.snr);

    let mut molar_ratios = Vec::with_capacity(analytes.len());
    let mut purities = Vec::new();
    let mut concs = Vec::new();
    let mut analyte_int_uncertainties = Vec::with_capacity(analytes.len());
    let mut warnings = Vec::new();

    if let Some(s) = std.snr
        && s < USP_761_MIN_SNR
    {
        warnings.push(QnmrWarning {
            code: "USP761_STD_SNR".into(),
            message: format!(
                "Internal standard '{}' SNR ({s:.1}) is below USP <761> threshold ({USP_761_MIN_SNR:.0}).",
                std.name
            ),
        });
    }

    for a in analytes {
        let ratio = (a.integral / a.proton_count) / std_norm_int;
        let n_a_mmol = ratio * n_std_mmol;
        molar_ratios.push(ratio);
        analyte_int_uncertainties.push(integral_rel_uncertainty(a.snr));

        if let Some(mass_a_mg) = a.mass_mg {
            let purity_pct = 100.0 * (n_a_mmol * a.mw_g_mol) / mass_a_mg;
            purities.push(purity_pct);
        }
        if let Some(vol_ml) = a.volume_ml {
            // mmol / mL = mol / L = 1000 mM
            let conc_mm = 1000.0 * n_a_mmol / vol_ml;
            concs.push(conc_mm);
        }
        if let Some(s) = a.snr
            && s < USP_761_MIN_SNR
        {
            warnings.push(QnmrWarning {
                code: "USP761_ANALYTE_SNR".into(),
                message: format!(
                    "Analyte '{}' SNR ({s:.1}) is below USP <761> threshold ({USP_761_MIN_SNR:.0}).",
                    a.name
                ),
            });
        }
    }

    let molar_ratio = molar_ratios.iter().sum::<f64>() / molar_ratios.len() as f64;
    // Averaging k independent analyte regions reduces random integration noise by 1/sqrt(k).
    let u_i_ana = (analyte_int_uncertainties.iter().map(|u| u * u).sum::<f64>()).sqrt()
        / analyte_int_uncertainties.len() as f64;

    let (purity_percent, purity_uncertainty_percent) = if purities.is_empty() {
        (None, None)
    } else {
        let (mean_p, sd_p) = mean_and_sample_std(&purities);
        let sem_rel = if purities.len() >= 2 && mean_p > 0.0 {
            let rsd_pct = 100.0 * sd_p / mean_p;
            if rsd_pct > 2.0 {
                warnings.push(QnmrWarning {
                    code: "REGION_DISPERSION".into(),
                    message: format!(
                        "Multi-region qNMR purity RSD ({rsd_pct:.2}%) exceeds 2.0%; inspect phase, baseline, or overlaps."
                    ),
                });
            }
            (sd_p / (purities.len() as f64).sqrt()) / mean_p
        } else {
            0.0
        };
        if mean_p > 102.0 {
            warnings.push(QnmrWarning {
                code: "PURITY_OVER_100".into(),
                message: format!(
                    "Calculated purity ({mean_p:.2}%) exceeds 102%; check proton counts, weighing, or overlapping signals."
                ),
            });
        }
        let u_rel = (std.mass_rel_uncertainty.powi(2)
            + std.purity_rel_uncertainty.powi(2)
            + std.mass_rel_uncertainty.powi(2)
            + u_i_std.powi(2)
            + u_i_ana.powi(2)
            + sem_rel.powi(2))
        .sqrt();
        (Some(mean_p), Some(mean_p * u_rel))
    };

    let (concentration_mm, concentration_uncertainty_mm) = if concs.is_empty() {
        (None, None)
    } else {
        let (mean_c, sd_c) = mean_and_sample_std(&concs);
        let sem_rel = if concs.len() >= 2 && mean_c > 0.0 {
            (sd_c / (concs.len() as f64).sqrt()) / mean_c
        } else {
            0.0
        };
        let u_rel = (std.mass_rel_uncertainty.powi(2)
            + std.purity_rel_uncertainty.powi(2)
            + DEFAULT_VOLUME_REL_UNCERTAINTY.powi(2)
            + u_i_std.powi(2)
            + u_i_ana.powi(2)
            + sem_rel.powi(2))
        .sqrt();
        (Some(mean_c), Some(mean_c * u_rel))
    };

    for ow in overlap_warnings {
        let matched = analytes
            .iter()
            .find(|a| region_intersects(a, ow))
            .map(|a| format!(" (analyte '{}')", a.name))
            .unwrap_or_default();
        warnings.push(QnmrWarning {
            code: "IMPURITY_OVERLAP".into(),
            message: format!(
                "{}{} [{} {} at {:.2} ppm]",
                ow.message, matched, ow.contaminant_name, ow.contaminant_group, ow.contaminant_ppm
            ),
        });
    }

    Ok(QnmrResult {
        purity_percent,
        purity_uncertainty_percent,
        concentration_mm,
        concentration_uncertainty_mm,
        molar_ratio,
        per_region_purity_percent: purities,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_standard() -> QnmrStandard {
        QnmrStandard {
            name: "Maleic acid".into(),
            mw_g_mol: 116.07,
            mass_mg: 10.0,
            purity_fraction: 0.998,
            proton_count: 2.0,
            integral: 200.0,
            snr: Some(450.0),
            mass_rel_uncertainty: 0.002,
            purity_rel_uncertainty: 0.001,
        }
    }

    #[test]
    fn qnmr_matches_analytical_purity_concentration_and_rss_uncertainty() {
        let std = sample_standard();
        // Exact analytical setup:
        // n_std = 10 * 0.998 / 116.07 = 0.0859825967 mmol
        // ratio = (300 / 3) / (200 / 2) = 1.0 -> n_a = n_std
        // mass_a = 15.0 mg, MW_a = 170.0 g/mol -> purity = 100 * n_a * 170 / 15 = 97.44694%
        // vol = 0.6 mL -> conc = 1000 * n_a / 0.6 = 143.3043 mM
        let analyte = QnmrAnalyte {
            name: "CH3".into(),
            mw_g_mol: 170.0,
            mass_mg: Some(15.0),
            volume_ml: Some(0.6),
            proton_count: 3.0,
            integral: 300.0,
            ppm_high: Some(1.35),
            ppm_low: Some(1.15),
            snr: Some(300.0),
        };
        let res = compute_qnmr(&std, &[analyte], &[]).unwrap();
        let expected_n = 10.0 * 0.998 / 116.07;
        let expected_purity = 100.0 * expected_n * 170.0 / 15.0;
        let expected_conc = 1000.0 * expected_n / 0.6;

        assert!((res.molar_ratio - 1.0).abs() < 1e-12);
        assert!((res.purity_percent.unwrap() - expected_purity).abs() < 1e-9);
        assert!((res.concentration_mm.unwrap() - expected_conc).abs() < 1e-9);
        assert!(res.warnings.is_empty());

        let expected_u_rel = (0.002_f64.powi(2)
            + 0.001_f64.powi(2)
            + 0.002_f64.powi(2)
            + (1.0 / 450.0_f64).powi(2)
            + (1.0 / 300.0_f64).powi(2))
        .sqrt();
        assert!(
            (res.purity_uncertainty_percent.unwrap() - expected_purity * expected_u_rel).abs()
                < 1e-9
        );
    }

    #[test]
    fn qnmr_flags_usp761_snr_dispersion_and_impurity_overlap() {
        let mut std = sample_standard();
        std.snr = Some(120.0);
        let a1 = QnmrAnalyte {
            name: "R1".into(),
            mw_g_mol: 170.0,
            mass_mg: Some(15.0),
            volume_ml: None,
            proton_count: 2.0,
            integral: 195.0,
            ppm_high: Some(3.80),
            ppm_low: Some(3.65),
            snr: Some(90.0),
        };
        let a2 = QnmrAnalyte {
            name: "R2".into(),
            mw_g_mol: 170.0,
            mass_mg: Some(15.0),
            volume_ml: None,
            proton_count: 3.0,
            integral: 315.0,
            ppm_high: Some(1.30),
            ppm_low: Some(1.20),
            snr: Some(200.0),
        };
        let overlap = OverlapWarning {
            region_ppm_high: 3.80,
            region_ppm_low: 3.65,
            contaminant_name: "Ethanol".into(),
            contaminant_group: "CH2".into(),
            contaminant_ppm: 3.72,
            message: "Ethanol CH2 overlaps analyte region".into(),
        };
        let res = compute_qnmr(&std, &[a1, a2], &[overlap]).unwrap();
        assert_eq!(res.per_region_purity_percent.len(), 2);
        assert!(res.warnings.iter().any(|w| w.code == "USP761_STD_SNR"));
        assert!(res.warnings.iter().any(|w| w.code == "USP761_ANALYTE_SNR"));
        assert!(res.warnings.iter().any(|w| w.code == "REGION_DISPERSION"));
        assert!(res.warnings.iter().any(|w| w.code == "IMPURITY_OVERLAP"));
    }

    #[test]
    fn qnmr_rejects_invalid_inputs() {
        let mut std = sample_standard();
        std.purity_fraction = 1.2;
        let a = QnmrAnalyte {
            name: "A".into(),
            mw_g_mol: 100.0,
            mass_mg: Some(10.0),
            volume_ml: None,
            proton_count: 1.0,
            integral: 100.0,
            ppm_high: None,
            ppm_low: None,
            snr: None,
        };
        assert!(compute_qnmr(&std, std::slice::from_ref(&a), &[]).is_err());
        std.purity_fraction = 0.99;
        assert!(compute_qnmr(&std, &[], &[]).is_err());
        let mut bad_a = a;
        bad_a.integral = -5.0;
        assert!(compute_qnmr(&std, &[bad_a], &[]).is_err());
    }
}
