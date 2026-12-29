//! Internal-standard proton qNMR. Regional observations share the same
//! standard, weighing and preparation. Only independent area terms average down.

mod spectrum;
use nmr_core::{
    OverlapWarning, QnmrAnalyte, QnmrBudget, QnmrOptions, QnmrResult, QnmrStandard, QnmrWarning,
};
pub use spectrum::evaluate_qnmr;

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
        let first = &analytes[0];
        if first.mw_g_mol != a.mw_g_mol
            || first.mass_mg != a.mass_mg
            || first.volume_ml != a.volume_ml
        {
            return Err(
                "All regions must describe one analyte in the same sample and solution.".into(),
            );
        }
        validate_positive(a.mw_g_mol, &format!("{tag} molar mass"))?;
        validate_positive(a.proton_count, &format!("{tag} proton count"))?;
        validate_positive(a.integral, &format!("{tag} integral"))?;
        if let Some(m) = a.mass_mg {
            validate_positive(m, &format!("{tag} mass (mg)"))?;
        }
        if let Some(v) = a.volume_ml {
            validate_positive(v, &format!("{tag} solution volume (mL)"))?;
        }
        match (a.ppm_high, a.ppm_low) {
            (None, None) => {}
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() && x != y => {}
            _ => return Err(format!("{tag} needs two distinct finite limits.")),
        }
        if let Some(s) = a.snr
            && (!s.is_finite() || s < 0.0)
        {
            return Err(format!("{tag} SNR must be finite and non-negative."));
        }
    }
    let windows: Vec<_> = analytes
        .iter()
        .filter_map(|a| Some((a.ppm_high?, a.ppm_low?)))
        .collect();
    validate_separation(&windows)?;
    Ok(())
}

fn validate_separation(windows: &[(f64, f64)]) -> Result<(), String> {
    let mut sorted: Vec<_> = windows.iter().map(|&(x, y)| (x.min(y), x.max(y))).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    for pair in sorted.windows(2) {
        let [(lo, hi), (next_lo, next_hi)] = [pair[0], pair[1]];
        if next_lo < hi {
            return Err(format!(
                "Overlapping qNMR windows {hi:.5}–{lo:.5} and {next_hi:.5}–{next_lo:.5} ppm. Use separate standard, analyte and noise regions."
            ));
        }
    }
    Ok(())
}

fn area_rel(snr: Option<f64>, supplied: Option<f64>) -> f64 {
    supplied.unwrap_or_else(|| match snr {
        Some(s) if s > 0.0 => (1.0 / s).max(0.002),
        Some(_) => 0.5,
        None => 0.005,
    })
}

fn warn(code: &str, message: String) -> QnmrWarning {
    QnmrWarning {
        code: code.into(),
        message,
    }
}

fn check_snr(
    warnings: &mut Vec<QnmrWarning>,
    name: &str,
    snr: Option<f64>,
    limit: f64,
    standard: bool,
) {
    match snr {
        Some(s) if s < limit => warnings.push(warn(
            if standard { "LOW_STANDARD_SNR" } else { "LOW_ANALYTE_SNR" },
            format!("{name} peak SNR {s:.1} is below the selected threshold {limit:.1}.")
        )),
        None => warnings.push(warn("SNR_UNAVAILABLE", format!("Cannot estimate SNR for {name}. Verify the noise region and supplied area uncertainty."))),
        _ => {}
    }
}

fn check_options(opts: &QnmrOptions) -> Result<(), String> {
    validate_positive(opts.min_snr, "SNR threshold")?;
    for u in [
        Some(opts.sample_mass_rel),
        Some(opts.volume_rel),
        opts.standard_area_rel,
        opts.analyte_area_rel,
    ]
    .into_iter()
    .flatten()
    {
        if !u.is_finite() || u < 0.0 {
            return Err("Relative uncertainties must be finite non-negative fractions.".into());
        }
    }
    Ok(())
}

/// Compute results from already-integrated positive areas with example uncertainty
/// assumptions. Use evaluate_qnmr for interval validation against a spectrum.
pub fn compute_qnmr(
    std: &QnmrStandard,
    analytes: &[QnmrAnalyte],
    overlaps: &[OverlapWarning],
) -> Result<QnmrResult, String> {
    compute_qnmr_with_options(std, analytes, overlaps, &QnmrOptions::default())
}

/// Propagate independent contributions about the arithmetic mean ratio. The
/// same preparation and standard occur only once, regardless of region count.
pub fn compute_qnmr_with_options(
    std: &QnmrStandard,
    analytes: &[QnmrAnalyte],
    overlaps: &[OverlapWarning],
    opts: &QnmrOptions,
) -> Result<QnmrResult, String> {
    validate_inputs(std, analytes)?;
    check_options(opts)?;
    let n_std = std.mass_mg * std.purity_fraction / std.mw_g_mol;
    let std_norm = std.integral / std.proton_count;
    let standard_area_rel = area_rel(std.snr, opts.standard_area_rel);
    let mut warnings = Vec::new();
    check_snr(&mut warnings, &std.name, std.snr, opts.min_snr, true);
    let mut ratios = Vec::with_capacity(analytes.len());
    let mut purities = Vec::new();
    let mut abs_area_rss = 0.0_f64;
    let first = &analytes[0];
    for a in analytes {
        let r = (a.integral / a.proton_count) / std_norm;
        validate_positive(r, "Molar ratio")?;
        ratios.push(r);
        abs_area_rss = abs_area_rss.hypot(r * area_rel(a.snr, opts.analyte_area_rel));
        if let Some(mass) = a.mass_mg {
            let purity = 100.0 * r * n_std * a.mw_g_mol / mass;
            validate_positive(purity, "Calculated purity")?;
            purities.push(purity);
        }
        check_snr(&mut warnings, &a.name, a.snr, opts.min_snr, false);
    }
    let n = ratios.len() as f64;
    let total = ratios.iter().sum::<f64>();
    let molar_ratio = total / n;
    validate_positive(molar_ratio, "Mean molar ratio")?;
    let propagated_area_rel = abs_area_rss / total;
    let rsd = (ratios.len() > 1).then(|| {
        let residual_norm = ratios
            .iter()
            .fold(0.0_f64, |s, r| s.hypot(r / molar_ratio - 1.0));
        residual_norm / (n - 1.0).sqrt()
    });
    let region_sem_rel = rsd.map(|sd| sd / n.sqrt());
    // Dispersion includes integration noise. Adding both variances in full
    // counts it twice. Use the larger estimate and expose both for review.
    let analyte_mean_rel = propagated_area_rel.max(region_sem_rel.unwrap_or(0.0));
    let region_rsd_percent = rsd.map(|sd| 100.0 * sd);
    if let Some(v) = region_rsd_percent.filter(|v| *v > 2.0) {
        warnings.push(warn("REGION_DISPERSION",format!("Regional molar ratios have {v:.2}% RSD. Check assignments, phase, baseline and overlap.")));
    }
    let common = std
        .mass_rel_uncertainty
        .hypot(std.purity_rel_uncertainty)
        .hypot(standard_area_rel)
        .hypot(analyte_mean_rel);
    let purity_percent = first
        .mass_mg
        .map(|m| 100.0 * molar_ratio * n_std * first.mw_g_mol / m);
    let concentration_mm = first.volume_ml.map(|v| 1000.0 * molar_ratio * n_std / v);
    let purity_uncertainty_percent = purity_percent.map(|p| p * common.hypot(opts.sample_mass_rel));
    let concentration_uncertainty_mm = concentration_mm.map(|c| c * common.hypot(opts.volume_rel));
    if !common.is_finite()
        || !propagated_area_rel.is_finite()
        || [purity_percent, concentration_mm]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite() || v <= 0.0)
        || [purity_uncertainty_percent, concentration_uncertainty_mm]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(
            "qNMR calculation exceeded the numerical range. Check units and inputs.".into(),
        );
    }
    if let Some(p) = purity_percent.filter(|v| *v > 100.0) {
        warnings.push(warn("PURITY_OVER_100",format!("Calculated purity {p:.2}% exceeds 100%. Check proton counts, weighing and signal isolation.")));
    }
    for ow in overlaps {
        warnings.push(warn(
            "IMPURITY_OVERLAP",
            format!(
                "Possible interference near {:.3} ppm. {}",
                ow.contaminant_ppm, ow.message
            ),
        ));
    }
    Ok(QnmrResult {
        molar_ratio,
        purity_percent,
        concentration_mm,
        purity_uncertainty_percent,
        concentration_uncertainty_mm,
        per_region_purity_percent: purities,
        warnings,
        budget: Some(QnmrBudget {
            standard_area_rel,
            standard_mass_rel: std.mass_rel_uncertainty,
            standard_purity_rel: std.purity_rel_uncertainty,
            sample_mass_rel: first.mass_mg.map(|_| opts.sample_mass_rel),
            volume_rel: first.volume_ml.map(|_| opts.volume_rel),
            propagated_area_rel,
            region_sem_rel,
            region_rsd_percent,
            analyte_mean_rel,
        }),
        audit: None,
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
    fn qnmr_flags_low_snr_dispersion_and_impurity_overlap() {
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
        assert!(res.warnings.iter().any(|w| w.code == "LOW_STANDARD_SNR"));
        assert!(res.warnings.iter().any(|w| w.code == "LOW_ANALYTE_SNR"));
        assert!(res.warnings.iter().any(|w| w.code == "REGION_DISPERSION"));
        assert!(res.warnings.iter().any(|w| w.code == "IMPURITY_OVERLAP"));
    }

    #[test]
    fn mean_propagates_shared_and_independent_uncertainties_separately() {
        let mut std = sample_standard();
        std.mass_rel_uncertainty = 0.001;
        std.purity_rel_uncertainty = 0.003;
        let a = QnmrAnalyte {
            name: "A".into(),
            mw_g_mol: 100.0,
            mass_mg: Some(12.0),
            volume_ml: Some(0.6),
            proton_count: 2.0,
            integral: 200.0,
            ppm_high: Some(4.2),
            ppm_low: Some(4.0),
            snr: Some(800.0),
        };
        let b = QnmrAnalyte {
            name: "B".into(),
            proton_count: 1.0,
            integral: 100.0,
            ppm_high: Some(3.0),
            ppm_low: Some(2.8),
            ..a.clone()
        };
        let opts = QnmrOptions {
            sample_mass_rel: 0.007,
            volume_rel: 0.01,
            standard_area_rel: Some(0.004),
            analyte_area_rel: Some(0.012),
            ..Default::default()
        };
        let result = compute_qnmr_with_options(&std, &[a.clone(), b.clone()], &[], &opts).unwrap();
        let common =
            0.001f64.powi(2) + 0.003f64.powi(2) + 0.004f64.powi(2) + 0.012f64.powi(2) / 2.0;
        let p_rel = result.purity_uncertainty_percent.unwrap() / result.purity_percent.unwrap();
        let c_rel = result.concentration_uncertainty_mm.unwrap() / result.concentration_mm.unwrap();
        assert!((p_rel - (common + 0.007f64.powi(2)).sqrt()).abs() < 1e-12);
        assert!((c_rel - (common + 0.010f64.powi(2)).sqrt()).abs() < 1e-12);
        let mut high = b;
        high.integral = 120.0;
        let result = compute_qnmr_with_options(&std, &[a, high], &[], &opts).unwrap();
        let budget = result.budget.unwrap();
        assert!((budget.propagated_area_rel - 0.012 * 1.0f64.hypot(1.2) / 2.2).abs() < 1e-12);
        assert!((budget.analyte_mean_rel - 0.1 / 1.1).abs() < 1e-12);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "REGION_DISPERSION")
        );
    }

    #[test]
    fn rejects_inconsistent_specimens_and_numerical_overflow() {
        let std = sample_standard();
        let a = QnmrAnalyte {
            name: "R".into(),
            mw_g_mol: 120.0,
            mass_mg: Some(10.0),
            volume_ml: None,
            proton_count: 1.0,
            integral: 100.0,
            ppm_high: None,
            ppm_low: None,
            snr: None,
        };
        let mut b = a.clone();
        b.mass_mg = None;
        assert!(compute_qnmr(&std, &[a.clone(), b], &[]).is_err());
        let invalid = QnmrOptions {
            sample_mass_rel: -0.1,
            ..Default::default()
        };
        assert!(compute_qnmr_with_options(&std, std::slice::from_ref(&a), &[], &invalid).is_err());
        let mut huge = a;
        huge.integral = f64::MAX;
        huge.mw_g_mol = 1e12;
        assert!(compute_qnmr(&std, &[huge], &[]).is_err());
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
