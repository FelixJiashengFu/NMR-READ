//! Calibrated, non-overlapping qNMR windows shared by Studio and the CLI.
use super::{area_rel, compute_qnmr_with_options, validate_separation, warn};
use crate::measure::{Region, check_batch_axis};
use crate::peaks::{ClippedArea, clipped_area};
use crate::solvents::find_impurity_overlaps;
use nmr_core::{
    Nucleus, QnmrAnalyte, QnmrAudit, QnmrMethod, QnmrResult, QnmrSignal, QnmrStandard, QnmrWarning,
    QnmrWindow, Signal1D, estimate_noise_sigma,
};
use std::collections::HashMap;

fn resolve<'a>(regions: &'a [Region], method: &QnmrMethod) -> Result<Vec<&'a Region>, String> {
    let mut names = HashMap::new();
    for r in regions {
        let name = r.label.trim();
        if name.is_empty() || name.contains(char::is_control) || names.insert(name, r).is_some() {
            return Err("Each qNMR region needs a unique, nonempty single-line label.".into());
        }
    }
    if method.analyte_regions.is_empty() {
        return Err("Select at least one analyte region.".into());
    }
    std::iter::once(&method.standard)
        .chain(&method.analyte_regions)
        .map(|signal| {
            names.get(signal.region.trim()).copied().ok_or_else(|| {
                format!(
                    "Missing qNMR region '{}'. Check renamed or removed regions.",
                    signal.region
                )
            })
        })
        .collect()
}

fn check_bounds(
    sig: &Signal1D,
    regions: &[&Region],
    noise: Option<[f64; 2]>,
) -> Result<(), String> {
    let mut windows: Vec<_> = regions.iter().map(|r| (*r).clone()).collect();
    if let Some([from_ppm, to_ppm]) = noise {
        windows.push(Region {
            label: "noise".into(),
            from_ppm,
            to_ppm,
        });
    }
    check_batch_axis(sig, &windows, &mut None)?;
    if Nucleus::parse(&sig.meta.axis.nucleus) != Nucleus::H1 {
        return Err("Proton-count qNMR requires a 1H spectrum.".into());
    }
    let first = sig.meta.axis.index_to_ppm(0, sig.len());
    let last = sig.meta.axis.index_to_ppm(sig.len() - 1, sig.len());
    if !first.is_finite()
        || !last.is_finite()
        || first <= last
        || sig.data.iter().any(|sample| !sample.re.is_finite())
    {
        return Err("qNMR needs a finite ppm axis and finite real intensities.".into());
    }
    for r in &windows {
        if !r.from_ppm.is_finite() || !r.to_ppm.is_finite() || r.from_ppm == r.to_ppm {
            return Err(format!("{} requires distinct, finite ppm limits.", r.label));
        }
    }
    validate_separation(
        &windows
            .iter()
            .map(|r| (r.from_ppm, r.to_ppm))
            .collect::<Vec<_>>(),
    )
}

fn samples<'a>(
    sig: &'a Signal1D,
    window: &'a ClippedArea,
) -> impl Iterator<Item = (f64, f64)> + 'a {
    window.indices.clone().filter_map(|i| {
        let ppm = sig.meta.axis.index_to_ppm(i, sig.len());
        (ppm >= window.low && ppm <= window.high).then(|| (ppm, sig.data[i].re))
    })
}

fn noise_sigma(sig: &Signal1D, noise: Option<[f64; 2]>) -> Result<Option<f64>, String> {
    let Some([x, y]) = noise else {
        let sigma = estimate_noise_sigma(&sig.real());
        return Ok((sigma > 0.0 && sigma.is_finite()).then_some(sigma));
    };
    let window = clipped_area(sig, x, y).ok_or("Invalid qNMR noise interval.")?;
    let (mut count, mut mean, mut m2) = (0usize, 0.0, 0.0);
    for (_, v) in samples(sig, &window) {
        count += 1;
        let delta = v - mean;
        mean += delta / count as f64;
        m2 += delta * (v - mean);
    }
    if count < 16 || !m2.is_finite() || m2 <= 0.0 {
        return Err(
            "Noise interval needs at least 16 signal-free samples with nonzero variance.".into(),
        );
    }
    Ok(Some((m2 / (count - 1) as f64).sqrt()))
}

fn area(w: &ClippedArea, local: bool) -> f64 {
    if local {
        w.area - 0.5 * (w.high_y + w.low_y) * (w.high - w.low)
    } else {
        w.area
    }
}

fn limit_sensitivity(sig: &Signal1D, w: &ClippedArea, local: bool, integral: f64) -> Option<f64> {
    let step = sig.meta.axis.bin_width_ppm(sig.len());
    if w.high - w.low <= 2.0 * step
        || w.high + step > sig.meta.axis.index_to_ppm(0, sig.len())
        || w.low - step < sig.meta.axis.index_to_ppm(sig.len() - 1, sig.len())
    {
        return None;
    }
    let contracted = clipped_area(sig, w.high - step, w.low + step)?;
    let expanded = clipped_area(sig, w.high + step, w.low - step)?;
    let delta = |part: &ClippedArea| (area(part, local) / integral - 1.0).abs() * 100.0;
    let (a, b) = (delta(&contracted), delta(&expanded));
    (a.is_finite() && b.is_finite()).then_some(a.max(b))
}

fn measure_window(
    sig: &Signal1D,
    r: &Region,
    signal: &QnmrSignal,
    sigma: Option<f64>,
    local: bool,
    supplied: Option<f64>,
    warnings: &mut Vec<QnmrWarning>,
) -> Result<QnmrWindow, String> {
    let w = clipped_area(sig, r.from_ppm, r.to_ppm)
        .ok_or_else(|| format!("Invalid window '{}'.", r.label))?;
    let integral = area(&w, local);
    let (mut height, mut min, mut scale, mut n) = (0.0_f64, 0.0_f64, 0.0_f64, 0);
    for (ppm, y) in samples(sig, &w) {
        let t = (w.high - ppm) / (w.high - w.low);
        let y_corr = if local {
            y - (w.high_y + t * (w.low_y - w.high_y))
        } else {
            y
        };
        height = height.max(y_corr);
        min = min.min(y_corr);
        scale = scale.max(y.abs());
        n += 1;
    }
    if n < 3 {
        return Err(format!(
            "{} contains fewer than three sampled points. Widen the integration limits.",
            r.label
        ));
    }
    if !integral.is_finite()
        || integral <= 64.0 * f64::EPSILON * scale * (w.high - w.low)
        || height <= 0.0
    {
        return Err(format!(
            "{} has no positive signed area above numerical noise. Check phase and baseline.",
            r.label
        ));
    }
    if -min > 0.2 * height {
        warnings.push(warn(
            "NEGATIVE_LOBE",
            format!(
                "{} contains a negative lobe above 20% of its positive height. Check phasing.",
                r.label
            ),
        ));
    }
    let sensitivity = limit_sensitivity(sig, &w, local, integral);
    if let Some(delta) = sensitivity.filter(|v| *v > 2.0) {
        warnings.push(warn("LIMIT_SENSITIVE",format!("{} area changes by {delta:.2}% when moving the limits one bin. Inspect baseline and neighbours.",r.label)));
    } else if sensitivity.is_none() {
        warnings.push(warn(
            "LIMIT_CHECK_UNAVAILABLE",
            format!("Cannot test both one-bin limit changes for {}.", r.label),
        ));
    }
    let snr = sigma.map(|s| height / s).filter(|v| v.is_finite());
    Ok(QnmrWindow {
        label: r.label.trim().into(),
        ppm_high: w.high,
        ppm_low: w.low,
        proton_count: signal.protons,
        integral,
        snr,
        area_rel_uncertainty: area_rel(snr, supplied),
        limit_sensitivity_percent: sensitivity,
        molar_ratio: None,
        purity_percent: None,
        concentration_mm: None,
    })
}

/// Measure the selected resonances from the *current* spectrum. Relative integral
/// display scaling is intentionally independent of internal-standard quantification.
pub fn evaluate_qnmr(
    sig: &Signal1D,
    regions: &[Region],
    local_baseline: bool,
    method: &QnmrMethod,
) -> Result<QnmrResult, String> {
    let selected = resolve(regions, method)?;
    check_bounds(sig, &selected, method.noise_ppm)?;
    let sigma = noise_sigma(sig, method.noise_ppm)?;
    let mut warnings = Vec::new();
    let mut windows = Vec::with_capacity(selected.len());
    for (i, (region, signal)) in selected
        .iter()
        .zip(std::iter::once(&method.standard).chain(&method.analyte_regions))
        .enumerate()
    {
        let supplied = if i == 0 {
            method.options.standard_area_rel
        } else {
            method.options.analyte_area_rel
        };
        windows.push(measure_window(
            sig,
            region,
            signal,
            sigma,
            local_baseline,
            supplied,
            &mut warnings,
        )?);
        if let Some(solvent) = method.solvent {
            for overlap in find_impurity_overlaps(
                &[(region.from_ppm, region.to_ppm)],
                solvent,
                &Nucleus::H1,
                0.05,
            ) {
                let role = if i == 0 { "standard" } else { "analyte" };
                warnings.push(warn(
                    "IMPURITY_OVERLAP",
                    format!(
                        "{} ({role}): possible {} {} near {:.3} ppm. Verify on the spectrum.",
                        region.label,
                        overlap.contaminant_name,
                        overlap.contaminant_group,
                        overlap.contaminant_ppm
                    ),
                ));
            }
        }
    }
    let reference = &windows[0];
    let standard = QnmrStandard {
        name: method.standard_name.clone(),
        mw_g_mol: method.standard_mw_g_mol,
        mass_mg: method.standard_mass_mg,
        purity_fraction: method.standard_purity_fraction,
        proton_count: reference.proton_count,
        integral: reference.integral,
        snr: reference.snr,
        mass_rel_uncertainty: method.standard_mass_rel,
        purity_rel_uncertainty: method.standard_purity_rel,
    };
    let analytes: Vec<_> = windows[1..]
        .iter()
        .map(|r| QnmrAnalyte {
            name: format!("{} ({})", method.analyte_name, r.label),
            mw_g_mol: method.analyte_mw_g_mol,
            mass_mg: method.sample_mass_mg,
            volume_ml: method.volume_ml,
            proton_count: r.proton_count,
            integral: r.integral,
            ppm_high: Some(r.ppm_high),
            ppm_low: Some(r.ppm_low),
            snr: r.snr,
        })
        .collect();
    let mut result = compute_qnmr_with_options(&standard, &analytes, &[], &method.options)?;
    let n_std = standard.mass_mg * standard.purity_fraction / standard.mw_g_mol;
    for (i, row) in windows[1..].iter_mut().enumerate() {
        let ratio = (row.integral / row.proton_count) / (standard.integral / standard.proton_count);
        row.molar_ratio = Some(ratio);
        row.purity_percent = result.per_region_purity_percent.get(i).copied();
        row.concentration_mm = method.volume_ml.map(|v| 1000.0 * ratio * n_std / v);
        if row
            .concentration_mm
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err("Per-region concentration is outside the numerical range.".into());
        }
    }
    result.warnings.extend(warnings);
    result.audit = Some(QnmrAudit {
        method: method.clone(),
        spectrum_title: sig.meta.title.clone(),
        nucleus: sig.meta.axis.nucleus.clone(),
        points: sig.len(),
        bin_width_ppm: sig.meta.axis.bin_width_ppm(sig.len()),
        local_baseline,
        noise_sigma: sigma,
        windows,
    });
    Ok(result)
}
