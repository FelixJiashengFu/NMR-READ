//! Relative integration on a phased, real 1D spectrum. Pattern suggestions
//! compare resolved positive lines to simple first-order templates. They do not
//! establish coupling, identity, proton counts or absolute concentration.

use crate::peaks::{ClippedArea, apex_offset, clipped_area};
use nmr_core::{Domain, Signal1D, estimate_noise_sigma};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fmt::Write};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub label: String,
    pub from_ppm: f64,
    pub to_ppm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeasureOptions {
    /// Subtract the straight line through the interpolated endpoints.
    pub local_baseline: bool,
    /// Zero-based region index and its assigned relative integral.
    pub reference: Option<(usize, f64)>,
    /// Override the observing frequency for line spacing only.
    pub sf_mhz: Option<f64>,
    /// Minimum positive height and rise/fall in multiples of global noise.
    pub snr: f64,
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            local_baseline: false,
            reference: None,
            sf_mhz: None,
            snr: 6.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Measurement {
    pub label: String,
    /// Actual clipped limits, always high to low.
    pub from_ppm: f64,
    pub to_ppm: f64,
    /// Signed real area in intensity × ppm, with the selected baseline treatment.
    pub area: f64,
    pub relative: Option<f64>,
    pub is_reference: bool,
    pub local_baseline: bool,
    pub sf_mhz: Option<f64>,
    pub lines_ppm: Vec<f64>,
    /// s/d/t/q for simple candidates, m for unresolved or complex, empty if no lines.
    pub suggestion: String,
    /// Mean adjacent line spacing for d/t/q candidates, when calibrated.
    pub spacing_hz: Option<f64>,
}

/// Observing frequency available for first-order spacing estimates.
pub fn measurement_sf_mhz(sig: &Signal1D) -> Option<f64> {
    sig.known_sf_mhz()
}

fn threshold(sig: &Signal1D, snr: f64) -> Result<f64, String> {
    if sig.domain != Domain::Frequency || sig.len() < 2 {
        return Err("Quantification requires a 1D frequency-domain spectrum with at least two points. Process an FID with --fft first.".into());
    }
    if !snr.is_finite() || snr <= 0.0 {
        return Err("The SNR threshold must be finite and positive.".into());
    }
    let axis = &sig.meta.axis;
    let first = axis.index_to_ppm(0, sig.len());
    let last = axis.index_to_ppm(sig.len() - 1, sig.len());
    if !first.is_finite()
        || !last.is_finite()
        || first <= last
        || !axis.spectrometer_freq_mhz.is_finite()
        || axis.spectrometer_freq_mhz <= 0.0
    {
        return Err("A finite, calibrated ppm axis is required.".into());
    }
    let y = sig.real();
    if y.iter().any(|v| !v.is_finite()) {
        return Err("Cannot quantify non-finite real samples.".into());
    }
    let min_height = estimate_noise_sigma(&y) * snr;
    if !min_height.is_finite() {
        return Err("Invalid noise threshold.".into());
    }
    Ok(min_height)
}

#[derive(Debug)]
struct Line {
    ppm: f64,
    height: f64,
}

/// Interior positive local maxima. Reject one-sided edge bins because a
/// truncated line cannot be distinguished from the tail of a stronger signal.
fn lines(sig: &Signal1D, min_height: f64, window: &ClippedArea, baseline: bool) -> Vec<Line> {
    let axis = &sig.meta.axis;
    let n = sig.len();
    let height = |i: usize| {
        let value = sig.data[i].re;
        if baseline {
            let t = (window.high - axis.index_to_ppm(i, n)) / (window.high - window.low);
            value - (window.high_y + t * (window.low_y - window.high_y))
        } else {
            value
        }
    };
    // A pure height threshold reports many small fluctuations on broad
    // peaks. Track a pending apex until the trace drops by the threshold,
    // with a 5% height floor for very smooth or noiseless spectra.
    let excursion = |y: f64| min_height.max(0.05 * y);
    let mut lines = Vec::new();
    let mut valley = height(window.indices.start);
    let mut pending: Option<(usize, f64)> = None;
    for i in window.indices.clone().skip(1) {
        let y = height(i);
        if let Some((apex, top)) = pending {
            if y > top {
                pending = Some((i, y));
            } else if top - y >= excursion(top) {
                let delta = apex_offset(height(apex - 1), top, height(apex + 1));
                let ppm = axis.ppm_at(apex as f64 + delta, n);
                if ppm >= window.low && ppm <= window.high {
                    lines.push(Line { ppm, height: top });
                }
                pending = None;
                valley = y;
            }
        } else {
            valley = valley.min(y);
            if y > 0.0 && y >= min_height && y - valley >= excursion(y) {
                pending = Some((i, y));
            }
        }
    }
    lines
}

/// Construct editable downfield-first regions around positive maxima. Touching
/// or overlapping windows are merged so each sample contributes only once.
pub fn auto_regions(sig: &Signal1D, snr: f64, padding_ppm: f64) -> Result<Vec<Region>, String> {
    if !padding_ppm.is_finite() || padding_ppm <= 0.0 {
        return Err("Region padding must be finite and positive.".into());
    }
    let min_height = threshold(sig, snr)?;
    let window = clipped_area(sig, f64::MIN, f64::MAX).ok_or("Empty spectral window.")?;
    let mut regions: Vec<Region> = Vec::new();
    let epsilon = sig.meta.axis.bin_width_ppm(sig.len()) * 1e-8;
    for line in lines(sig, min_height, &window, false) {
        let high = (line.ppm + padding_ppm).min(window.high);
        let low = (line.ppm - padding_ppm).max(window.low);
        if let Some(last) = regions.last_mut().filter(|r| high + epsilon >= r.to_ppm) {
            last.to_ppm = low;
        } else {
            regions.push(Region {
                label: String::new(),
                from_ppm: high,
                to_ppm: low,
            });
        }
    }
    // Re-check the rise and fall *inside* each merged window. A slow drift
    // across the entire spectrum can otherwise seed many line-free regions.
    regions.retain(|r| {
        clipped_area(sig, r.from_ppm, r.to_ppm)
            .is_some_and(|part| !lines(sig, min_height, &part, false).is_empty())
    });
    for (i, region) in regions.iter_mut().enumerate() {
        region.label = format!("R{}", i + 1);
    }
    Ok(regions)
}

/// Conservative heuristic. Reject close-to-unresolved or distant lines, uneven
/// spacing (>10% deviation), and inconsistent Pascal heights (>25% deviation
/// from mean height per unit weight). These limits are not physical constants.
fn suggest(lines: &[Line], step: f64, sf: Option<f64>) -> (&'static str, Option<f64>) {
    let (kind, weights): (_, &[f64]) = match lines.len() {
        0 => return ("", None),
        1 => return ("s", None),
        2 => ("d", &[1.0, 1.0]),
        3 => ("t", &[1.0, 2.0, 1.0]),
        4 => ("q", &[1.0, 3.0, 3.0, 1.0]),
        _ => return ("m", None),
    };
    let spacing = (lines[0].ppm - lines[lines.len() - 1].ppm) / (lines.len() - 1) as f64;
    let hz = sf.map(|freq| spacing * freq);
    let mean = lines
        .iter()
        .zip(weights)
        .map(|(p, w)| p.height / w)
        .sum::<f64>()
        / weights.len() as f64;
    if spacing < (3.0 - 1e-8) * step
        || spacing > 0.1
        || hz.is_some_and(|v| v > 25.0)
        || lines
            .windows(2)
            .any(|p| (p[0].ppm - p[1].ppm - spacing).abs() > 0.10 * spacing)
        || lines
            .iter()
            .zip(weights)
            .any(|(p, w)| (p.height / w - mean).abs() > 0.25 * mean)
    {
        ("m", None)
    } else {
        (kind, hz)
    }
}

/// Measure each named region independently, preserving input order. Endpoints
/// are interpolated and clipped to sampled coordinates. Overlap is allowed.
pub fn quantify(
    sig: &Signal1D,
    regions: &[Region],
    opts: &MeasureOptions,
) -> Result<Vec<Measurement>, String> {
    if regions.is_empty() {
        return Err("No regions to measure. Add a region or adjust the SNR threshold.".into());
    }
    if opts.sf_mhz.is_some_and(|sf| !sf.is_finite() || sf <= 0.0) {
        return Err("Observing frequency must be finite and positive in MHz.".into());
    }
    if opts
        .reference
        .is_some_and(|(idx, target)| idx >= regions.len() || !target.is_finite() || target <= 0.0)
    {
        return Err("Choose an existing reference region and a positive, finite target.".into());
    }
    let min_height = threshold(sig, opts.snr)?;
    let sf = opts.sf_mhz.or_else(|| measurement_sf_mhz(sig));
    let step = sig.meta.axis.bin_width_ppm(sig.len());
    let mut names = HashSet::new();
    let mut rows = Vec::with_capacity(regions.len());
    for (idx, r) in regions.iter().enumerate() {
        let label = r.label.trim();
        if label.is_empty() || label.contains(char::is_control) || !names.insert(label) {
            return Err("Region labels must be unique, nonempty and single-line.".into());
        }
        if !r.from_ppm.is_finite() || !r.to_ppm.is_finite() {
            return Err(format!("Region {label} needs finite ppm limits."));
        }
        let window = clipped_area(sig, r.from_ppm, r.to_ppm)
            .ok_or_else(|| format!("Region {label} has no width within the sampled spectrum."))?;
        let mut area = window.area;
        let width = window.high - window.low;
        let baseline = 0.5 * (window.high_y + window.low_y) * width;
        if opts.local_baseline {
            area -= baseline;
        }
        if !area.is_finite() {
            return Err(format!("Non-finite area in region {label}."));
        }
        let is_reference = opts.reference.is_some_and(|(i, _)| i == idx);
        if is_reference {
            let peak = sig.data[window.indices.clone()]
                .iter()
                .map(|z| z.re.abs())
                .fold(0.0, f64::max);
            if area <= 64.0 * f64::EPSILON * peak * width {
                return Err(format!(
                    "Reference {label} must have positive area above numerical noise. Check phase and limits."
                ));
            }
        }
        let peaks = lines(sig, min_height, &window, opts.local_baseline);
        let (suggestion, spacing_hz) = suggest(&peaks, step, sf);
        rows.push(Measurement {
            label: label.to_owned(),
            from_ppm: window.high,
            to_ppm: window.low,
            area,
            relative: None,
            is_reference,
            local_baseline: opts.local_baseline,
            sf_mhz: sf,
            lines_ppm: peaks.iter().map(|p| p.ppm).collect(),
            suggestion: suggestion.to_owned(),
            spacing_hz,
        });
    }
    if let Some((idx, target)) = opts.reference {
        let reference = rows[idx].area;
        for row in &mut rows {
            let relative = row.area / reference * target;
            if !relative.is_finite() {
                return Err(format!("Relative integral overflow for {}.", row.label));
            }
            row.relative = Some(relative);
        }
    }
    Ok(rows)
}

/// Validate that a spectrum is a frequency-domain 1D signal whose nucleus
/// matches the batch and whose sampled ppm axis covers every region.
///
/// Each input may have a different sample count, field strength, and ppm span.
/// The same physical integration limits must be available in every spectrum.
pub fn check_batch_axis(
    sig: &Signal1D,
    regions: &[Region],
    nucleus: &mut Option<String>,
) -> Result<(), String> {
    if sig.domain != Domain::Frequency || sig.len() < 2 {
        return Err(
            "Batch inputs must be frequency-domain 1D spectra with at least two points.".into(),
        );
    }
    let axis = &sig.meta.axis;
    let label = axis
        .nucleus
        .replace([' ', '^', '<', '>'], "")
        .to_ascii_uppercase();
    if label.is_empty() {
        return Err("Missing nucleus label for batch comparison.".into());
    }
    let first = nucleus.get_or_insert_with(|| label.clone());
    if *first != label {
        return Err(format!("Incompatible nucleus {label}. Expected {first}."));
    }
    let high = axis.index_to_ppm(0, sig.len());
    let low = axis.index_to_ppm(sig.len() - 1, sig.len());
    let tol = 64.0 * f64::EPSILON * high.abs().max(low.abs()).max(1.0);
    for region in regions {
        if region.from_ppm.max(region.to_ppm) > high + tol
            || region.from_ppm.min(region.to_ppm) < low - tol
        {
            return Err(format!(
                "Sampled axis {high:.6} to {low:.6} ppm does not fully cover region {}.",
                region.label
            ));
        }
    }
    Ok(())
}

pub fn measurements_csv(rows: &[Measurement]) -> String {
    let mut out = String::from(
        "label,from_ppm,to_ppm,area,relative,is_reference,local_baseline,sf_mhz,suggestion,spacing_hz,lines_ppm\n",
    );
    let number = |n: Option<f64>| n.map(|v| v.to_string()).unwrap_or_default();
    for row in rows {
        let label = row.label.replace('"', "\"\"");
        // Avoid formula evaluation when a user-supplied label opens in a spreadsheet.
        let prefix = if label.starts_with(['=', '+', '-', '@']) {
            "'"
        } else {
            ""
        };
        let lines = row
            .lines_ppm
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(";");
        let _ = writeln!(
            out,
            "\"{prefix}{label}\",{},{},{},{},{},{},{},{},{},\"{lines}\"",
            row.from_ppm,
            row.to_ppm,
            row.area,
            number(row.relative),
            row.is_reference,
            row.local_baseline,
            number(row.sf_mhz),
            row.suggestion,
            number(row.spacing_hz)
        );
    }
    out
}

/// Format measurements for one or more named sources as CSV.
///
/// For a single source this matches [`measurements_csv`] with no `source` column.
/// For multiple sources a leading `source` column is prepended to match CLI
/// `quantify --also` output.
pub fn batch_measurements_csv(samples: &[(&str, &[Measurement])]) -> String {
    if let [(_, only)] = samples {
        return measurements_csv(only);
    }
    let mut out = String::new();
    for (source, rows) in samples {
        let table = measurements_csv(rows);
        let mut lines = table.lines();
        let header = lines
            .next()
            .expect("measurements_csv always includes a header");
        if out.is_empty() {
            let _ = writeln!(out, "source,{header}");
        }
        let name = source.replace('"', "\"\"");
        let prefix = if name.trim_start().starts_with(['=', '+', '-', '@']) {
            "'"
        } else {
            ""
        };
        // Region labels cannot contain line breaks.
        for line in lines {
            let _ = writeln!(out, "\"{prefix}{name}\",{line}");
        }
    }
    out
}
