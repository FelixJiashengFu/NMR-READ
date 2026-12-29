//! Automated first-order NMR multiplet analysis (Hoye inverted splitting tree)
//! and publication-ready journal report formatters (ACS, RSC, Angewandte, Nature).

use crate::deconv::{GsdOptions, deconvolve_1d};
use nmr_core::solvents::{Nucleus, parse_solvent_id};
use nmr_core::{
    FittedPeak, IntegralRegion, JCoupling, JournalFormat, JournalStyle, Multiplet, MultipletReport,
    Signal1D,
};
use serde::{Deserialize, Serialize};
use std::fmt::Write;

/// Configuration for automated multiplet clustering and J-coupling tree extraction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipletOptions {
    /// Maximum scalar coupling constant in Hz for merging adjacent lines into one multiplet.
    pub max_j_hz: f64,
    /// Tolerance in Hz for grouping equal J-couplings into `t`, `q`, `quint`, etc.
    pub j_merge_tol_hz: f64,
    /// Minimum FWHM (Hz) to classify a singlet as a broad singlet (`"br s"`).
    pub broad_fwhm_hz: f64,
    /// Minimum outer-line area ratio (`min/max`) required for doublet symmetry acceptance.
    pub min_area_ratio: f64,
}

impl Default for MultipletOptions {
    fn default() -> Self {
        Self {
            max_j_hz: 18.0,
            j_merge_tol_hz: 0.4,
            broad_fwhm_hz: 5.0,
            min_area_ratio: 0.55,
        }
    }
}

/// Analyze multiplets from pre-fitted deconvoluted peaks and optional user integral regions.
///
/// Implements the Hoye (1994, 2002) inverted splitting tree for `s`, `br s`, `d`, `t`, `q`,
/// `quint`, `sext`, `sept`, `oct`, `dd`, `dt`, `td`, `dq`, `ddd`, and fallback `m`.
pub fn analyze_multiplets(
    sig: &Signal1D,
    peaks: &[FittedPeak],
    regions: Option<&[IntegralRegion]>,
    opts: &MultipletOptions,
) -> Vec<Multiplet> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let Some(sf_mhz) = sig.known_sf_mhz() else {
        return Vec::new();
    };
    let global_median_fwhm = median_fwhm_hz(peaks);

    let mut groups: Vec<(Vec<&FittedPeak>, Option<&IntegralRegion>)> = Vec::new();
    if let Some(regs) = regions.filter(|r| !r.is_empty()) {
        for reg in regs {
            let lo = reg.ppm_low.min(reg.ppm_high);
            let hi = reg.ppm_low.max(reg.ppm_high);
            let mut in_reg: Vec<&FittedPeak> = peaks
                .iter()
                .filter(|p| p.ppm >= lo && p.ppm <= hi)
                .collect();
            if !in_reg.is_empty() {
                in_reg.sort_by(|a, b| a.ppm.total_cmp(&b.ppm));
                groups.push((in_reg, Some(reg)));
            }
        }
    } else {
        let mut sorted: Vec<&FittedPeak> = peaks.iter().collect();
        sorted.sort_by(|a, b| a.ppm.total_cmp(&b.ppm));
        let max_j = opts.max_j_hz.max(0.5);
        for pk in sorted {
            if let Some((last_group, _)) = groups.last_mut() {
                let prev = *last_group.last().unwrap();
                let gap_hz = (pk.ppm - prev.ppm).abs() * sf_mhz;
                if gap_hz <= max_j {
                    last_group.push(pk);
                    continue;
                }
            }
            groups.push((vec![pk], None));
        }
    }

    let mut multiplets: Vec<Multiplet> = groups
        .into_iter()
        .map(|(grp, reg)| classify_group(&grp, reg, sf_mhz, global_median_fwhm, opts))
        .collect();

    // When no external reference integral regions are supplied, normalize relative to
    // the smallest non-trivial multiplet area so relative proton counts remain readable.
    if regions.is_none_or(|r| r.is_empty()) && !multiplets.is_empty() {
        let max_raw = multiplets
            .iter()
            .map(|m| m.raw_integral.abs())
            .fold(0.0_f64, f64::max);
        let min_raw = multiplets
            .iter()
            .map(|m| m.raw_integral.abs())
            .filter(|&a| a >= 0.05 * max_raw && a > 0.0)
            .fold(f64::INFINITY, f64::min);
        if min_raw.is_finite() && min_raw > 0.0 {
            for m in &mut multiplets {
                m.normalized_integral = m.raw_integral / min_raw;
            }
        }
    }

    multiplets.sort_by(|a, b| b.center_ppm.total_cmp(&a.center_ppm));
    multiplets
}

/// Convenience wrapper: run default GSD + Voigt deconvolution and extract multiplets directly.
pub fn analyze_multiplets_from_signal(
    sig: &Signal1D,
    opts: &MultipletOptions,
) -> Result<Vec<Multiplet>, String> {
    let deconv = deconvolve_1d(sig, &GsdOptions::default())?;
    Ok(analyze_multiplets(sig, &deconv.peaks, None, opts))
}

fn median_fwhm_hz(peaks: &[FittedPeak]) -> f64 {
    let mut w: Vec<f64> = peaks
        .iter()
        .map(|p| p.fwhm_hz.abs())
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if w.is_empty() {
        return 1.0;
    }
    w.sort_by(f64::total_cmp);
    w[w.len() / 2]
}

fn classify_group(
    group: &[&FittedPeak],
    reg: Option<&IntegralRegion>,
    sf_mhz: f64,
    global_median_fwhm: f64,
    opts: &MultipletOptions,
) -> Multiplet {
    let total_area: f64 = group.iter().map(|p| p.area.abs().max(1e-12)).sum();
    let center_ppm: f64 = group
        .iter()
        .map(|p| p.ppm * p.area.abs().max(1e-12))
        .sum::<f64>()
        / total_area.max(1e-12);

    let (ppm_high, ppm_low, raw_integral, normalized_integral) = if let Some(r) = reg {
        (
            r.ppm_high.max(r.ppm_low),
            r.ppm_high.min(r.ppm_low),
            r.raw_integral,
            r.normalized_integral,
        )
    } else {
        let hi = group
            .iter()
            .map(|p| p.ppm + p.fwhm_ppm.abs())
            .fold(f64::NEG_INFINITY, f64::max);
        let lo = group
            .iter()
            .map(|p| p.ppm - p.fwhm_ppm.abs())
            .fold(f64::INFINITY, f64::min);
        (hi, lo, total_area, total_area)
    };

    let mut peak_ppms: Vec<f64> = group.iter().map(|p| p.ppm).collect();
    peak_ppms.sort_by(|a, b| b.total_cmp(a));

    let (multiplicity, couplings) = match group.len() {
        1 => {
            let p = group[0];
            let broad_thresh = opts.broad_fwhm_hz.max(3.0 * global_median_fwhm);
            let code = if p.is_broad || p.fwhm_hz > broad_thresh {
                "br s"
            } else {
                "s"
            };
            (code.to_string(), Vec::new())
        }
        2 => {
            let a0 = group[0].area.abs();
            let a1 = group[1].area.abs();
            let ratio = a0.min(a1) / a0.max(a1).max(1e-30);
            let j_hz = (group[1].ppm - group[0].ppm).abs() * sf_mhz;
            if ratio >= opts.min_area_ratio && j_hz > 0.0 && j_hz <= opts.max_j_hz {
                (
                    "d".to_string(),
                    vec![JCoupling {
                        j_hz,
                        multiplicity: "d".to_string(),
                        count: 1,
                    }],
                )
            } else {
                ("m".to_string(), Vec::new())
            }
        }
        _ => match hoye_extract_couplings(group, sf_mhz, opts) {
            Some(js) => group_couplings(js, opts.j_merge_tol_hz),
            None => ("m".to_string(), Vec::new()),
        },
    };

    Multiplet {
        center_ppm,
        ppm_high,
        ppm_low,
        multiplicity,
        couplings,
        raw_integral,
        normalized_integral,
        peak_ppms,
        label: group.iter().find_map(|p| p.label.clone()),
    }
}

/// Quantize peak areas into integer splitting-tree weights summing to a power of 2 (`2..=256`).
fn quantize_hoye_weights(areas: &[f64]) -> Option<Vec<usize>> {
    let n = areas.len();
    if n < 3 {
        return None;
    }
    let u_edge = 0.5 * (areas[0] + areas[n - 1]);
    if u_edge <= 1e-15 {
        return None;
    }
    let raw_weights: Vec<usize> = areas
        .iter()
        .map(|&a| (a / u_edge).round().max(1.0) as usize)
        .collect();
    let sum_w: usize = raw_weights.iter().sum();
    if sum_w.is_power_of_two() && (2..=256).contains(&sum_w) {
        return Some(raw_weights);
    }

    // Re-scale against nearest power of 2 when outer lines carry slight integration noise.
    let total_area: f64 = areas.iter().sum();
    let mut best_pow2 = 4usize;
    let mut best_diff = usize::MAX;
    for k in 2..=8 {
        let p2 = 1usize << k;
        let diff = sum_w.abs_diff(p2);
        if diff < best_diff {
            best_diff = diff;
            best_pow2 = p2;
        }
    }
    if best_diff * 10 > best_pow2.max(10) {
        return None;
    }
    let u_ref = total_area / best_pow2 as f64;
    if (u_ref - u_edge).abs() > 0.30 * u_ref {
        return None;
    }
    let refined: Vec<usize> = areas
        .iter()
        .map(|&a| (a / u_ref).round().max(1.0) as usize)
        .collect();
    let ref_sum: usize = refined.iter().sum();
    if ref_sum == best_pow2 {
        Some(refined)
    } else {
        None
    }
}

/// Inverted splitting tree (Hoye 1994, 2002): iteratively peels the smallest outer coupling `J`
/// until the multiplet collapses to a single parent line.
fn hoye_extract_couplings(
    group: &[&FittedPeak],
    sf_mhz: f64,
    opts: &MultipletOptions,
) -> Option<Vec<f64>> {
    let areas: Vec<f64> = group.iter().map(|p| p.area.abs()).collect();
    let weights = quantize_hoye_weights(&areas)?;

    let mut lines: Vec<(f64, usize)> = group
        .iter()
        .zip(weights)
        .map(|(p, w)| (p.ppm * sf_mhz, w))
        .collect();
    let cluster_fwhm = median_fwhm_hz(&group.iter().copied().cloned().collect::<Vec<FittedPeak>>());
    let mut extracted = Vec::new();

    for _ in 0..10 {
        if lines.len() == 1 && lines[0].1 == 1 {
            return Some(extracted);
        }
        if lines.len() < 2 {
            return None;
        }
        let last = lines.len() - 1;
        let j_left = lines[1].0 - lines[0].0;
        let j_right = lines[last].0 - lines[last - 1].0;
        let j_cand = 0.5 * (j_left + j_right);
        if !j_cand.is_finite() || j_cand <= 0.0 || j_cand > opts.max_j_hz {
            return None;
        }
        let tol = (0.30_f64.max(0.5 * cluster_fwhm))
            .min(0.45 * j_cand)
            .max(0.12);
        if (j_left - j_right).abs() > 2.0 * tol {
            return None;
        }

        let mut rem: Vec<usize> = lines.iter().map(|&(_, w)| w).collect();
        let total_w: usize = rem.iter().sum();
        let mut parents: Vec<(f64, usize)> = Vec::new();
        let mut j_sum = 0.0;
        let mut j_weight = 0usize;

        for a in 0..lines.len() {
            while rem[a] > 0 {
                let target = lines[a].0 + j_cand;
                let partner = ((a + 1)..lines.len())
                    .filter(|&b| rem[b] > 0 && (lines[b].0 - target).abs() <= tol)
                    .min_by(|&b1, &b2| {
                        (lines[b1].0 - target)
                            .abs()
                            .total_cmp(&(lines[b2].0 - target).abs())
                    });
                let Some(b) = partner else {
                    break;
                };
                let m = rem[a].min(rem[b]);
                rem[a] -= m;
                rem[b] -= m;
                let mid = 0.5 * (lines[a].0 + lines[b].0);
                parents.push((mid, m));
                j_sum += (lines[b].0 - lines[a].0) * m as f64;
                j_weight += m;
            }
        }

        let unmatched: usize = rem.iter().sum();
        if j_weight == 0 || unmatched * 10 > total_w {
            return None;
        }
        extracted.push(j_sum / j_weight as f64);
        lines = merge_parent_lines(
            parents,
            (0.25_f64.max(0.35 * cluster_fwhm)).min(0.4 * j_cand),
        );
    }
    None
}

fn merge_parent_lines(mut parents: Vec<(f64, usize)>, tol_hz: f64) -> Vec<(f64, usize)> {
    parents.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, usize)> = Vec::with_capacity(parents.len());
    for (nu, w) in parents {
        if let Some(last) = merged.last_mut()
            && (nu - last.0).abs() <= tol_hz
        {
            let tot = last.1 + w;
            last.0 = (last.0 * last.1 as f64 + nu * w as f64) / tot as f64;
            last.1 = tot;
            continue;
        }
        merged.push((nu, w));
    }
    merged
}

fn count_to_letter(count: usize) -> Option<&'static str> {
    match count {
        1 => Some("d"),
        2 => Some("t"),
        3 => Some("q"),
        4 => Some("quint"),
        5 => Some("sext"),
        6 => Some("sept"),
        7 => Some("oct"),
        8 => Some("non"),
        _ => None,
    }
}

fn group_couplings(mut js: Vec<f64>, tol_hz: f64) -> (String, Vec<JCoupling>) {
    js.sort_by(|a, b| b.total_cmp(a));
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for j in js {
        if let Some(last) = groups.last_mut()
            && (last.0 - j).abs() <= tol_hz.max(0.05)
        {
            let cnt = last.1 + 1;
            last.0 = (last.0 * last.1 as f64 + j) / cnt as f64;
            last.1 = cnt;
            continue;
        }
        groups.push((j, 1));
    }
    if groups.len() > 4 {
        return ("m".to_string(), Vec::new());
    }
    let mut code = String::new();
    let mut couplings = Vec::with_capacity(groups.len());
    for (j_hz, count) in groups {
        let Some(letter) = count_to_letter(count) else {
            return ("m".to_string(), Vec::new());
        };
        code.push_str(letter);
        couplings.push(JCoupling {
            j_hz,
            multiplicity: letter.to_string(),
            count,
        });
    }
    (code, couplings)
}

/// Format an analyzed list of multiplets into publication-ready ACS, RSC, Angewandte,
/// or Nature experimental NMR strings in PlainText, Markdown, or LaTeX.
pub fn format_multiplet_report(
    multiplets: &[Multiplet],
    nucleus: &str,
    sf_mhz: f64,
    solvent: Option<&str>,
    style: JournalStyle,
    format: JournalFormat,
) -> MultipletReport {
    let mut sorted = multiplets.to_vec();
    sorted.sort_by(|a, b| b.center_ppm.total_cmp(&a.center_ppm));

    let nuc = Nucleus::parse(nucleus);
    let is_c13 = nuc == Nucleus::C13;
    let is_h1 = nuc == Nucleus::H1;
    let header = build_header(&nuc, sf_mhz, solvent, style, format);

    let entries: Vec<String> = sorted
        .iter()
        .map(|m| format_entry(m, is_h1, is_c13, style, format))
        .collect();

    let mut text = header;
    text.push_str(&entries.join(", "));
    if style == JournalStyle::Angewandte {
        text.push_str(" ppm.");
    } else {
        text.push('.');
    }

    MultipletReport {
        nucleus: nuc.label().to_string(),
        spectrometer_freq_mhz: sf_mhz,
        solvent: solvent.map(ToString::to_string),
        style,
        format,
        multiplets: sorted,
        text,
    }
}

fn format_solvent_markup(solvent: &str, format: JournalFormat) -> String {
    match format {
        JournalFormat::PlainText => solvent.to_string(),
        JournalFormat::Markdown => parse_solvent_id(solvent)
            .map(|id| id.formula_html().to_string())
            .unwrap_or_else(|| solvent.to_string()),
        JournalFormat::Latex => match parse_solvent_id(solvent) {
            Some(nmr_core::SolventId::CdCl3) => r"\text{CDCl}_3".into(),
            Some(nmr_core::SolventId::DmsoD6) => r"\text{DMSO-}d_6".into(),
            Some(nmr_core::SolventId::D2O) => r"\text{D}_2\text{O}".into(),
            Some(nmr_core::SolventId::Cd3Od) => r"\text{CD}_3\text{OD}".into(),
            Some(nmr_core::SolventId::AcetoneD6) => r"\text{acetone-}d_6".into(),
            Some(nmr_core::SolventId::C6D6) => r"\text{C}_6\text{D}_6".into(),
            Some(nmr_core::SolventId::Cd3Cn) => r"\text{CD}_3\text{CN}".into(),
            Some(nmr_core::SolventId::Cd2Cl2) => r"\text{CD}_2\text{Cl}_2".into(),
            Some(nmr_core::SolventId::ThfD8) => r"\text{THF-}d_8".into(),
            Some(nmr_core::SolventId::TolueneD8) => r"\text{toluene-}d_8".into(),
            _ => format!(r"\text{{{solvent}}}"),
        },
    }
}

fn format_nucleus_markup(nuc: &Nucleus, format: JournalFormat) -> String {
    match (nuc, format) {
        (Nucleus::H1, JournalFormat::PlainText) => "1H NMR".into(),
        (Nucleus::H1, JournalFormat::Markdown) => "<sup>1</sup>H NMR".into(),
        (Nucleus::H1, JournalFormat::Latex) => r"$^{1}\text{H}$ NMR".into(),
        (Nucleus::C13, JournalFormat::PlainText) => "13C{1H} NMR".into(),
        (Nucleus::C13, JournalFormat::Markdown) => "<sup>13</sup>C{<sup>1</sup>H} NMR".into(),
        (Nucleus::C13, JournalFormat::Latex) => r"$^{13}\text{C}\{^{1}\text{H}\}$ NMR".into(),
        (other, _) => format!("{} NMR", other.label()),
    }
}

fn build_header(
    nuc: &Nucleus,
    sf_mhz: f64,
    solvent: Option<&str>,
    style: JournalStyle,
    format: JournalFormat,
) -> String {
    let cond = match solvent {
        Some(s) if !s.trim().is_empty() => {
            format!(
                "({:.0} MHz, {})",
                sf_mhz,
                format_solvent_markup(s.trim(), format)
            )
        }
        _ => format!("({:.0} MHz)", sf_mhz),
    };
    let delta = match format {
        JournalFormat::PlainText => "δ",
        JournalFormat::Markdown => "*δ*",
        JournalFormat::Latex => r"$\delta$",
    };
    match style {
        JournalStyle::Rsc => {
            let sub: &str = match (nuc, format) {
                (Nucleus::H1, JournalFormat::PlainText) => "δH",
                (Nucleus::H1, JournalFormat::Markdown) => "*δ*<sub>H</sub>",
                (Nucleus::H1, JournalFormat::Latex) => r"$\delta_{\text{H}}$",
                (Nucleus::C13, JournalFormat::PlainText) => "δC",
                (Nucleus::C13, JournalFormat::Markdown) => "*δ*<sub>C</sub>",
                (Nucleus::C13, JournalFormat::Latex) => r"$\delta_{\text{C}}$",
                _ => delta,
            };
            format!("{sub} {cond} ")
        }
        JournalStyle::Acs => format!("{} {cond}: {delta} ", format_nucleus_markup(nuc, format)),
        JournalStyle::Angewandte => {
            format!("{} {cond}: {delta} = ", format_nucleus_markup(nuc, format))
        }
        JournalStyle::Nature => format!("{} {cond} {delta} ", format_nucleus_markup(nuc, format)),
    }
}

fn format_entry(
    m: &Multiplet,
    is_h1: bool,
    is_c13: bool,
    style: JournalStyle,
    format: JournalFormat,
) -> String {
    let shift = if is_c13 {
        format!("{:.1}", m.center_ppm)
    } else if m.multiplicity == "m" && (m.ppm_high - m.ppm_low).abs() >= 0.01 {
        let dash = match format {
            JournalFormat::Latex => "--",
            _ => "–",
        };
        format!("{:.2}{dash}{:.2}", m.ppm_high, m.ppm_low)
    } else {
        format!("{:.2}", m.center_ppm)
    };

    if is_c13 && m.couplings.is_empty() {
        return shift;
    }

    let j_sym = match format {
        JournalFormat::PlainText => "J",
        JournalFormat::Markdown => "*J*",
        JournalFormat::Latex => "$J$",
    };
    let j_vals: Vec<String> = m
        .couplings
        .iter()
        .map(|c| format!("{:.1}", c.j_hz))
        .collect();
    let j_part = if j_vals.is_empty() {
        None
    } else if style == JournalStyle::Rsc {
        Some(format!("{j_sym} {}", j_vals.join(", ")))
    } else if format == JournalFormat::Latex {
        Some(format!(r"$J = {}\text{{ Hz}}$", j_vals.join(", ")))
    } else {
        Some(format!("{j_sym} = {} Hz", j_vals.join(", ")))
    };

    let int_part = if is_h1 && m.normalized_integral > 0.0 && m.normalized_integral.is_finite() {
        let n_h = m.normalized_integral.round().max(1.0) as usize;
        Some(format!("{n_h}H"))
    } else {
        None
    };

    let mut parts: Vec<String> = Vec::new();
    match style {
        JournalStyle::Rsc => {
            if let Some(ip) = int_part {
                parts.push(ip);
            }
            parts.push(m.multiplicity.clone());
            if let Some(jp) = j_part {
                parts.push(jp);
            }
        }
        JournalStyle::Acs | JournalStyle::Angewandte | JournalStyle::Nature => {
            parts.push(m.multiplicity.clone());
            if let Some(jp) = j_part {
                parts.push(jp);
            }
            if let Some(ip) = int_part {
                parts.push(ip);
            }
            if style == JournalStyle::Nature
                && let Some(lbl) = m.label.as_deref().filter(|s| !s.trim().is_empty())
            {
                parts.push(lbl.trim().to_string());
            }
        }
    }

    let mut out = String::new();
    let _ = write!(out, "{shift} ({})", parts.join(", "));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::fft_1d;
    use crate::synthetic::{SyntheticPreset, generate_synthetic_fid};
    use nmr_core::{AcquisitionParams, AxisMeta, Domain, LineshapeKind};
    use num_complex::Complex64;

    fn dummy_signal(sf_mhz: f64) -> Signal1D {
        Signal1D::new(
            vec![Complex64::new(0.0, 0.0); 128],
            Domain::Frequency,
            AcquisitionParams {
                axis: AxisMeta {
                    nucleus: "1H".into(),
                    spectrometer_freq_mhz: sf_mhz,
                    spectral_width_hz: 10.0 * sf_mhz,
                    offset_ppm: None,
                    carrier_ppm: 5.0,
                },
                ..Default::default()
            },
        )
    }

    /// Generate exact first-order multiplet component peaks from a center ppm and J list.
    fn synthetic_multiplet_peaks(
        center_ppm: f64,
        js_hz: &[f64],
        sf_mhz: f64,
        total_area: f64,
        fwhm_hz: f64,
    ) -> Vec<FittedPeak> {
        let mut lines = vec![(0.0_f64, 1.0_f64)];
        for &j in js_hz {
            let mut next = Vec::with_capacity(lines.len() * 2);
            for (pos, w) in lines {
                next.push((pos - 0.5 * j, w));
                next.push((pos + 0.5 * j, w));
            }
            // Merge exact/near-exact overlapping lines
            next.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut merged: Vec<(f64, f64)> = Vec::new();
            for (pos, w) in next {
                if let Some(last) = merged.last_mut()
                    && (pos - last.0).abs() < 1e-6
                {
                    last.1 += w;
                } else {
                    merged.push((pos, w));
                }
            }
            lines = merged;
        }
        let sum_w: f64 = lines.iter().map(|(_, w)| *w).sum();
        let fwhm_ppm = fwhm_hz / sf_mhz;
        lines
            .into_iter()
            .map(|(off_hz, w)| {
                let ppm = center_ppm + off_hz / sf_mhz;
                let area = total_area * (w / sum_w);
                FittedPeak {
                    ppm,
                    hz: (ppm - 5.0) * sf_mhz,
                    height: area / (0.5 * std::f64::consts::PI * fwhm_ppm),
                    fwhm_ppm,
                    fwhm_hz,
                    lorentzian_fraction: 1.0,
                    area,
                    kind: LineshapeKind::Lorentzian,
                    is_shoulder: false,
                    is_broad: false,
                    label: None,
                }
            })
            .collect()
    }

    #[test]
    fn hoye_tree_identifies_all_standard_first_order_patterns() {
        let sf = 500.0;
        let sig = dummy_signal(sf);
        let opts = MultipletOptions::default();

        let cases: &[(&str, &[f64], &str)] = &[
            ("s", &[], "s"),
            ("d", &[7.2], "d"),
            ("t", &[7.0, 7.0], "t"),
            ("q", &[7.1, 7.1, 7.1], "q"),
            ("quint", &[6.8, 6.8, 6.8, 6.8], "quint"),
            ("sext", &[7.0, 7.0, 7.0, 7.0, 7.0], "sext"),
            ("sept", &[6.5, 6.5, 6.5, 6.5, 6.5, 6.5], "sept"),
            ("dd", &[15.2, 8.1], "dd"),
            ("dt", &[14.0, 7.0, 7.0], "dt"),
            ("td", &[7.1, 7.1, 2.2], "td"),
            ("dq", &[10.5, 6.8, 6.8, 6.8], "dq"),
            ("ddd", &[16.0, 8.4, 3.2], "ddd"),
        ];

        for &(name, js, expected_code) in cases {
            let peaks = synthetic_multiplet_peaks(4.0, js, sf, 10.0, 0.8);
            let res = analyze_multiplets(&sig, &peaks, None, &opts);
            assert_eq!(res.len(), 1, "case {name}");
            assert_eq!(
                res[0].multiplicity, expected_code,
                "case {name}: got {:?}",
                res[0]
            );
            if !js.is_empty() {
                assert!(
                    (res[0].couplings[0].j_hz - js[0]).abs() < 0.15,
                    "case {name}: J0={} vs {}",
                    res[0].couplings[0].j_hz,
                    js[0]
                );
            }
        }
    }

    #[test]
    fn ethanol_end_to_end_identifies_triplet_and_quartet() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 8192, 500.0, 10.0, 5.0, 0.0, 7);
        let spec = fft_1d(&fid, true);
        let opts = MultipletOptions::default();
        let multiplets = analyze_multiplets_from_signal(&spec, &opts).unwrap();

        let ch2 = multiplets
            .iter()
            .find(|m| (m.center_ppm - 3.65).abs() < 0.05)
            .expect("CH2 quartet missing");
        let ch3 = multiplets
            .iter()
            .find(|m| (m.center_ppm - 1.18).abs() < 0.05)
            .expect("CH3 triplet missing");
        assert_eq!(ch2.multiplicity, "q", "ch2={ch2:?}");
        assert_eq!(ch3.multiplicity, "t", "ch3={ch3:?}");
        assert!((ch2.couplings[0].j_hz - 7.0).abs() < 0.35);
        assert!((ch3.couplings[0].j_hz - 7.0).abs() < 0.35);
    }

    #[test]
    fn journal_formatters_emit_expected_acs_rsc_angewandte_nature_strings() {
        let multiplets = vec![
            Multiplet {
                center_ppm: 4.12,
                ppm_high: 4.15,
                ppm_low: 4.09,
                multiplicity: "q".into(),
                couplings: vec![JCoupling {
                    j_hz: 7.1,
                    multiplicity: "q".into(),
                    count: 3,
                }],
                raw_integral: 20.0,
                normalized_integral: 2.0,
                peak_ppms: vec![4.14, 4.127, 4.113, 4.10],
                label: Some("CH2".into()),
            },
            Multiplet {
                center_ppm: 1.26,
                ppm_high: 1.29,
                ppm_low: 1.23,
                multiplicity: "t".into(),
                couplings: vec![JCoupling {
                    j_hz: 7.1,
                    multiplicity: "t".into(),
                    count: 2,
                }],
                raw_integral: 30.0,
                normalized_integral: 3.0,
                peak_ppms: vec![1.274, 1.26, 1.246],
                label: Some("CH3".into()),
            },
        ];

        let acs = format_multiplet_report(
            &multiplets,
            "1H",
            500.0,
            Some("CDCl3"),
            JournalStyle::Acs,
            JournalFormat::PlainText,
        );
        assert_eq!(
            acs.text,
            "1H NMR (500 MHz, CDCl3): δ 4.12 (q, J = 7.1 Hz, 2H), 1.26 (t, J = 7.1 Hz, 3H)."
        );

        let rsc = format_multiplet_report(
            &multiplets,
            "1H",
            500.0,
            Some("CDCl3"),
            JournalStyle::Rsc,
            JournalFormat::PlainText,
        );
        assert_eq!(
            rsc.text,
            "δH (500 MHz, CDCl3) 4.12 (2H, q, J 7.1), 1.26 (3H, t, J 7.1)."
        );

        let ang = format_multiplet_report(
            &multiplets,
            "1H",
            500.0,
            Some("CDCl3"),
            JournalStyle::Angewandte,
            JournalFormat::PlainText,
        );
        assert!(ang.text.contains("δ = 4.12 (q, J = 7.1 Hz, 2H)"));
        assert!(ang.text.ends_with(" ppm."));

        let nat_md = format_multiplet_report(
            &multiplets,
            "1H",
            500.0,
            Some("CDCl3"),
            JournalStyle::Nature,
            JournalFormat::Markdown,
        );
        assert!(nat_md.text.contains("<sup>1</sup>H NMR"));
        assert!(nat_md.text.contains("CDCl<sub>3</sub>"));
        assert!(nat_md.text.contains("CH2"));

        let acs_tex = format_multiplet_report(
            &multiplets,
            "1H",
            500.0,
            Some("CDCl3"),
            JournalStyle::Acs,
            JournalFormat::Latex,
        );
        assert!(acs_tex.text.contains(r"$^{1}\text{H}$ NMR"));
        assert!(acs_tex.text.contains(r"\text{CDCl}_3"));

        // 13C formatting uses 1 decimal place and omits proton counts
        let c13_m = vec![Multiplet {
            center_ppm: 171.36,
            ppm_high: 171.4,
            ppm_low: 171.3,
            multiplicity: "s".into(),
            couplings: Vec::new(),
            raw_integral: 1.0,
            normalized_integral: 1.0,
            peak_ppms: vec![171.36],
            label: None,
        }];
        let c13 = format_multiplet_report(
            &c13_m,
            "13C",
            126.0,
            Some("CDCl3"),
            JournalStyle::Acs,
            JournalFormat::PlainText,
        );
        assert_eq!(c13.text, "13C{1H} NMR (126 MHz, CDCl3): δ 171.4.");
    }

    #[test]
    fn handles_broad_singlet_octet_and_user_regions() {
        let sf = 500.0;
        let sig = dummy_signal(sf);
        let opts = MultipletOptions::default();

        let mut peaks = synthetic_multiplet_peaks(3.5, &[6.5; 7], sf, 10.0, 0.7);
        peaks.push(FittedPeak {
            ppm: 8.10,
            hz: 1550.0,
            height: 2.0,
            fwhm_ppm: 0.03,
            fwhm_hz: 15.0,
            lorentzian_fraction: 1.0,
            area: 5.0,
            kind: LineshapeKind::Lorentzian,
            is_shoulder: false,
            is_broad: true,
            label: Some("NH".into()),
        });
        let regions = vec![
            IntegralRegion {
                ppm_high: 8.3,
                ppm_low: 7.9,
                raw_integral: 100.0,
                normalized_integral: 1.0,
            },
            IntegralRegion {
                ppm_high: 3.7,
                ppm_low: 3.3,
                raw_integral: 200.0,
                normalized_integral: 2.0,
            },
        ];
        let mults = analyze_multiplets(&sig, &peaks, Some(&regions), &opts);
        assert_eq!(mults.len(), 2);
        assert_eq!(mults[0].multiplicity, "br s");
        assert!((mults[0].normalized_integral - 1.0).abs() < 1e-12);
        assert_eq!(mults[1].multiplicity, "oct");
        assert!((mults[1].normalized_integral - 2.0).abs() < 1e-12);
    }
}
