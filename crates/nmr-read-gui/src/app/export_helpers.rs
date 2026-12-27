//! Shared pure-Rust builders for publication vector SVG (1D/2D) and
//! self-contained HTML / Markdown / JSON analytical reports.

use nmr_core::{
    AnalyticalReport, ContourSet, DeconvResult, IntegralRegion, Multiplet, MultipletReport,
    OverlapWarning, Peak, Peak2D, QnmrResult, ReportFormat, ScreenMatch, Signal1D, Signal2D,
    SvgOptions, SvgTheme,
};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d};
use nmr_dsp::peaks::pick_peaks;
use nmr_dsp::plane::{Axis, Projection, projection};
use nmr_io::{export_report, export_svg_1d, export_svg_2d};
use std::collections::BTreeMap;

/// Build publication-grade 1D vector SVG bytes for Desktop or WebAssembly export.
pub(crate) fn build_1d_svg_bytes(
    sig: &Signal1D,
    opts: &SvgOptions,
    peaks: Option<&[Peak]>,
    regions: Option<&[IntegralRegion]>,
    multiplets: Option<&[Multiplet]>,
    deconv: Option<&DeconvResult>,
) -> Vec<u8> {
    export_svg_1d(sig, opts, peaks, regions, multiplets, deconv).into_bytes()
}

/// Build publication-grade 2D contour vector SVG bytes with optional F2/F1 projections.
pub(crate) fn build_2d_svg_bytes(
    sig: &Signal2D,
    contours: Option<&ContourSet>,
    contour_opts: ContourOptions,
    opts: &SvgOptions,
    peaks: Option<&[Peak2D]>,
    include_projections: bool,
) -> Result<Vec<u8>, String> {
    let owned;
    let contour_ref = match contours {
        Some(c) => c,
        None => {
            owned = extract_contours_2d(sig, &contour_opts)?;
            &owned
        }
    };
    let proj_kind = if contour_opts.use_magnitude {
        Projection::MaxMagnitude
    } else {
        Projection::MaxAbs
    };
    let f2_proj = include_projections
        .then(|| projection(sig, Axis::F2, proj_kind).ok().map(|s| s.real()))
        .flatten();
    let f1_proj = include_projections
        .then(|| projection(sig, Axis::F1, proj_kind).ok().map(|s| s.real()))
        .flatten();
    let svg = export_svg_2d(
        sig,
        contour_ref,
        opts,
        peaks,
        f2_proj.as_deref(),
        f1_proj.as_deref(),
    );
    Ok(svg.into_bytes())
}

/// Optional analytical attachments bundled into a 1D [`AnalyticalReport`].
#[derive(Default)]
pub(crate) struct ReportBundle<'a> {
    pub solvent: Option<String>,
    pub integrals: Vec<IntegralRegion>,
    pub deconv: Option<DeconvResult>,
    pub multiplets: Option<MultipletReport>,
    pub qnmr: Option<QnmrResult>,
    pub screen_matches: Vec<ScreenMatch>,
    pub overlap_warnings: Vec<OverlapWarning>,
    pub peaks: Option<&'a [Peak]>,
    pub theme: SvgTheme,
}

/// Build a self-contained analytical report (HTML, Markdown, or JSON) with inline SVG.
pub(crate) fn build_1d_report_bytes(
    sig: &Signal1D,
    bundle: ReportBundle<'_>,
    format: ReportFormat,
) -> (String, Vec<u8>) {
    let peaks: Vec<Peak> = match bundle.peaks {
        Some(p) => p.to_vec(),
        None => pick_peaks(sig, 6.0, 4, false).peaks,
    };
    let svg_opts = SvgOptions {
        theme: bundle.theme,
        title: Some(sig.meta.title.clone()),
        show_peaks: !peaks.is_empty(),
        show_integrals: !bundle.integrals.is_empty(),
        show_multiplets: bundle.multiplets.is_some(),
        show_impurities: !bundle.screen_matches.is_empty(),
        ..Default::default()
    };
    let mult_slice = bundle.multiplets.as_ref().map(|m| m.multiplets.as_slice());
    let svg = export_svg_1d(
        sig,
        &svg_opts,
        (!peaks.is_empty()).then_some(peaks.as_slice()),
        (!bundle.integrals.is_empty()).then_some(bundle.integrals.as_slice()),
        mult_slice,
        bundle.deconv.as_ref(),
    );

    let mut metadata = BTreeMap::new();
    metadata.insert("Points".into(), sig.len().to_string());
    metadata.insert("Scans".into(), sig.meta.num_scans.to_string());
    metadata.insert(
        "Spectral Width (Hz)".into(),
        format!("{:.2}", sig.meta.axis.spectral_width_hz),
    );
    metadata.insert(
        "Spectral Width (ppm)".into(),
        format!("{:.3}", sig.meta.axis.sw_ppm()),
    );
    if let Some(gd) = sig.meta.group_delay {
        metadata.insert("Group Delay".into(), format!("{gd:.3} pts"));
    }

    let report = AnalyticalReport {
        title: sig.meta.title.clone(),
        nucleus: sig.meta.axis.nucleus.clone(),
        spectrometer_freq_mhz: sig.meta.axis.spectrometer_freq_mhz,
        solvent: bundle.solvent.or_else(|| sig.meta.solvent.clone()),
        format_source: format!("{:?}", sig.meta.format),
        metadata,
        peaks,
        integrals: bundle.integrals,
        deconv: bundle.deconv,
        multiplets: bundle.multiplets,
        qnmr: bundle.qnmr,
        screen_matches: bundle.screen_matches,
        overlap_warnings: bundle.overlap_warnings,
        dynamics: None,
        svg_markup: Some(svg.clone()),
    };

    let text = export_report(&report, Some(&svg), format);
    let ext = match format {
        ReportFormat::Html => "html",
        ReportFormat::Markdown => "md",
        ReportFormat::Json => "json",
    };
    (format!("nmr-report.{ext}"), text.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn export_1d_svg_and_reports_produce_valid_markup() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 2048, 500.0, 10.0, 4.5, 0.0, 7);
        let spec = fft_1d(&fid, true);

        let svg = build_1d_svg_bytes(&spec, &SvgOptions::default(), None, None, None, None);
        let svg_str = String::from_utf8(svg).expect("utf-8 svg");
        assert!(svg_str.contains("<svg") && svg_str.contains("</svg>"));

        let (html_name, html_bytes) =
            build_1d_report_bytes(&spec, ReportBundle::default(), ReportFormat::Html);
        assert_eq!(html_name, "nmr-report.html");
        let html = String::from_utf8(html_bytes).expect("utf-8 html");
        assert!(html.contains("<!DOCTYPE html>") && html.contains("<svg"));

        let (md_name, md_bytes) =
            build_1d_report_bytes(&spec, ReportBundle::default(), ReportFormat::Markdown);
        assert_eq!(md_name, "nmr-report.md");
        assert!(!md_bytes.is_empty());

        let (json_name, json_bytes) =
            build_1d_report_bytes(&spec, ReportBundle::default(), ReportFormat::Json);
        assert_eq!(json_name, "nmr-report.json");
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).expect("valid json");
        assert_eq!(parsed["nucleus"], "1H");
    }

    #[test]
    fn export_2d_svg_renders_contours_and_projections() {
        let raw = nmr_dsp::generate_synthetic_2d_cosy(32, 32, 0.0, 3);
        let spec = nmr_dsp::fft_2d(&raw, true);
        let bytes = build_2d_svg_bytes(
            &spec,
            None,
            ContourOptions {
                use_magnitude: true,
                negative: false,
                ..Default::default()
            },
            &SvgOptions::default(),
            None,
            true,
        )
        .expect("2D svg should export");
        let text = String::from_utf8(bytes).expect("utf-8 svg");
        assert!(text.contains("<svg") && text.contains("</svg>"));
    }
}
