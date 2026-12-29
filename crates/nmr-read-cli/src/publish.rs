use crate::analytics::JournalStyleArg;
use clap::{Args, ValueEnum};
use nmr_core::{
    AnalyticalReport, Domain, IntegralRegion, JournalFormat, Nucleus, Peak2D, ReportFormat,
    Signal1D, SvgOptions, SvgTheme, parse_solvent_id,
};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d};
use nmr_dsp::deconv::{GsdOptions, deconvolve_1d};
use nmr_dsp::measure::{MeasureOptions, auto_regions, quantify};
use nmr_dsp::multiplet::{
    MultipletOptions, analyze_multiplets, analyze_multiplets_from_signal, format_multiplet_report,
};
use nmr_dsp::pick_peaks;
use nmr_dsp::plane::{Axis, PlaneConfig, Projection, pick_peaks_2d, projection};
use nmr_dsp::screen::{ScreenOptions, screen_compounds};
use nmr_dsp::solvents::find_impurity_overlaps;
use nmr_io::{LoadedDataset, export_report, export_svg_1d, export_svg_2d, load_from_path};
use std::{collections::BTreeMap, error::Error, fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ThemeArg {
    Light,
    Dark,
}

impl From<ThemeArg> for SvgTheme {
    fn from(arg: ThemeArg) -> Self {
        match arg {
            ThemeArg::Light => Self::Light,
            ThemeArg::Dark => Self::Dark,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ReportFormatArg {
    Html,
    Md,
    Json,
}

impl From<ReportFormatArg> for ReportFormat {
    fn from(arg: ReportFormatArg) -> Self {
        match arg {
            ReportFormatArg::Html => Self::Html,
            ReportFormatArg::Md => Self::Markdown,
            ReportFormatArg::Json => Self::Json,
        }
    }
}

fn auto_integral_regions(sig: &Signal1D) -> Vec<IntegralRegion> {
    let Ok(regions) = auto_regions(sig, 6.0, 0.04) else {
        return Vec::new();
    };
    if regions.is_empty() {
        return Vec::new();
    }
    let opts = MeasureOptions {
        local_baseline: false,
        reference: Some((0, 1.0)),
        sf_mhz: None,
        snr: 6.0,
    };
    let Ok(rows) = quantify(sig, &regions, &opts) else {
        return Vec::new();
    };
    rows.into_iter()
        .map(|m| IntegralRegion {
            ppm_high: m.from_ppm.max(m.to_ppm),
            ppm_low: m.from_ppm.min(m.to_ppm),
            raw_integral: m.area,
            normalized_integral: m.relative.unwrap_or(m.area),
        })
        .collect()
}

#[derive(Args)]
pub(crate) struct ExportSvg {
    /// 1D or 2D NMR dataset to render as a publication vector SVG.
    input: PathBuf,
    /// Destination SVG file path.
    #[arg(short, long)]
    output: PathBuf,
    /// Visual color theme.
    #[arg(long, value_enum, default_value_t = ThemeArg::Light)]
    theme: ThemeArg,
    /// Physical figure width in millimeters (default 178 mm, ACS double column).
    #[arg(long, default_value_t = 178.0)]
    width_mm: f64,
    /// Physical figure height in millimeters.
    #[arg(long, default_value_t = 100.0)]
    height_mm: f64,
    /// Optional figure title override.
    #[arg(long)]
    title: Option<String>,
    /// Detect and label NMR peaks.
    #[arg(long)]
    peaks: bool,
    /// Compute and draw Mnova-style integral S-curves (1D).
    #[arg(long)]
    integrals: bool,
    /// Analyze and draw multiplet splitting brackets (1D).
    #[arg(long)]
    multiplets: bool,
    /// Run GSD deconvolution and overlay components + sum curve (1D).
    #[arg(long)]
    deconv: bool,
    /// Number of geometric contour levels (2D).
    #[arg(long, default_value_t = 12)]
    contour_levels: usize,
    /// Draw top F2 and left F1 margin projections (2D).
    #[arg(long)]
    projections: bool,
}

impl ExportSvg {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        crate::output::validate([&self.input], [&self.output])?;
        let ds = load_from_path(&self.input)?;
        let opts = SvgOptions {
            width_mm: self.width_mm,
            height_mm: self.height_mm,
            theme: self.theme.into(),
            title: self.title,
            show_peaks: self.peaks,
            show_integrals: self.integrals,
            show_multiplets: self.multiplets,
            ..Default::default()
        };

        let svg = match ds {
            LoadedDataset::D1(sig) => {
                let pks = (self.peaks && sig.domain == Domain::Frequency)
                    .then(|| pick_peaks(&sig, 5.0, 4, false).peaks);
                let regs = (self.integrals && sig.domain == Domain::Frequency)
                    .then(|| auto_integral_regions(&sig));
                // A combined component/multiplet export needs a single fit.
                let dc = if (self.deconv || self.multiplets) && sig.domain == Domain::Frequency {
                    Some(deconvolve_1d(&sig, &GsdOptions::default())?)
                } else {
                    None
                };
                let mults = dc.as_ref().filter(|_| self.multiplets).map(|fit| {
                    analyze_multiplets(&sig, &fit.peaks, None, &MultipletOptions::default())
                });
                export_svg_1d(
                    &sig,
                    &opts,
                    pks.as_deref(),
                    regs.as_deref(),
                    mults.as_deref(),
                    dc.as_ref().filter(|_| self.deconv),
                )
            }
            LoadedDataset::D2(sig2) => {
                let contours = extract_contours_2d(
                    &sig2,
                    &ContourOptions {
                        num_levels: self.contour_levels.max(1),
                        ..Default::default()
                    },
                )?;
                let pks = if self.peaks {
                    let rep = pick_peaks_2d(&sig2, &PlaneConfig::default())?;
                    Some(
                        rep.peaks
                            .into_iter()
                            .map(|p| Peak2D {
                                f1_index: p.row as f64,
                                f2_index: p.col as f64,
                                f1_ppm: p.f1_ppm,
                                f2_ppm: p.f2_ppm,
                                intensity: p.intensity,
                                snr: p.snr.unwrap_or(0.0),
                                volume: None,
                                label: None,
                            })
                            .collect::<Vec<_>>(),
                    )
                } else {
                    None
                };
                let (f2_p, f1_p) = if self.projections {
                    (
                        Some(projection(&sig2, Axis::F2, Projection::MaxMagnitude)?.real()),
                        Some(projection(&sig2, Axis::F1, Projection::MaxMagnitude)?.real()),
                    )
                } else {
                    (None, None)
                };
                export_svg_2d(
                    &sig2,
                    &contours,
                    &opts,
                    pks.as_deref(),
                    f2_p.as_deref(),
                    f1_p.as_deref(),
                )
            }
        };

        fs::write(&self.output, svg)?;
        println!("Wrote publication SVG -> {}", self.output.display());
        Ok(())
    }
}

#[derive(Args)]
pub(crate) struct Report {
    /// Frequency-domain 1D NMR spectrum for analytical report generation.
    input: PathBuf,
    /// Output report format (self-contained HTML5, GitHub-Flavored Markdown, or JSON).
    #[arg(long, value_enum, default_value_t = ReportFormatArg::Html)]
    format: ReportFormatArg,
    /// Output file path (prints to stdout when omitted).
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Solvent override for journal string and impurity screening.
    #[arg(long)]
    solvent: Option<String>,
    /// Journal style for multiplet summary text.
    #[arg(long, value_enum, default_value_t = JournalStyleArg::Acs)]
    style: JournalStyleArg,
    /// Color theme for embedded inline SVG figure.
    #[arg(long, value_enum, default_value_t = ThemeArg::Light)]
    theme: ThemeArg,
    /// Include GSD + Levenberg-Marquardt lineshape deconvolution results.
    #[arg(long)]
    include_deconv: bool,
    /// Include Chenomx/ACD compound & impurity screening and overlap warnings.
    #[arg(long)]
    include_screen: bool,
}

impl Report {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        crate::output::validate([&self.input], self.output.iter())?;
        let sig = load_from_path(&self.input)?.into_1d()?;
        if sig.domain != Domain::Frequency {
            return Err("report requires a frequency-domain 1D spectrum.".into());
        }

        let solvent = self.solvent.or_else(|| sig.meta.solvent.clone());
        let peaks = pick_peaks(&sig, 5.0, 4, false).peaks;
        let integrals = auto_integral_regions(&sig);
        let deconv = if self.include_deconv {
            Some(deconvolve_1d(&sig, &GsdOptions::default())?)
        } else {
            None
        };
        let opts = MultipletOptions::default();
        let mult_list = if let Some(fit) = &deconv {
            analyze_multiplets(&sig, &fit.peaks, None, &opts)
        } else {
            analyze_multiplets_from_signal(&sig, &opts).unwrap_or_default()
        };
        let multiplets = (!mult_list.is_empty()).then(|| {
            format_multiplet_report(
                &mult_list,
                &sig.meta.axis.nucleus,
                sig.meta.axis.spectrometer_freq_mhz,
                solvent.as_deref(),
                self.style.into(),
                JournalFormat::PlainText,
            )
        });

        let mut screen_matches = Vec::new();
        let mut overlap_warnings = Vec::new();
        if self.include_screen {
            let sid = solvent
                .as_deref()
                .and_then(parse_solvent_id)
                .unwrap_or(nmr_core::SolventId::CdCl3);
            screen_matches = screen_compounds(
                &sig,
                &ScreenOptions {
                    solvent: sid,
                    ..Default::default()
                },
            );
            let windows: Vec<(f64, f64)> =
                integrals.iter().map(|r| (r.ppm_high, r.ppm_low)).collect();
            let nuc = Nucleus::parse(&sig.meta.axis.nucleus);
            overlap_warnings = find_impurity_overlaps(&windows, sid, &nuc, 0.05);
        }

        let svg = export_svg_1d(
            &sig,
            &SvgOptions {
                theme: self.theme.into(),
                show_peaks: true,
                show_integrals: !integrals.is_empty(),
                show_multiplets: multiplets.is_some(),
                ..Default::default()
            },
            Some(&peaks),
            Some(&integrals),
            multiplets.as_ref().map(|m| m.multiplets.as_slice()),
            deconv.as_ref(),
        );

        let mut metadata = BTreeMap::new();
        metadata.insert("Points".into(), sig.len().to_string());
        metadata.insert("Scans".into(), sig.meta.num_scans.to_string());
        metadata.insert(
            "Spectral Width (Hz)".into(),
            format!("{:.2}", sig.meta.axis.spectral_width_hz),
        );
        metadata.insert(
            "Carrier (ppm)".into(),
            format!("{:.3}", sig.meta.axis.carrier_ppm),
        );
        for (k, v) in sig.meta.vendor_params.iter().take(20) {
            metadata.insert(k.clone(), v.clone());
        }

        let report = AnalyticalReport {
            title: sig.meta.title.clone(),
            nucleus: sig.meta.axis.nucleus.clone(),
            spectrometer_freq_mhz: sig.known_sf_mhz().unwrap_or(0.0),
            solvent,
            format_source: format!("{:?}", sig.meta.format),
            metadata,
            peaks,
            integrals,
            deconv,
            multiplets,
            qnmr: None,
            screen_matches,
            overlap_warnings,
            dynamics: None,
            svg_markup: None,
        };

        let rendered = export_report(&report, Some(&svg), self.format.into());
        if let Some(out_path) = &self.output {
            fs::write(out_path, rendered)?;
            println!("Wrote analytical report -> {}", out_path.display());
        } else {
            print!("{rendered}");
        }
        Ok(())
    }
}
