use clap::{Args, ValueEnum};
use nmr_core::{Domain, Peak2D, QuadratureMode, Signal2D, SvgOptions};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d, integrate_peak_2d_ellipse};
use nmr_dsp::plane::{Axis, PlaneConfig, Polarity, Projection, pick_peaks_2d, projection, slice};
use nmr_dsp::{
    Fft2DPhaseOptions, fft_2d, fft_2d_phase_sensitive, hilbert_reconstruct_2d, phase_correct_4quad,
};
use nmr_io::{
    LoadedDataset,
    export::{export_axis_csv, export_csv},
    export_svg_2d, load_from_path,
};
use std::{error::Error, fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
enum Channel {
    Positive,
    Negative,
    Both,
    Magnitude,
}

#[derive(Clone, Copy, ValueEnum)]
enum Reduction {
    MaxAbs,
    Sum,
    MaxMagnitude,
}

#[derive(Clone, Copy, ValueEnum, PartialEq, Eq)]
enum QuadratureArg {
    Auto,
    States,
    StatesTppi,
    EchoAntiecho,
    Tppi,
    Qseq,
    Qf,
}

impl QuadratureArg {
    fn to_mode(self) -> QuadratureMode {
        match self {
            Self::Auto => QuadratureMode::Undefined,
            Self::States => QuadratureMode::States,
            Self::StatesTppi => QuadratureMode::StatesTppi,
            Self::EchoAntiecho => QuadratureMode::EchoAntiecho,
            Self::Tppi => QuadratureMode::Tppi,
            Self::Qseq => QuadratureMode::Qseq,
            Self::Qf => QuadratureMode::Qf,
        }
    }
}

#[derive(Args)]
pub(crate) struct Analyze2d {
    input: PathBuf,
    /// Complete the FFT on time-domain axes before analysis.
    #[arg(long)]
    fft: bool,
    /// Indirect-dimension quadrature detection mode for phase-sensitive 2D FFT.
    #[arg(long, value_enum, default_value_t = QuadratureArg::Auto)]
    quadrature: QuadratureArg,
    /// Direct-dimension (F2) zero-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f2_p0: Option<f64>,
    /// Direct-dimension (F2) first-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f2_p1: Option<f64>,
    /// Indirect-dimension (F1) zero-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f1_p0: Option<f64>,
    /// Indirect-dimension (F1) first-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    f1_p1: Option<f64>,
    /// Pick signed real peaks or local maxima of the complex modulus.
    #[arg(long, value_enum, default_value_t = Channel::Magnitude)]
    polarity: Channel,
    /// Minimum height / adjacent-bin noise proxy (0 disables this threshold).
    #[arg(long, default_value_t = PlaneConfig::default().min_snr)]
    min_snr: f64,
    /// Minimum percent of the strongest eligible bin (0 to 100).
    #[arg(long, default_value_t = PlaneConfig::default().min_percent)]
    min_percent: f64,
    /// Reject centres this close to F1 = F2 (same nucleus only, 0 disables).
    #[arg(long, default_value_t = PlaneConfig::default().exclude_diagonal_ppm)]
    exclude_diagonal_ppm: f64,
    /// Keep at most this many candidates, strongest first.
    #[arg(long, default_value_t = PlaneConfig::default().max_peaks)]
    max_peaks: usize,
    /// Integrate elliptical 2D peak volumes around each picked cross-peak.
    #[arg(long)]
    integrate_volume: bool,
    /// Half-radius in bins used for elliptical 2D peak volume integration.
    #[arg(long, default_value_t = 3)]
    radius_bins: usize,
    /// Write the peak table as CSV with zero-based bin indices.
    #[arg(long, value_name = "CSV")]
    out_peaks: Option<PathBuf>,
    /// Export a publication vector SVG contour plot with linked F2/F1 projections.
    #[arg(long, value_name = "SVG")]
    out_svg: Option<PathBuf>,
    /// Number of geometric contour levels for --out-svg.
    #[arg(long, default_value_t = 12)]
    contour_levels: usize,
    /// Geometric spacing factor between contour levels (> 1.0).
    #[arg(long, default_value_t = 1.4)]
    contour_factor: f64,
    /// Base contour floor fraction of peak max (0..1).
    #[arg(long, default_value_t = 0.05)]
    contour_floor: f64,
    /// Print a calibrated JSON peak report instead of the text table.
    #[arg(long)]
    json: bool,
    /// Include an axis metadata comment in slice and projection CSV exports.
    #[arg(long)]
    axis_csv: bool,
    /// Select the nearest row at this F1 chemical shift.
    #[arg(
        long,
        value_name = "PPM",
        allow_negative_numbers = true,
        requires = "out_row"
    )]
    row_at_f1: Option<f64>,
    /// Export the selected row along F2 as a 1D spectrum.
    #[arg(long, value_name = "CSV", requires = "row_at_f1")]
    out_row: Option<PathBuf>,
    /// Select the nearest column at this F2 chemical shift.
    #[arg(
        long,
        value_name = "PPM",
        allow_negative_numbers = true,
        requires = "out_col"
    )]
    col_at_f2: Option<f64>,
    /// Export the selected column along F1 as a 1D spectrum.
    #[arg(long, value_name = "CSV", requires = "col_at_f2")]
    out_col: Option<PathBuf>,
    /// Project by signed real extremum, complex sum, or largest modulus.
    #[arg(long, value_enum, default_value_t = Reduction::MaxMagnitude)]
    projection: Reduction,
    /// Export the 1D projection along F1, collapsing F2.
    #[arg(long, value_name = "CSV")]
    out_f1: Option<PathBuf>,
    /// Export the 1D projection along F2, collapsing F1.
    #[arg(long, value_name = "CSV")]
    out_f2: Option<PathBuf>,
}

impl Analyze2d {
    fn transform_and_phase(&self, mut plane: Signal2D) -> Result<Signal2D, Box<dyn Error>> {
        let has_phase = self.f2_p0.is_some()
            || self.f2_p1.is_some()
            || self.f1_p0.is_some()
            || self.f1_p1.is_some();
        let (f2_p0, f2_p1, f1_p0, f1_p1) = (
            self.f2_p0.unwrap_or(0.0),
            self.f2_p1.unwrap_or(0.0),
            self.f1_p0.unwrap_or(0.0),
            self.f1_p1.unwrap_or(0.0),
        );
        if [f2_p0, f2_p1, f1_p0, f1_p1].iter().any(|v| !v.is_finite()) {
            return Err("2D phase correction angles must be finite.".into());
        }

        let needs_fft = [plane.f1_domain, plane.f2_domain].contains(&Domain::Time);
        if needs_fft {
            if !self.fft {
                return Err("Use --fft to transform time-domain axes before 2D analysis.".into());
            }
            let req_quad = self.quadrature.to_mode();
            let eff_quad = if req_quad != QuadratureMode::Undefined {
                req_quad
            } else {
                plane.meta.quadrature_mode
            };
            let use_phase_sensitive = plane.f1_domain == Domain::Time
                && plane.f2_domain == Domain::Time
                && (eff_quad != QuadratureMode::Undefined || has_phase);
            if use_phase_sensitive {
                let opts = Fft2DPhaseOptions {
                    quadrature_mode: eff_quad,
                    ..Default::default()
                };
                let hc = fft_2d_phase_sensitive(&plane, &opts)?;
                plane = phase_correct_4quad(&hc, f2_p0, f2_p1, 0.5, f1_p0, f1_p1, 0.5);
            } else {
                plane = fft_2d(&plane, true);
                if has_phase {
                    let hc = hilbert_reconstruct_2d(&plane)?;
                    plane = phase_correct_4quad(&hc, f2_p0, f2_p1, 0.5, f1_p0, f1_p1, 0.5);
                }
            }
        } else if has_phase {
            let hc = hilbert_reconstruct_2d(&plane)?;
            plane = phase_correct_4quad(&hc, f2_p0, f2_p1, 0.5, f1_p0, f1_p1, 0.5);
        }
        Ok(plane)
    }

    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let LoadedDataset::D2(raw_plane) = load_from_path(&self.input)? else {
            return Err("analyze2d requires a 2D dataset.".into());
        };
        let original_domains = [raw_plane.f1_domain, raw_plane.f2_domain];
        let plane = self.transform_and_phase(raw_plane)?;
        let cfg = PlaneConfig {
            polarity: match self.polarity {
                Channel::Positive => Polarity::Positive,
                Channel::Negative => Polarity::Negative,
                Channel::Both => Polarity::Both,
                Channel::Magnitude => Polarity::Magnitude,
            },
            min_snr: self.min_snr,
            min_percent: self.min_percent,
            exclude_diagonal_ppm: self.exclude_diagonal_ppm,
            max_peaks: self.max_peaks,
        };
        let report = pick_peaks_2d(&plane, &cfg)?;
        let use_mag = matches!(self.polarity, Channel::Magnitude);
        let volumes: Vec<Option<f64>> = report
            .peaks
            .iter()
            .map(|p| {
                self.integrate_volume.then(|| {
                    integrate_peak_2d_ellipse(
                        &plane,
                        p.row,
                        p.col,
                        self.radius_bins,
                        self.radius_bins,
                        use_mag,
                    )
                })
            })
            .collect();

        let kind = match self.projection {
            Reduction::MaxAbs => Projection::MaxAbs,
            Reduction::Sum => Projection::Sum,
            Reduction::MaxMagnitude => Projection::MaxMagnitude,
        };
        let mut files = Vec::new();
        if let Some(path) = &self.out_peaks {
            files.push((path.clone(), report.to_csv()));
        }
        let trace_csv = if self.axis_csv {
            export_axis_csv
        } else {
            export_csv
        };
        for (selection, axis) in [
            (self.out_row.as_ref().zip(self.row_at_f1), Axis::F2),
            (self.out_col.as_ref().zip(self.col_at_f2), Axis::F1),
        ] {
            if let Some((path, ppm)) = selection {
                files.push((path.clone(), trace_csv(&slice(&plane, axis, ppm)?)));
            }
        }
        for (path, axis) in [(&self.out_f1, Axis::F1), (&self.out_f2, Axis::F2)] {
            if let Some(path) = path {
                files.push((path.clone(), trace_csv(&projection(&plane, axis, kind)?)));
            }
        }
        if let Some(svg_path) = &self.out_svg {
            let svg = self.render_2d_svg(&plane, &report.peaks, &volumes, kind, use_mag)?;
            files.push((svg_path.clone(), svg));
        }

        crate::output::validate([&self.input], files.iter().map(|(path, _)| path))?;
        for (path, text) in files {
            fs::write(path, text)?;
        }

        if self.json {
            let mut json = serde_json::to_value(&report)?;
            if self.integrate_volume
                && let Some(arr) = json["peaks"].as_array_mut()
            {
                for (entry, vol) in arr.iter_mut().zip(&volumes) {
                    entry["volume"] = serde_json::json!(vol);
                }
            }
            json["title"] = serde_json::json!(plane.meta.title);
            json["shape"] = serde_json::json!([plane.rows, plane.cols]);
            json["axes"] = serde_json::json!([plane.meta.indirect_axis, plane.meta.axis]);
            json["input_domains"] = serde_json::json!(original_domains);
            json["config"] = serde_json::json!(cfg);
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
            self.print_text_summary(&plane, &cfg, &report, &volumes);
        }
        Ok(())
    }

    fn render_2d_svg(
        &self,
        plane: &Signal2D,
        peaks: &[nmr_dsp::plane::Peak2D],
        volumes: &[Option<f64>],
        kind: Projection,
        use_mag: bool,
    ) -> Result<String, Box<dyn Error>> {
        if !self.contour_floor.is_finite()
            || self.contour_floor <= 0.0
            || self.contour_floor >= 1.0
            || !self.contour_factor.is_finite()
            || self.contour_factor <= 1.0
        {
            return Err("Expected 0 < --contour-floor < 1 and --contour-factor > 1.".into());
        }
        let copts = ContourOptions {
            base_fraction: self.contour_floor,
            level_factor: self.contour_factor,
            num_levels: self.contour_levels.max(1),
            positive: true,
            negative: !use_mag,
            use_magnitude: use_mag,
        };
        let contours = extract_contours_2d(plane, &copts)?;
        let f2_proj = projection(plane, Axis::F2, kind)?.real();
        let f1_proj = projection(plane, Axis::F1, kind)?.real();
        let peak_markers: Vec<Peak2D> = peaks
            .iter()
            .zip(volumes)
            .map(|(p, &vol)| Peak2D {
                f1_index: p.row as f64,
                f2_index: p.col as f64,
                f1_ppm: p.f1_ppm,
                f2_ppm: p.f2_ppm,
                intensity: p.intensity,
                snr: p.snr.unwrap_or(0.0),
                volume: vol,
                label: None,
            })
            .collect();
        Ok(export_svg_2d(
            plane,
            &contours,
            &SvgOptions::default(),
            Some(&peak_markers),
            Some(&f2_proj),
            Some(&f1_proj),
        ))
    }

    fn print_text_summary(
        &self,
        plane: &Signal2D,
        cfg: &PlaneConfig,
        report: &nmr_dsp::plane::PlaneReport,
        volumes: &[Option<f64>],
    ) {
        println!(
            "{} | F1 × F2: {} × {} | {:?} | noise={:.4e}, threshold={:.4e} | {} of {} candidates",
            plane.meta.title,
            plane.rows,
            plane.cols,
            cfg.polarity,
            report.noise_sigma,
            report.threshold,
            report.peaks.len(),
            report.total_candidates
        );
        if self.integrate_volume {
            println!("    F1 (ppm)     F2 (ppm)      Intensity        SNR         Volume");
        } else {
            println!("    F1 (ppm)     F2 (ppm)      Intensity        SNR");
        }
        for (p, &vol) in report.peaks.iter().zip(volumes) {
            let snr = p
                .snr
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".into());
            if let Some(v) = vol {
                println!(
                    "{:12.6} {:12.6} {:14.5e} {:>10} {:14.5e}",
                    p.f1_ppm, p.f2_ppm, p.intensity, snr, v
                );
            } else {
                println!(
                    "{:12.6} {:12.6} {:14.5e} {:>10}",
                    p.f1_ppm, p.f2_ppm, p.intensity, snr
                );
            }
        }
    }
}
