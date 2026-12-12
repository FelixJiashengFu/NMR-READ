use clap::{Args, ValueEnum};
use nmr_core::Domain;
use nmr_dsp::fft_2d;
use nmr_dsp::plane::{Axis, PlaneConfig, Polarity, Projection, pick_peaks_2d, projection, slice};
use nmr_io::{
    LoadedDataset,
    export::{export_axis_csv, export_csv},
    load_from_path,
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

#[derive(Args)]
pub(crate) struct Analyze2d {
    input: PathBuf,
    /// Complete the FFT on time-domain axes before analysis.
    #[arg(long)]
    fft: bool,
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
    /// Write the peak table as CSV with zero-based bin indices.
    #[arg(long, value_name = "CSV")]
    out_peaks: Option<PathBuf>,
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
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let LoadedDataset::D2(mut plane) = load_from_path(&self.input)? else {
            return Err("analyze2d requires a 2D dataset.".into());
        };
        let original_domains = [plane.f1_domain, plane.f2_domain];
        if original_domains.contains(&Domain::Time) {
            if !self.fft {
                return Err("Use --fft to transform time-domain axes before 2D analysis.".into());
            }
            plane = fft_2d(&plane, true);
        }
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
        let kind = match self.projection {
            Reduction::MaxAbs => Projection::MaxAbs,
            Reduction::Sum => Projection::Sum,
            Reduction::MaxMagnitude => Projection::MaxMagnitude,
        };
        // Validate every selection and filename before writing any output.
        let mut files = Vec::new();
        if let Some(path) = self.out_peaks {
            files.push((path, report.to_csv()));
        }
        let trace_csv = if self.axis_csv {
            export_axis_csv
        } else {
            export_csv
        };
        for (selection, axis) in [
            (self.out_row.zip(self.row_at_f1), Axis::F2),
            (self.out_col.zip(self.col_at_f2), Axis::F1),
        ] {
            if let Some((path, ppm)) = selection {
                files.push((path, trace_csv(&slice(&plane, axis, ppm)?)));
            }
        }
        for (path, axis) in [(self.out_f1, Axis::F1), (self.out_f2, Axis::F2)] {
            if let Some(path) = path {
                files.push((path, trace_csv(&projection(&plane, axis, kind)?)));
            }
        }
        crate::output::validate([&self.input], files.iter().map(|(path, _)| path))?;
        for (path, text) in files {
            fs::write(path, text)?;
        }

        if self.json {
            let mut json = serde_json::to_value(&report)?;
            json["title"] = serde_json::json!(plane.meta.title);
            json["shape"] = serde_json::json!([plane.rows, plane.cols]);
            json["axes"] = serde_json::json!([plane.meta.indirect_axis, plane.meta.axis]);
            json["input_domains"] = serde_json::json!(original_domains);
            json["config"] = serde_json::json!(cfg);
            println!("{}", serde_json::to_string_pretty(&json)?);
        } else {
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
            println!("    F1 (ppm)     F2 (ppm)      Intensity        SNR");
            for p in report.peaks {
                let snr = p
                    .snr
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "n/a".into());
                println!(
                    "{:12.6} {:12.6} {:14.5e} {:>10}",
                    p.f1_ppm, p.f2_ppm, p.intensity, snr
                );
            }
        }
        Ok(())
    }
}
