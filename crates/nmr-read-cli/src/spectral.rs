use clap::{Args, ValueEnum};
use nmr_core::{SolventId, parse_solvent_id};
use nmr_dsp::compare::{
    NormMode, SimilarityMetrics, difference_spectrum, normalize_signal, spectral_similarity,
};
use nmr_dsp::screen::{ScreenOptions, screen_compounds};
use nmr_dsp::solvents::auto_reference_solvent;
use nmr_io::{export_axis_csv, load_from_path};
use serde::Serialize;
use std::{error::Error, fs, path::PathBuf};

#[derive(Args)]
pub(crate) struct Reference {
    /// Frequency-domain 1D spectrum to auto-reference.
    input: PathBuf,
    /// Solvent or reference standard (e.g. cdcl3, dmso, d2o, meod, tms, dss).
    #[arg(long)]
    solvent: Option<String>,
    /// Half-window in ppm around expected residual solvent shift.
    #[arg(long, default_value_t = 0.5)]
    window: f64,
    /// Write calibrated referenced spectrum as axis-CSV.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Also screen referenced spectrum for common lab impurities/solvents.
    #[arg(long)]
    screen_impurities: bool,
    /// Print referencing result as JSON.
    #[arg(long)]
    json: bool,
}

impl Reference {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let sig = load_from_path(&self.input)?.into_1d()?;
        crate::output::validate([&self.input], self.output.iter())?;
        let solv_raw = self.solvent.or_else(|| sig.meta.solvent.clone()).ok_or(
            "Specify --solvent (e.g. --solvent cdcl3) or provide a dataset with SOLVENT metadata.",
        )?;
        let solv = parse_solvent_id(&solv_raw)
            .ok_or_else(|| format!("Unrecognized solvent '{solv_raw}'."))?;

        let (shifted, info) = auto_reference_solvent(&sig, solv, self.window)?;
        let matches = if self.screen_impurities {
            screen_compounds(
                &shifted,
                &ScreenOptions {
                    solvent: solv,
                    ..Default::default()
                },
            )
        } else {
            Vec::new()
        };

        if let Some(out_path) = &self.output {
            fs::write(out_path, export_axis_csv(&shifted))?;
        }
        if self.json {
            let payload = serde_json::json!({
                "solvent": solv.display_name(),
                "target_ppm": info.target_ppm,
                "observed_ppm": info.observed_ppm,
                "delta_ppm": info.delta_ppm,
                "snr": info.snr,
                "impurities": matches,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!(
                "Referenced to {} ({:.3} ppm): observed {:.4} ppm, shift {:+.4} ppm (SNR {:.1})",
                solv.display_name(),
                info.target_ppm,
                info.observed_ppm,
                info.delta_ppm,
                info.snr
            );
            for m in &matches {
                println!(
                    "  Impurity/Match: {} ({}) | score={:.3} | matched={}/{}",
                    m.compound_name, m.category, m.score, m.matched_peaks, m.total_peaks
                );
            }
        }
        Ok(())
    }
}

#[derive(Args)]
pub(crate) struct Screen {
    /// Frequency-domain 1D spectrum to screen against compound/impurity library.
    input: PathBuf,
    /// Solvent matrix (defaults to dataset metadata or CDCl3).
    #[arg(long)]
    solvent: Option<String>,
    /// Peak matching tolerance in ppm.
    #[arg(long, default_value_t = 0.05)]
    tol_ppm: f64,
    /// Minimum fraction of compound diagnostic peaks required (0..1).
    #[arg(long, default_value_t = 0.5)]
    min_coverage: f64,
    /// Minimum SNR for spectrum peak picking.
    #[arg(long, default_value_t = 5.0)]
    snr: f64,
    /// Print matches as JSON.
    #[arg(long)]
    json: bool,
}

impl Screen {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let sig = load_from_path(&self.input)?.into_1d()?;
        let solvent = match self.solvent.or_else(|| sig.meta.solvent.clone()) {
            Some(raw) => {
                parse_solvent_id(&raw).ok_or_else(|| format!("Unrecognized solvent '{raw}'."))?
            }
            None => SolventId::CdCl3,
        };
        let opts = ScreenOptions {
            solvent,
            ppm_tolerance: self.tol_ppm,
            min_coverage: self.min_coverage,
            snr_threshold: self.snr,
        };
        let matches = screen_compounds(&sig, &opts);
        if self.json {
            println!("{}", serde_json::to_string_pretty(&matches)?);
        } else {
            println!(
                "Screened {} in {} ({} matches):",
                sig.meta.title,
                solvent.display_name(),
                matches.len()
            );
            println!("Compound                 Category      Score  Matched  Mean |Δδ|");
            for m in &matches {
                println!(
                    "{:<24} {:<12} {:6.3}  {:>3}/{:<3}   {:8.4}",
                    m.compound_name,
                    m.category,
                    m.score,
                    m.matched_peaks,
                    m.total_peaks,
                    m.mean_abs_delta_ppm
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum NormArg {
    Raw,
    Max,
    Area,
    Noise,
}

#[derive(Serialize)]
struct PairwiseEntry {
    index_a: usize,
    index_b: usize,
    source_a: String,
    source_b: String,
    pearson_r: f64,
    cosine_sim: f64,
    rmse: f64,
}

#[derive(Args)]
pub(crate) struct Compare {
    /// Two or more 1D frequency-domain spectra to compare.
    #[arg(required = true, num_args = 2..)]
    inputs: Vec<PathBuf>,
    /// Normalization strategy applied before comparison.
    #[arg(long, value_enum, default_value_t = NormArg::Max)]
    norm: NormArg,
    /// Write difference spectrum (first - second) as axis-CSV.
    #[arg(long)]
    diff_out: Option<PathBuf>,
    /// Print pairwise similarity matrix as JSON.
    #[arg(long)]
    json: bool,
}

impl Compare {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        crate::output::validate(&self.inputs, self.diff_out.iter())?;
        let mode = match self.norm {
            NormArg::Raw => NormMode::Raw,
            NormArg::Max => NormMode::MaxAbs,
            NormArg::Area => NormMode::TotalArea,
            NormArg::Noise => NormMode::NoiseSigma,
        };
        let mut normed = Vec::with_capacity(self.inputs.len());
        let mut labels = Vec::with_capacity(self.inputs.len());
        for path in &self.inputs {
            let sig = load_from_path(path)?.into_1d()?;
            normed.push(normalize_signal(&sig, mode)?);
            labels.push(path.display().to_string());
        }

        let mut pairs = Vec::new();
        for i in 0..normed.len() {
            for j in (i + 1)..normed.len() {
                let SimilarityMetrics {
                    pearson_r,
                    cosine_sim,
                    rmse,
                } = spectral_similarity(&normed[i], &normed[j])?;
                pairs.push(PairwiseEntry {
                    index_a: i,
                    index_b: j,
                    source_a: labels[i].clone(),
                    source_b: labels[j].clone(),
                    pearson_r,
                    cosine_sim,
                    rmse,
                });
            }
        }

        if let Some(diff_path) = &self.diff_out {
            let diff = difference_spectrum(&normed[0], &normed[1])?;
            fs::write(diff_path, export_axis_csv(&diff))?;
        }
        if self.json {
            let payload = serde_json::json!({
                "sources": labels,
                "pairs": pairs,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!("Pairwise spectral similarity ({} spectra):", labels.len());
            for p in &pairs {
                println!(
                    "  {} vs {} | r={:.5} | cos={:.5} | RMSE={:.4e}",
                    p.source_a, p.source_b, p.pearson_r, p.cosine_sim, p.rmse
                );
            }
        }
        Ok(())
    }
}
